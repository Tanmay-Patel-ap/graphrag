"""Resumable LLM extraction of entities and relationships with gleaning."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from graphrag.config import write_done
from graphrag.llm import CachedLLM

_PROMPTS = Path(__file__).parent / "prompts"
_DEMO_TEXT = "Acme Corp CEO Jane Doe met with Globex in Berlin."
_DEMO_JSON = json.dumps(
    {
        "entities": [
            {
                "name": "ACME CORP",
                "type": "ORGANIZATION",
                "description": "Company led by Jane Doe.",
            },
            {"name": "JANE DOE", "type": "PERSON", "description": "CEO of Acme Corp."},
            {
                "name": "GLOBEX",
                "type": "ORGANIZATION",
                "description": "Company that met with Jane Doe.",
            },
            {"name": "BERLIN", "type": "GEO", "description": "City where the meeting took place."},
        ],
        "relationships": [
            {
                "source": "JANE DOE",
                "target": "ACME CORP",
                "description": "Jane Doe is CEO of Acme Corp.",
                "strength": 9,
            },
            {
                "source": "JANE DOE",
                "target": "GLOBEX",
                "description": "Jane Doe met with Globex.",
                "strength": 7,
            },
        ],
    }
)


class Entity(BaseModel):
    name: str
    type: str
    description: str


class Relationship(BaseModel):
    source: str
    target: str
    description: str
    strength: int = Field(ge=1, le=10)


class Extraction(BaseModel):
    entities: list[Entity] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)


def normalize_name(name: str) -> str:
    return " ".join(name.strip().strip("\"'").split()).upper()


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\n?", "", s)
        s = re.sub(r"\n?```$", "", s.strip())
    return s.strip()


def _parse_tuples(raw: str) -> Extraction | None:
    text = raw.replace("<|COMPLETE|>", "").strip()
    ents, rels = [], []
    for rec in (r.strip() for r in text.split("##") if r.strip()):
        parts = [p.strip().strip("\"'") for p in rec.strip("()").split("<|>")]
        if len(parts) == 4 and parts[0].lower() == "entity":
            ents.append(Entity(name=parts[1], type=parts[2], description=parts[3]))
        elif len(parts) == 5 and parts[0].lower() == "relationship":
            rels.append(
                Relationship(
                    source=parts[1], target=parts[2], description=parts[3], strength=int(parts[4])
                )
            )
    return Extraction(entities=ents, relationships=rels) if (ents or rels) else None


def _normalize_and_filter(ext: Extraction, drop_dangling: bool) -> tuple[Extraction, int]:
    ents = [
        Entity(
            name=normalize_name(e.name),
            type=normalize_name(e.type),
            description=e.description.strip(),
        )
        for e in ext.entities
        if normalize_name(e.name)
    ]
    names = {e.name for e in ents}
    rels, dropped = [], 0
    for r in ext.relationships:
        src, tgt = normalize_name(r.source), normalize_name(r.target)
        if not src or not tgt or src == tgt:
            continue
        if drop_dangling and (src not in names or tgt not in names):
            dropped += 1
            continue
        rels.append(
            Relationship(
                source=src, target=tgt, description=r.description.strip(), strength=r.strength
            )
        )
    return Extraction(entities=ents, relationships=rels), dropped


def parse_extraction(
    raw: str, fmt: str = "json", drop_dangling: bool = True
) -> tuple[Extraction | None, int]:
    cleaned = _strip_fences(raw)
    try:
        if fmt == "json":
            ext = Extraction.model_validate_json(cleaned)
        elif fmt == "tuples":
            ext = _parse_tuples(cleaned)
            if ext is None:
                return None, 0
        else:
            raise ValueError(f"Unsupported extraction format: {fmt}")
    except (ValidationError, ValueError, json.JSONDecodeError):
        return None, 0
    return _normalize_and_filter(ext, drop_dangling)


def _prompt(name: str) -> str:
    return (_PROMPTS / name).read_text(encoding="utf-8")


def _ask(llm: CachedLLM, msgs: list[dict], content: str, json_mode: bool, ver: str) -> str:
    msgs.append({"role": "user", "content": content})
    reply = llm.chat(msgs, json_mode=json_mode, prompt_version=ver)
    msgs.append({"role": "assistant", "content": reply})
    return reply


def _is_missed(raw: str) -> bool:
    try:
        return bool(json.loads(_strip_fences(raw)).get("missed", False))
    except (json.JSONDecodeError, AttributeError):
        return False


def extract_chunk(llm: CachedLLM, text: str, cfg: SimpleNamespace) -> tuple[Extraction | None, int]:
    ex = cfg.extraction
    fmt, ver, json_mode = ex.format, ex.prompt_version, ex.format == "json"
    tmpl = _prompt(f"extract_{fmt}_{ver}.txt")
    types = ", ".join(ex.entity_types)

    msgs: list[dict] = []
    if json_mode:
        msgs = [
            {"role": "user", "content": tmpl.format(entity_types=types, chunk=_DEMO_TEXT)},
            {"role": "assistant", "content": _DEMO_JSON},
        ]

    reply = _ask(llm, msgs, tmpl.format(entity_types=types, chunk=text), json_mode, ver)
    result, _ = parse_extraction(reply, fmt=fmt, drop_dangling=False)
    if result is None:
        reply = _ask(llm, msgs, f"Invalid output. Return ONLY valid {fmt.upper()}.", json_mode, ver)
        result, _ = parse_extraction(reply, fmt=fmt, drop_dangling=False)
        if result is None:
            return None, 0

    check_q, more_q = _prompt(f"glean_check_{ver}.txt"), _prompt(f"glean_more_{ver}.txt")
    for _ in range(ex.max_gleanings):
        if not _is_missed(_ask(llm, msgs, check_q, True, ver)):
            break
        extra, _ = parse_extraction(
            _ask(llm, msgs, more_q, json_mode, ver), fmt=fmt, drop_dangling=False
        )
        if extra:
            result.entities.extend(extra.entities)
            result.relationships.extend(extra.relationships)

    return _normalize_and_filter(result, ex.drop_dangling_relationships)


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _write_raw_parquets(run_dir: Path, records: list[dict]) -> tuple[int, int]:
    ents, rels = [], []
    for rec in records:
        if rec["ok"] and rec["data"]:
            cid = rec["chunk_id"]
            ents.extend({"chunk_id": cid, **e} for e in rec["data"]["entities"])
            rels.extend({"chunk_id": cid, **r} for r in rec["data"]["relationships"])
    pd.DataFrame(ents, columns=["chunk_id", "name", "type", "description"]).to_parquet(
        run_dir / "raw_entities.parquet", index=False
    )
    pd.DataFrame(
        rels, columns=["chunk_id", "source", "target", "description", "strength"]
    ).to_parquet(run_dir / "raw_relationships.parquet", index=False)
    return len(ents), len(rels)


def run_extraction(
    run_dir: Path, llm: CachedLLM, cfg: SimpleNamespace, limit: int | None = None
) -> dict:
    units = pd.read_parquet(run_dir / "text_units.parquet")
    out_path, err_path = run_dir / "extractions.jsonl", run_dir / "errors.jsonl"

    done = {r["chunk_id"] for r in _load_jsonl(out_path)}
    todo = [u for u in units.to_dict("records") if u["chunk_id"] not in done][:limit]

    batch_size = max(1, cfg.llm.concurrency * 4)
    with out_path.open("a", encoding="utf-8") as fout, err_path.open("a", encoding="utf-8") as ferr:
        for i in range(0, len(todo), batch_size):
            batch = todo[i : i + batch_size]
            with ThreadPoolExecutor(max_workers=cfg.llm.concurrency) as pool:
                results = list(pool.map(lambda c: extract_chunk(llm, c["text"], cfg), batch))
            for chunk, (ext, dropped) in zip(batch, results):
                ok = ext is not None
                row = {
                    "chunk_id": chunk["chunk_id"],
                    "ok": ok,
                    "dangling": dropped,
                    "data": ext.model_dump() if ext else None,
                }
                fout.write(json.dumps(row) + "\n")
                if not ok:
                    ferr.write(
                        json.dumps({"chunk_id": chunk["chunk_id"], "error": "parse_failed"}) + "\n"
                    )
            fout.flush()
            ferr.flush()

    records = _load_jsonl(out_path)
    n_ok = sum(1 for r in records if r["ok"])
    n_fail = len(records) - n_ok
    n_ents, n_rels = _write_raw_parquets(run_dir, records)
    stats = {
        "n_chunks": len(records),
        "n_ok": n_ok,
        "n_failed": n_fail,
        "fail_rate": round(n_fail / len(records), 4) if records else 0.0,
        "n_entities": n_ents,
        "n_relationships": n_rels,
        "n_dangling": sum(r.get("dangling", 0) for r in records),
        "llm": llm.stats,
    }
    write_done(run_dir, "extract", **stats)
    return stats
