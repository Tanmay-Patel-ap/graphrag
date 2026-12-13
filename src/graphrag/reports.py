"""Bottom-up community report generation and provenance inspection."""

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from graphrag.config import load_jsonl, load_prompt, write_done
from graphrag.llm import CachedLLM, strip_fences
from graphrag.tokens import n_tokens

_COLS = [
    "community_id",
    "level",
    "title",
    "summary",
    "rating",
    "findings_json",
    "text",
    "n_tokens",
    "fallback",
]


class Finding(BaseModel):
    summary: str
    explanation: str


class CommunityReport(BaseModel):
    title: str
    summary: str
    rating: float = Field(ge=0.0, le=10.0)
    rating_explanation: str
    findings: list[Finding] = Field(default_factory=list)


def render_report(rep: CommunityReport) -> str:
    lines = [f"# {rep.title}", rep.summary, "## Findings"]
    lines.extend(f"- {f.summary}: {f.explanation}" for f in rep.findings)
    return "\n".join(lines)


def _table(title: str, header: str, lines: list[str]) -> str:
    return "\n".join([title, header, *lines]) if lines else ""


def _format_tables(
    ent_rows: list[dict], rel_rows: list[dict], rep_rows: list[dict] | None = None
) -> str:
    blocks = [
        _table(
            "Reports",
            "id|title|summary",
            [f"{r['community_id']}|{r['title']}|{r['summary']}" for r in rep_rows or []],
        ),
        _table(
            "Entities",
            "id|entity|description",
            [f"{e['entity_id']}|{e['name']}|{e['description']}" for e in ent_rows],
        ),
        _table(
            "Relationships",
            "id|source|target|description",
            [f"{r['rel_id']}|{r['source']}|{r['target']}|{r['description']}" for r in rel_rows],
        ),
    ]
    return "\n\n".join(b for b in blocks if b)


def _element_context(
    nodes: set[str], ent_map: dict[str, dict], rel_list: list[dict], budget: int | None = None
) -> str:
    edges = sorted(
        (r for r in rel_list if r["source"] in nodes and r["target"] in nodes),
        key=lambda r: ent_map[r["source"]]["degree"] + ent_map[r["target"]]["degree"],
        reverse=True,
    )
    seen_e, ent_rows, rel_rows, used = set(), [], [], 0
    for r in edges:
        add_e = [ent_map[n] for n in (r["source"], r["target"]) if n not in seen_e]
        cost = sum(n_tokens(f"{e['entity_id']}|{e['name']}|{e['description']}") for e in add_e)
        cost += n_tokens(f"{r['rel_id']}|{r['source']}|{r['target']}|{r['description']}")
        if budget and (ent_rows or rel_rows) and used + cost > budget:
            break
        for e in add_e:
            seen_e.add(e["name"])
            ent_rows.append(e)
        rel_rows.append(r)
        used += cost

    for n in sorted(
        (n for n in nodes if n not in seen_e), key=lambda n: ent_map[n]["degree"], reverse=True
    ):
        e = ent_map[n]
        cost = n_tokens(f"{e['entity_id']}|{e['name']}|{e['description']}")
        if budget and ent_rows and used + cost > budget:
            break
        ent_rows.append(e)
        used += cost
    return _format_tables(ent_rows, rel_rows)


def _build_context(
    comm: dict,
    children_map: dict[int, list[dict]],
    reports_by_cid: dict[int, dict],
    ent_map: dict[str, dict],
    rel_list: list[dict],
    budget: int,
) -> str:
    nodes = set(comm["entity_ids"])
    children = children_map.get(comm["community_id"], [])
    if not children or n_tokens(_element_context(nodes, ent_map, rel_list)) <= budget:
        return _element_context(nodes, ent_map, rel_list, budget=budget)

    ranked = sorted(
        children,
        key=lambda ch: n_tokens(_element_context(set(ch["entity_ids"]), ent_map, rel_list)),
        reverse=True,
    )
    replaced, rep_rows = set(), []
    for ch in ranked:
        if ch["community_id"] not in reports_by_cid:
            continue
        replaced.update(ch["entity_ids"])
        rep_rows.append(reports_by_cid[ch["community_id"]])
        rep_ctx = _format_tables([], [], rep_rows)
        rem_ctx = _element_context(nodes - replaced, ent_map, rel_list)
        combined = f"{rep_ctx}\n\n{rem_ctx}".strip()
        if n_tokens(combined) <= budget:
            return combined

    rep_ctx = _format_tables([], [], rep_rows)
    rem_ctx = _element_context(
        nodes - replaced, ent_map, rel_list, budget=max(200, budget - n_tokens(rep_ctx))
    )
    return f"{rep_ctx}\n\n{rem_ctx}".strip()


def _fallback_report(nodes: list[str], ent_map: dict[str, dict]) -> CommunityReport:
    top = sorted(nodes, key=lambda n: ent_map[n]["degree"], reverse=True)[:5]
    findings = [
        Finding(
            summary=n,
            explanation=f"{ent_map[n]['description']} [Data: Entities ({ent_map[n]['entity_id']})]",
        )
        for n in top
    ]
    return CommunityReport(
        title=", ".join(top[:3]) or "Community",
        summary="; ".join(ent_map[n]["description"] for n in top if ent_map[n]["description"])
        or "No summary.",
        rating=5.0,
        rating_explanation="Fallback summary generated after invalid JSON responses.",
        findings=findings,
    )


def _generate_one(
    comm: dict, context: str, tmpl: str, llm: CachedLLM, ent_map: dict[str, dict], ver: str
) -> dict:
    msgs = [{"role": "user", "content": tmpl.format(context=context)}]
    rep, fallback = None, False
    for attempt in range(2):
        raw = llm.chat(msgs, json_mode=True, prompt_version=ver)
        try:
            rep = CommunityReport.model_validate_json(strip_fences(raw))
            break
        except (ValidationError, json.JSONDecodeError) as exc:
            if attempt == 0:
                msgs.extend(
                    [
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": f"Invalid JSON ({exc}). Return ONLY valid JSON.",
                        },
                    ]
                )

    if rep is None:
        rep, fallback = _fallback_report(list(comm["entity_ids"]), ent_map), True

    text = render_report(rep)
    return {
        "community_id": int(comm["community_id"]),
        "level": int(comm["level"]),
        "title": rep.title,
        "summary": rep.summary,
        "rating": float(rep.rating),
        "findings_json": json.dumps([f.model_dump() for f in rep.findings]),
        "text": text,
        "n_tokens": n_tokens(text),
        "fallback": fallback,
    }


def generate_reports(
    run_dir: Path, llm: CachedLLM, cfg: SimpleNamespace
) -> tuple[pd.DataFrame, dict]:
    ents = pd.read_parquet(run_dir / "entities.parquet").to_dict("records")
    rels = pd.read_parquet(run_dir / "relationships.parquet").to_dict("records")
    comms = pd.read_parquet(run_dir / "communities.parquet").to_dict("records")

    if not comms:
        df = pd.DataFrame(columns=_COLS)
        df.to_parquet(run_dir / "community_reports.parquet", index=False)
        write_done(run_dir, "report", n_reports=0, n_fallbacks=0, levels={}, llm=llm.stats)
        return df, {"n_reports": 0, "n_fallbacks": 0}

    ent_map = {e["name"]: e for e in ents}
    children_map: dict[int, list[dict]] = defaultdict(list)
    for c in comms:
        if pd.notna(c["parent_id"]):
            children_map[int(c["parent_id"])].append(c)

    out_path = run_dir / "reports.jsonl"
    done_rows = {int(r["community_id"]): r for r in load_jsonl(out_path)}

    ver = cfg.extraction.prompt_version
    tmpl = load_prompt(f"community_report_{ver}.txt")
    budget = int(cfg.reports.context_tokens * 0.9)
    batch_size = max(1, cfg.llm.concurrency * 4)

    with out_path.open("a", encoding="utf-8") as fout:
        for lvl in range(max(int(c["level"]) for c in comms), -1, -1):
            todo = [
                c
                for c in comms
                if int(c["level"]) == lvl and int(c["community_id"]) not in done_rows
            ]
            for i in range(0, len(todo), batch_size):
                batch = todo[i : i + batch_size]
                ctxs = [
                    _build_context(c, children_map, done_rows, ent_map, rels, budget) for c in batch
                ]
                with ThreadPoolExecutor(max_workers=cfg.llm.concurrency) as pool:
                    res = list(
                        pool.map(
                            lambda item: _generate_one(item[0], item[1], tmpl, llm, ent_map, ver),
                            zip(batch, ctxs),
                        )
                    )
                for row in res:
                    done_rows[row["community_id"]] = row
                    fout.write(json.dumps(row) + "\n")
                fout.flush()

    df = (
        pd.DataFrame(list(done_rows.values()), columns=_COLS)
        .sort_values(["level", "community_id"])
        .reset_index(drop=True)
    )
    df.to_parquet(run_dir / "community_reports.parquet", index=False)
    levels = {
        f"C{int(lvl)}": int(cnt) for lvl, cnt in df["level"].value_counts().sort_index().items()
    }
    stats = {
        "n_reports": len(df),
        "n_fallbacks": int(df["fallback"].sum()),
        "levels": levels,
        "llm": llm.stats,
    }
    write_done(run_dir, "report", **stats)
    return df, stats


def inspect_reports(run_dir: Path, report_ids: list[int]) -> list[dict]:
    reps = pd.read_parquet(run_dir / "community_reports.parquet").set_index("community_id")
    comms = pd.read_parquet(run_dir / "communities.parquet").set_index("community_id")
    ents = pd.read_parquet(run_dir / "entities.parquet").set_index("name")
    units = pd.read_parquet(run_dir / "text_units.parquet").set_index("chunk_id")

    out = []
    for cid in report_ids:
        if cid not in reps.index:
            continue
        r = reps.loc[cid]
        names = list(comms.loc[cid]["entity_ids"]) if cid in comms.index else []
        ent_rows, chunk_ids = [], set()
        for n in names:
            if n in ents.index:
                row = ents.loc[n]
                chunk_ids.update(list(row["chunk_ids"]))
                ent_rows.append({"name": n, "type": row["type"], "degree": int(row["degree"])})
        chunks = [
            {"chunk_id": k, "doc_id": units.loc[k]["doc_id"], "text": units.loc[k]["text"]}
            for k in sorted(chunk_ids)
            if k in units.index
        ]
        out.append(
            {
                "community_id": int(cid),
                "level": int(r["level"]),
                "title": r["title"],
                "rating": float(r["rating"]),
                "text": r["text"],
                "entities": ent_rows,
                "chunks": chunks,
            }
        )
    return out
