"""Bottom-up community report generation (Paper §3.1.5)."""

import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from graphrag.config import write_done
from graphrag.llm import CachedLLM
from graphrag.tokens import n_tokens

_PROMPTS = Path(__file__).parent / "prompts"


class Finding(BaseModel):
    summary: str
    explanation: str


class CommunityReport(BaseModel):
    title: str
    summary: str
    rating: float = Field(ge=0.0, le=10.0)
    rating_explanation: str
    findings: list[Finding] = Field(default_factory=list)


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\n?", "", s)
        s = re.sub(r"\n?```$", "", s.strip())
    return s.strip()


def render_report(rep: CommunityReport) -> str:
    lines = [f"# {rep.title}", rep.summary, "## Findings"]
    lines.extend(f"- {f.summary}: {f.explanation}" for f in rep.findings)
    return "\n".join(lines)


def _format_tables(
    ent_rows: list[dict], rel_rows: list[dict], rep_rows: list[dict] | None = None
) -> str:
    parts = []
    if rep_rows:
        lines = ["Reports\nid|title|summary"] + [
            f"{r['community_id']}|{r['title']}|{r['summary']}" for r in rep_rows
        ]
        parts.append("\n".join(lines))
    if ent_rows:
        lines = ["Entities\nid|entity|description"] + [
            f"{e['entity_id']}|{e['name']}|{e['description']}" for e in ent_rows
        ]
        parts.append("\n".join(lines))
    if rel_rows:
        lines = ["Relationships\nid|source|target|description"] + [
            f"{r['rel_id']}|{r['source']}|{r['target']}|{r['description']}" for r in rel_rows
        ]
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _element_context(
    nodes: set[str],
    ent_map: dict[str, dict],
    rel_list: list[dict],
    budget: int | None = None,
) -> str:
    edges = [r for r in rel_list if r["source"] in nodes and r["target"] in nodes]
    edges.sort(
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

    leftovers = sorted(
        (n for n in nodes if n not in seen_e), key=lambda n: ent_map[n]["degree"], reverse=True
    )
    for n in leftovers:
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
    full = _element_context(nodes, ent_map, rel_list, budget=None)
    children = children_map.get(comm["community_id"], [])
    if n_tokens(full) <= budget or not children:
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
        rem_ctx = _element_context(nodes - replaced, ent_map, rel_list, budget=None)
        rep_ctx = _format_tables([], [], rep_rows)
        combined = f"{rep_ctx}\n\n{rem_ctx}".strip()
        if n_tokens(combined) <= budget:
            return combined

    rep_ctx = _format_tables([], [], rep_rows)
    rem_budget = max(200, budget - n_tokens(rep_ctx))
    rem_ctx = _element_context(nodes - replaced, ent_map, rel_list, budget=rem_budget)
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
    comm: dict,
    context: str,
    tmpl: str,
    llm: CachedLLM,
    ent_map: dict[str, dict],
    ver: str,
) -> dict:
    msgs = [{"role": "user", "content": tmpl.format(context=context)}]
    fallback = False
    rep = None
    for attempt in range(2):
        raw = llm.chat(msgs, json_mode=True, prompt_version=ver)
        try:
            rep = CommunityReport.model_validate_json(_strip_fences(raw))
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
        rep = _fallback_report(list(comm["entity_ids"]), ent_map)
        fallback = True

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

    cols = [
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
    if not comms:
        df = pd.DataFrame(columns=cols)
        df.to_parquet(run_dir / "community_reports.parquet", index=False)
        write_done(run_dir, "report", n_reports=0, n_fallbacks=0, levels={}, llm=llm.stats)
        return df, {"n_reports": 0, "n_fallbacks": 0}

    ent_map = {e["name"]: e for e in ents}
    children_map: dict[int, list[dict]] = defaultdict(list)
    for c in comms:
        if pd.notna(c["parent_id"]):
            children_map[int(c["parent_id"])].append(c)

    out_path = run_dir / "reports.jsonl"
    done_rows: dict[int, dict] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done_rows[int(row["community_id"])] = row

    ver = cfg.extraction.prompt_version
    tmpl = (_PROMPTS / f"community_report_{ver}.txt").read_text(encoding="utf-8")
    budget = int(cfg.reports.context_tokens * 0.9)
    max_level = max(int(c["level"]) for c in comms)
    batch_size = max(1, cfg.llm.concurrency * 4)

    with out_path.open("a", encoding="utf-8") as fout:
        for lvl in range(max_level, -1, -1):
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
        pd.DataFrame(list(done_rows.values()), columns=cols)
        .sort_values(["level", "community_id"])
        .reset_index(drop=True)
    )
    df.to_parquet(run_dir / "community_reports.parquet", index=False)
    n_fallbacks = int(df["fallback"].sum())
    levels = {
        f"C{int(lvl)}": int(cnt) for lvl, cnt in df["level"].value_counts().sort_index().items()
    }
    stats = {"n_reports": len(df), "n_fallbacks": n_fallbacks, "levels": levels, "llm": llm.stats}
    write_done(run_dir, "report", **stats)
    return df, stats
