"""Map-reduce global search over community reports."""

import json
import random
import re
from types import SimpleNamespace

import pandas as pd

from graphrag.config import load_prompt
from graphrag.llm import CachedLLM, strip_fences
from graphrag.tokens import n_tokens


def pack_texts(texts: list[str], budget: int) -> list[list[str]]:
    batches, cur, used = [], [], 0
    for text in texts:
        cost = n_tokens(text)
        if cur and used + cost > budget:
            batches.append(cur)
            cur, used = [], 0
        cur.append(text)
        used += cost
    if cur:
        batches.append(cur)
    return batches


def _parse_map(raw: str) -> dict | None:
    try:
        obj = json.loads(strip_fences(raw))
        ans = str(obj["answer"]).strip()
        if not ans:
            return None
        raw_score = obj.get("score")
        if raw_score is None:
            m = re.search(r"\bscore\b[^0-9]{0,30}(\d{1,3})", ans, re.IGNORECASE)
            raw_score = int(m.group(1)) if m else 50
        score = max(0, min(100, round(float(raw_score))))
        return {"answer": ans, "score": score}
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def _result(answer: str, lvl: int, n_reports: int, n_map: int, n_kept: int, llm: CachedLLM) -> dict:
    return {
        "answer": answer,
        "level": lvl,
        "n_reports": n_reports,
        "n_map_calls": n_map,
        "n_kept": n_kept,
        "llm": llm.stats,
    }


def global_search(
    question: str,
    reports: pd.DataFrame | list[dict],
    llm: CachedLLM,
    cfg: SimpleNamespace,
    level: int | None = None,
    fmt: str = "multiple paragraphs",
) -> dict:
    lvl = cfg.query.level if level is None else level
    rows = reports.to_dict("records") if isinstance(reports, pd.DataFrame) else list(reports)
    selected = [r for r in rows if int(r["level"]) == lvl]
    if not selected:
        return _result(f"No community reports found at level C{lvl}.", lvl, 0, 0, 0, llm)

    formatted = [f"[Report {r['community_id']}]\n{r['text']}" for r in selected]
    random.Random(cfg.run.seed).shuffle(formatted)

    budget = int(cfg.query.context_tokens * 0.9)
    batches = pack_texts(formatted, budget)
    ver = cfg.extraction.prompt_version
    map_tmpl = load_prompt(f"map_{ver}.txt")
    jobs = [
        (
            [
                {
                    "role": "user",
                    "content": map_tmpl.format(question=question, reports="\n\n".join(b)),
                }
            ],
            True,
        )
        for b in batches
    ]

    partials = [
        p
        for out in llm.map(jobs, workers=cfg.query.map_concurrency)
        if (p := _parse_map(out)) and p["score"] > 0
    ]
    partials.sort(key=lambda p: p["score"], reverse=True)
    if not partials:
        return _result(
            "Insufficient information in the indexed reports to answer this question.",
            lvl,
            len(selected),
            len(batches),
            0,
            llm,
        )

    kept = pack_texts([p["answer"] for p in partials], budget)[0]
    red_tmpl = load_prompt(f"reduce_{ver}.txt")
    reduce_prompt = red_tmpl.format(question=question, fmt=fmt, answers="\n\n".join(kept))
    answer = llm.chat(
        [{"role": "user", "content": reduce_prompt}], json_mode=False, prompt_version=ver
    ).strip()
    return _result(answer, lvl, len(selected), len(batches), len(kept), llm)
