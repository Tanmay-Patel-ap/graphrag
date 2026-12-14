"""Source-text map-reduce baseline (TS), matching global_search mechanics."""

from types import SimpleNamespace

import pandas as pd

from graphrag.llm import CachedLLM
from graphrag.query.global_search import map_reduce_search


def text_summ_search(
    question: str,
    text_units: pd.DataFrame | list[dict],
    llm: CachedLLM,
    cfg: SimpleNamespace,
    fmt: str = "multiple paragraphs",
) -> dict:
    rows = (
        text_units.to_dict("records") if isinstance(text_units, pd.DataFrame) else list(text_units)
    )
    ver = cfg.extraction.prompt_version
    formatted = [f"[Source {r['chunk_id']}]\n{r['text']}" for r in rows]
    res = map_reduce_search(
        question,
        formatted,
        llm,
        cfg,
        map_prompt_name=f"ts_map_{ver}.txt",
        reduce_prompt_name=f"ts_reduce_{ver}.txt",
        fmt=fmt,
        empty_msg="Insufficient information in the source chunks to answer this question.",
    )
    return {
        "answer": res["answer"],
        "mode": "ts",
        "n_chunks": res["n_items"],
        "n_map_calls": res["n_map_calls"],
        "n_kept": res["n_kept"],
        "llm": res["llm"],
    }
