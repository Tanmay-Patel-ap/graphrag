"""End-to-end evaluation runner combining answers, judging, claims, stats, and audit export."""

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

from graphrag.eval.claims import evaluate_claims, judge_claim_agreement
from graphrag.eval.judge import build_pairs, run_judging, sample_human_audit
from graphrag.eval.questions import load_questions
from graphrag.eval.stats import summarize_pairwise
from graphrag.llm import CachedLLM
from graphrag.query.global_search import global_search
from graphrag.query.text_summ import text_summ_search
from graphrag.query.vector_rag import load_embedder, vector_search


def _delta(before: dict, after: dict) -> dict:
    return {k: after[k] - before[k] for k in ("calls", "hits", "tok_in", "tok_out")}


def _default_conditions(run_dir: Path) -> list[str]:
    conds = ["ss", "ts"]
    rep_path = run_dir / "community_reports.parquet"
    if rep_path.exists():
        lvls = sorted(int(x) for x in pd.read_parquet(rep_path)["level"].unique())
        conds.extend(f"c{lvl}" for lvl in lvls)
    return conds


def _answer_one(
    cond: str,
    question: str,
    run_dir: Path,
    units: pd.DataFrame,
    reports: pd.DataFrame | None,
    llm: CachedLLM,
    cfg: SimpleNamespace,
    embedder: Any,
    fmt: str,
) -> dict:
    if cond == "ss":
        return vector_search(question, run_dir, llm, cfg, embedder=embedder, fmt=fmt)
    if cond == "ts":
        return text_summ_search(question, units, llm, cfg, fmt=fmt)
    if cond.startswith("c") and cond[1:].isdigit():
        if reports is None:
            raise FileNotFoundError(f"Missing {run_dir / 'community_reports.parquet'} for {cond}")
        return global_search(question, reports, llm, cfg, level=int(cond[1:]), fmt=fmt)
    raise ValueError(f"Unknown condition: {cond}")


def run_evaluation(
    run_dir: Path,
    questions_path: Path,
    out_path: Path,
    cfg: SimpleNamespace,
    llm: CachedLLM,
    judge_llm: CachedLLM | None = None,
    conditions: list[str] | None = None,
    split: str = "dev",
    limit: int | None = None,
    all_pairs: bool = False,
    skip_claims: bool = False,
    embedder: Any = None,
) -> dict:
    questions = load_questions(questions_path, split=split, limit=limit)
    if not questions:
        raise ValueError(f"No questions found in {questions_path} for split={split!r}")

    conds = conditions or _default_conditions(run_dir)
    units = pd.read_parquet(run_dir / "text_units.parquet")
    rep_path = run_dir / "community_reports.parquet"
    reports = pd.read_parquet(rep_path) if rep_path.exists() else None
    model = embedder or (load_embedder(cfg) if ("ss" in conds or not skip_claims) else None)

    fmt = cfg.eval.target_format
    answers_by_cond: dict[str, dict[str, str]] = {}
    efficiency: dict[str, dict] = {}
    for cond in conds:
        before = dict(llm.stats)
        t0 = time.perf_counter()
        ans_map, map_calls = {}, []
        for q in questions:
            res = _answer_one(cond, q["question"], run_dir, units, reports, llm, cfg, model, fmt)
            ans_map[q["id"]] = res["answer"]
            if "n_map_calls" in res:
                map_calls.append(res["n_map_calls"])
        dt = time.perf_counter() - t0
        d = _delta(before, llm.stats)
        n_q = len(questions)
        efficiency[cond] = {
            **d,
            "tokens_per_query": round((d["tok_in"] + d["tok_out"]) / n_q, 1),
            "latency_s": round(dt, 3),
            "mean_map_calls": round(sum(map_calls) / len(map_calls), 2) if map_calls else 0.0,
        }
        answers_by_cond[cond] = ans_map

    (run_dir / f"eval_answers_{split}.json").write_text(
        json.dumps(answers_by_cond, indent=2), encoding="utf-8"
    )

    j_llm = judge_llm or llm
    pairs = build_pairs(conds, all_pairs=all_pairs)
    judge_res = run_judging(questions, answers_by_cond, pairs, j_llm, cfg)
    pairwise = summarize_pairwise(
        judge_res["per_question"],
        n_resamples=cfg.eval.bootstrap_samples,
        alpha=cfg.eval.alpha,
        seed=cfg.run.seed,
    )
    for row in pairwise:
        row["tokens_per_query_a"] = efficiency[row["condition_a"]]["tokens_per_query"]
        row["tokens_per_query_b"] = efficiency[row["condition_b"]]["tokens_per_query"]

    claims_summary, agreement = {}, {}
    if not skip_claims:
        claim_res = evaluate_claims(questions, answers_by_cond, llm, cfg, embedder=model)
        claims_summary = claim_res["summary"]
        agreement = judge_claim_agreement(judge_res["records"], claim_res["per_item"])

    audit = sample_human_audit(
        judge_res["records"],
        answers_by_cond,
        n=cfg.eval.audit_sample_size,
        seed=cfg.run.seed,
    )
    audit_path = out_path.with_name(f"{out_path.stem}_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    result = {
        "questions_file": str(questions_path),
        "split": split,
        "n_questions": len(questions),
        "replicates": cfg.eval.replicates,
        "combined_judge": cfg.eval.combined_judge,
        "generator_model": llm.model,
        "judge_model": j_llm.model,
        "conditions": conds,
        "pairs": [list(p) for p in pairs],
        "order_a_first_rate": judge_res["order_a_first_rate"],
        "n_judge_calls": judge_res["n_calls"],
        "n_parse_failed": judge_res["n_parse_failed"],
        "efficiency": efficiency,
        "pairwise": pairwise,
        "claims": claims_summary,
        "claim_judge_agreement": agreement,
        "audit_file": str(audit_path),
    }
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
