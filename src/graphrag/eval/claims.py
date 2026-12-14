"""Claimify-style factual claim extraction, ROUGE-L clustering, and judge agreement."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from types import SimpleNamespace
from typing import Any

import numpy as np
from rouge_score import rouge_scorer
from sklearn.cluster import AgglomerativeClustering

from graphrag.config import load_prompt
from graphrag.eval.questions import _parse_items, dedup_by_embedding
from graphrag.llm import CachedLLM
from graphrag.query.vector_rag import load_embedder


@lru_cache(maxsize=1)
def _rouge() -> rouge_scorer.RougeScorer:
    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)


def extract_claims(
    answer: str,
    llm: CachedLLM,
    cfg: SimpleNamespace,
    embedder: Any = None,
) -> list[str]:
    if not answer.strip():
        return []
    ver = cfg.extraction.prompt_version
    sel_tmpl = load_prompt(f"claim_select_{ver}.txt")
    dec_tmpl = load_prompt(f"claim_decompose_{ver}.txt")

    sentences = _parse_items(
        llm.chat(
            [{"role": "user", "content": sel_tmpl.format(answer=answer)}],
            json_mode=True,
            prompt_version=ver,
        )
    )
    if not sentences:
        return []

    raw_claims = _parse_items(
        llm.chat(
            [
                {
                    "role": "user",
                    "content": dec_tmpl.format(sentences="\n".join(f"- {s}" for s in sentences)),
                }
            ],
            json_mode=True,
            prompt_version=ver,
        )
    )
    return dedup_by_embedding(
        raw_claims, threshold=cfg.eval.claim_dedup_threshold, embedder=embedder, cfg=cfg
    )


def count_claim_clusters(claims: list[str], threshold: float) -> int:
    n = len(claims)
    if n < 2:
        return n
    sc = _rouge()
    dist = np.zeros((n, n), dtype="float64")
    for i in range(n):
        for j in range(i + 1, n):
            f1 = sc.score(claims[i], claims[j])["rougeL"].fmeasure
            dist[i, j] = dist[j, i] = 1.0 - f1
    model = AgglomerativeClustering(
        n_clusters=None, metric="precomputed", linkage="complete", distance_threshold=threshold
    )
    return len(set(model.fit_predict(dist)))


def evaluate_claims(
    questions: list[dict],
    answers_by_cond: dict[str, dict[str, str]],
    llm: CachedLLM,
    cfg: SimpleNamespace,
    embedder: Any = None,
) -> dict:
    model = embedder or load_embedder(cfg)
    thresholds = [float(t) for t in cfg.eval.rouge_thresholds]
    items = [
        (cond, q["id"], answers_by_cond[cond][q["id"]])
        for cond in answers_by_cond
        for q in questions
    ]

    def _score_one(item: tuple[str, str, str]) -> tuple[str, str, dict]:
        cond, qid, ans = item
        claims = extract_claims(ans, llm, cfg, embedder=model)
        clusters = {str(t): count_claim_clusters(claims, t) for t in thresholds}
        return cond, qid, {"n_claims": len(claims), "claims": claims, "clusters": clusters}

    with ThreadPoolExecutor(max_workers=cfg.llm.concurrency) as pool:
        results = list(pool.map(_score_one, items))

    per_item: dict[tuple[str, str], dict] = {(c, qid): data for c, qid, data in results}
    summary: dict[str, dict] = {}
    for cond in answers_by_cond:
        rows = [per_item[(cond, q["id"])] for q in questions]
        n = len(rows) or 1
        summary[cond] = {
            "mean_claims": round(sum(r["n_claims"] for r in rows) / n, 3),
            "mean_clusters": {
                str(t): round(sum(r["clusters"][str(t)] for r in rows) / n, 3) for t in thresholds
            },
        }
    return {"per_item": per_item, "summary": summary, "llm": llm.stats}


def judge_claim_agreement(
    judge_records: list[dict],
    per_item_claims: dict[tuple[str, str], dict],
    diversity_threshold: float = 0.6,
) -> dict:
    grouped: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for r in judge_records:
        if r["criterion"] in {"comprehensiveness", "diversity"}:
            grouped[(r["condition_a"], r["condition_b"], r["criterion"], r["question_id"])].append(
                r["score_a"]
            )

    t_key = str(float(diversity_threshold))
    out: dict[str, dict] = {}
    for crit in ("comprehensiveness", "diversity"):
        matches, total = 0, 0
        for (ca, cb, c, qid), scores in grouped.items():
            if c != crit:
                continue
            mean_a = sum(scores) / len(scores)
            if mean_a == 50.0:
                continue
            judge_a_wins = mean_a > 50.0
            da, db = per_item_claims[(ca, qid)], per_item_claims[(cb, qid)]
            va = da["n_claims"] if crit == "comprehensiveness" else da["clusters"][t_key]
            vb = db["n_claims"] if crit == "comprehensiveness" else db["clusters"][t_key]
            if va == vb:
                continue
            total += 1
            if judge_a_wins == (va > vb):
                matches += 1
        out[crit] = {
            "agreement": round(matches / total, 4) if total else None,
            "n": total,
        }
    return out
