"""Order-randomized LLM-as-judge pairwise evaluation and human audit sampling."""

import json
import math
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from types import SimpleNamespace

from sklearn.metrics import cohen_kappa_score

from graphrag.config import load_prompt
from graphrag.llm import CachedLLM, strip_fences

CRITERIA: dict[str, str] = {
    "comprehensiveness": (
        "How much detail does the answer provide to cover all aspects and details of the "
        "question, without redundancy or irrelevance?"
    ),
    "diversity": (
        "How varied and rich is the answer in providing different perspectives, sources "
        "and insights?"
    ),
    "empowerment": (
        "How well does the answer help the reader understand and make informed judgments, "
        "with clear reasoning and sources, without being misled?"
    ),
    "directness": "How specifically and clearly does the answer address the question?",
}

_CORE_PAIRS = [("ss", "c0"), ("ss", "c2"), ("ss", "c3"), ("ss", "ts"), ("c0", "c2")]


def build_pairs(conditions: list[str], all_pairs: bool = False) -> list[tuple[str, str]]:
    if all_pairs:
        return list(combinations(conditions, 2))
    cond_set = set(conditions)
    core = [p for p in _CORE_PAIRS if p[0] in cond_set and p[1] in cond_set]
    if ("c0", "c2") not in core and "c0" in cond_set and "c3" in cond_set:
        core.append(("c0", "c3"))
    return core or list(combinations(conditions, 2))


def _winner_scores(winner: int) -> tuple[float, float]:
    if winner == 1:
        return 100.0, 0.0
    if winner == 2:
        return 0.0, 100.0
    return 50.0, 50.0


def _unswap(winner: int, a_first: bool) -> int:
    if a_first or winner == 0:
        return winner
    return 2 if winner == 1 else 1


def _parse_judge_json(
    raw: str, criteria: list[str], combined: bool
) -> dict[str, tuple[int, str]] | None:
    try:
        obj = json.loads(strip_fences(raw))
        if not isinstance(obj, dict):
            return None
        if not combined:
            w = int(obj["winner"])
            if w not in (0, 1, 2):
                return None
            return {criteria[0]: (w, str(obj.get("reasoning", "")).strip())}

        out = {}
        for c in criteria:
            sub = obj[c]
            w = int(sub["winner"])
            if w not in (0, 1, 2):
                return None
            out[c] = (w, str(sub.get("reasoning", "")).strip())
        return out
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def _judge_call(
    llm: CachedLLM,
    prompt: str,
    criteria: list[str],
    combined: bool,
    ver: str,
    rep: int,
) -> tuple[dict[str, tuple[int, str]], bool]:
    msgs = [{"role": "user", "content": prompt}]
    for attempt in range(2):
        raw = llm.chat(msgs, json_mode=True, prompt_version=ver, rep=rep, attempt=attempt)
        parsed = _parse_judge_json(raw, criteria, combined)
        if parsed is not None:
            return parsed, False
        if attempt == 0:
            msgs.extend(
                [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": "Invalid JSON. Return ONLY valid JSON."},
                ]
            )
    return {c: (0, "parse_failed") for c in criteria}, True


def run_judging(
    questions: list[dict],
    answers_by_cond: dict[str, dict[str, str]],
    pairs: list[tuple[str, str]],
    llm: CachedLLM,
    cfg: SimpleNamespace,
    combined: bool | None = None,
    replicates: int | None = None,
) -> dict:
    ver = cfg.extraction.prompt_version
    use_combined = cfg.eval.combined_judge if combined is None else combined
    reps = cfg.eval.replicates if replicates is None else replicates
    crit_names = list(CRITERIA)
    criteria_block = "\n".join(f"- {k}: {v}" for k, v in CRITERIA.items())

    tmpl = load_prompt(f"judge_{'combined' if use_combined else 'single'}_{ver}.txt")

    slots = [
        (q, ca, cb, rep, None if use_combined else crit)
        for q in questions
        for ca, cb in pairs
        for rep in range(reps)
        for crit in ([None] if use_combined else crit_names)
    ]
    flags = [True] * (len(slots) // 2) + [False] * (len(slots) - len(slots) // 2)
    random.Random(cfg.run.seed).shuffle(flags)

    def _run_slot(item: tuple) -> list[dict]:
        (q, ca, cb, rep, crit), a_first = item
        qid, qtext = q["id"], q["question"]
        ans_a, ans_b = answers_by_cond[ca][qid], answers_by_cond[cb][qid]
        a1, a2 = (ans_a, ans_b) if a_first else (ans_b, ans_a)
        if use_combined:
            prompt = tmpl.format(
                criteria_block=criteria_block, question=qtext, answer_1=a1, answer_2=a2
            )
            target_crits = crit_names
        else:
            prompt = tmpl.format(
                criterion=crit, definition=CRITERIA[crit], question=qtext, answer_1=a1, answer_2=a2
            )
            target_crits = [crit]
        parsed, failed = _judge_call(llm, prompt, target_crits, use_combined, ver, rep)

        rows = []
        for c in target_crits:
            raw_w, reason = parsed[c]
            w = _unswap(raw_w, a_first)
            sa, sb = _winner_scores(w)
            rows.append(
                {
                    "question_id": qid,
                    "question": qtext,
                    "condition_a": ca,
                    "condition_b": cb,
                    "criterion": c,
                    "replicate": rep,
                    "a_first": a_first,
                    "raw_winner": raw_w,
                    "winner": w,
                    "score_a": sa,
                    "score_b": sb,
                    "reasoning": reason,
                    "parse_failed": failed,
                }
            )
        return rows

    with ThreadPoolExecutor(max_workers=cfg.llm.concurrency) as pool:
        nested = list(pool.map(_run_slot, zip(slots, flags)))
    records = [r for sub in nested for r in sub]

    grouped: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for r in records:
        grouped[(r["condition_a"], r["condition_b"], r["criterion"], r["question_id"])].append(
            r["score_a"]
        )

    per_question: dict[tuple[str, str, str], dict] = {}
    for ca, cb in pairs:
        for c in crit_names:
            scores_a = [
                sum(grouped[(ca, cb, c, q["id"])]) / len(grouped[(ca, cb, c, q["id"])])
                for q in questions
            ]
            per_question[(ca, cb, c)] = {
                "question_ids": [q["id"] for q in questions],
                "scores_a": scores_a,
                "scores_b": [100.0 - s for s in scores_a],
                "winrate_a": sum(scores_a) / len(scores_a) if scores_a else 0.0,
            }

    order_rate = sum(1 for f in flags if f) / len(flags) if flags else 0.5
    n_fail = sum(1 for r in records if r["parse_failed"])
    return {
        "records": records,
        "per_question": per_question,
        "order_a_first_rate": round(order_rate, 4),
        "n_calls": len(slots),
        "n_parse_failed": n_fail,
        "llm": llm.stats,
    }


def sample_human_audit(
    records: list[dict], answers_by_cond: dict[str, dict[str, str]], n: int = 30, seed: int = 42
) -> list[dict]:
    rng = random.Random(seed)
    by_crit: dict[str, list[dict]] = defaultdict(list)
    seen = set()
    for r in records:
        key = (r["question_id"], r["condition_a"], r["condition_b"], r["criterion"])
        if key not in seen and r["replicate"] == 0:
            seen.add(key)
            by_crit[r["criterion"]].append(r)

    crits = sorted(by_crit)
    if not crits:
        return []
    per_c = max(1, n // len(crits))
    picked: list[dict] = []
    for c in crits:
        pool = list(by_crit[c])
        rng.shuffle(pool)
        picked.extend(pool[:per_c])
    if len(picked) < n:
        leftovers = [r for c in crits for r in by_crit[c] if r not in picked]
        rng.shuffle(leftovers)
        picked.extend(leftovers[: n - len(picked)])

    audit = []
    for i, r in enumerate(picked[:n]):
        qid, ca, cb = r["question_id"], r["condition_a"], r["condition_b"]
        a_first = r["a_first"]
        ans_a, ans_b = answers_by_cond[ca][qid], answers_by_cond[cb][qid]
        audit.append(
            {
                "audit_id": i,
                "question_id": qid,
                "question": r["question"],
                "criterion": r["criterion"],
                "criterion_definition": CRITERIA[r["criterion"]],
                "answer_1": ans_a if a_first else ans_b,
                "answer_2": ans_b if a_first else ans_a,
                "human_winner": None,
                "_cond_1": ca if a_first else cb,
                "_cond_2": cb if a_first else ca,
                "_judge_raw_winner": r["raw_winner"],
            }
        )
    return audit


def compute_audit_agreement(human_winners: list[int], judge_winners: list[int]) -> dict:
    if len(human_winners) != len(judge_winners) or not human_winners:
        raise ValueError("human_winners and judge_winners must be non-empty and equal length")
    agree = sum(h == j for h, j in zip(human_winners, judge_winners)) / len(human_winners)
    kappa = cohen_kappa_score(human_winners, judge_winners, labels=[0, 1, 2])
    if math.isnan(kappa):  # NaN when all labels identical
        kappa = 1.0 if agree == 1.0 else 0.0
    return {
        "n": len(human_winners),
        "agreement": round(float(agree), 4),
        "kappa": round(float(kappa), 4),
    }
