"""Non-parametric paired significance testing, Holm-Bonferroni correction, and bootstrap CIs."""

from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests


def bootstrap_ci(
    values: list[float] | np.ndarray,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype="float64")
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if arr.size == 1:
        return mean, mean, mean

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * alpha / 2.0))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return mean, lo, hi


def paired_wilcoxon(
    a: list[float] | np.ndarray, b: list[float] | np.ndarray
) -> tuple[float, float]:
    xa = np.asarray(a, dtype="float64")
    xb = np.asarray(b, dtype="float64")
    if xa.size == 0 or np.allclose(xa - xb, 0.0):
        return 0.0, 1.0
    res = wilcoxon(xa, xb, zero_method="wilcox")
    return float(res.statistic), float(res.pvalue)


def holm_bonferroni(pvals: list[float]) -> tuple[list[bool], list[float]]:
    if not pvals:
        return [], []
    rej, p_adj, _, _ = multipletests(pvals, method="holm")
    return [bool(x) for x in rej], [float(x) for x in p_adj]


def summarize_pairwise(
    per_question: dict[tuple[str, str, str], dict],
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> list[dict]:
    by_crit: dict[str, list[tuple[str, str, dict]]] = defaultdict(list)
    for (ca, cb, crit), payload in per_question.items():
        by_crit[crit].append((ca, cb, payload))

    rows: list[dict] = []
    for crit, items in by_crit.items():
        pvals, raw_rows = [], []
        for ca, cb, payload in items:
            sa, sb = payload["scores_a"], payload["scores_b"]
            mean, lo, hi = bootstrap_ci(sa, n_resamples=n_resamples, alpha=alpha, seed=seed)
            stat, p_raw = paired_wilcoxon(sa, sb)
            pvals.append(p_raw)
            raw_rows.append(
                {
                    "condition_a": ca,
                    "condition_b": cb,
                    "criterion": crit,
                    "winrate_a": round(mean, 2),
                    "ci_low": round(lo, 2),
                    "ci_high": round(hi, 2),
                    "w_stat": round(stat, 4),
                    "p_raw": round(p_raw, 6),
                }
            )
        _, p_adj = holm_bonferroni(pvals)
        for row, p_holm in zip(raw_rows, p_adj):
            row["p_holm"] = round(p_holm, 6)
            row["significant"] = p_holm < alpha
            rows.append(row)
    return rows
