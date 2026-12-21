"""Paired document-level (cluster) bootstrap for ratio metrics.

Every evaluation metric is a ratio of per-document sums, e.g. EA/100c = 100 * Σ extra_actions / Σ target_chars.
Baseline and current runs are paired on the same documents, and documents are the resampling
unit so clauses sharing context / `UserMemory` state within a document are not treated as independent.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

# (numerator, denominator) per document, e.g. (extra_actions, target_chars).
DocRatio = Tuple[float, float]


@dataclass(frozen=True)
class PairedComparison:
    baseline: float
    current: float
    delta: float
    ci_low: float
    ci_high: float
    n_docs: int
    verdict: str  # "improved" | "regressed" | "no_significant_change"


def _ratio(num: float, den: float, scale: float) -> float:
    return scale * num / den if den else 0.0


def paired_cluster_bootstrap(
    baseline: Mapping[str, DocRatio],
    current: Mapping[str, DocRatio],
    *,
    scale: float = 100.0,
    lower_is_better: bool = True,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> PairedComparison:
    """Percentile CI of Δ = current − baseline, resampling documents present in both runs.

    The verdict is three-state: the whole CI on the better side of 0 -> improved, whole CI on the
    worse side -> regressed, otherwise no significant change.
    """
    ids = sorted(baseline.keys() & current.keys())
    if not ids:
        raise ValueError("no paired documents between baseline and current")
    bn = [baseline[i][0] for i in ids]
    bd = [baseline[i][1] for i in ids]
    cn = [current[i][0] for i in ids]
    cd = [current[i][1] for i in ids]

    base_value = _ratio(sum(bn), sum(bd), scale)
    cur_value = _ratio(sum(cn), sum(cd), scale)

    rng = random.Random(seed)
    n = len(ids)
    deltas = []
    for _ in range(n_resamples):
        sbn = sbd = scn = scd = 0.0
        for _ in range(n):
            j = rng.randrange(n)
            sbn += bn[j]
            sbd += bd[j]
            scn += cn[j]
            scd += cd[j]
        deltas.append(_ratio(scn, scd, scale) - _ratio(sbn, sbd, scale))
    deltas.sort()
    lo = deltas[int((alpha / 2) * (n_resamples - 1))]
    hi = deltas[int((1 - alpha / 2) * (n_resamples - 1))]

    better_low, better_high = (hi < 0, lo > 0) if lower_is_better else (lo > 0, hi < 0)
    if better_low:
        verdict = "improved"
    elif better_high:
        verdict = "regressed"
    else:
        verdict = "no_significant_change"
    return PairedComparison(
        baseline=base_value,
        current=cur_value,
        delta=cur_value - base_value,
        ci_low=lo,
        ci_high=hi,
        n_docs=n,
        verdict=verdict,
    )


def per_document_ratio(rows, doc_key: str, num_key: str, den_key: str) -> Dict[str, DocRatio]:
    """Aggregate per-clause result rows into per-document (Σ numerator, Σ denominator)."""
    out: Dict[str, list] = {}
    for r in rows:
        acc = out.setdefault(r[doc_key], [0.0, 0.0])
        acc[0] += float(r[num_key])
        acc[1] += float(r[den_key])
    return {k: (v[0], v[1]) for k, v in out.items()}


def clopper_pearson_upper(failures: int, total: int, alpha: float = 0.05) -> Optional[float]:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound for a binomial rate."""
    if total <= 0:
        return None
    if failures >= total:
        return 1.0
    if failures <= 0:
        return 1.0 - (alpha ** (1.0 / total))

    def _binom_cdf(k: int, n: int, p: float) -> float:
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 0.0
        log_p, log_q = math.log(p), math.log(1.0 - p)
        log_n_fact = math.lgamma(n + 1)
        return sum(
            math.exp(log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q)
            for i in range(k + 1)
        )

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(failures, total, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi
