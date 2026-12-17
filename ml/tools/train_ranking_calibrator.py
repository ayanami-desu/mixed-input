#!/usr/bin/env python3
"""Offline data-driven ranking calibrator trainer for MixedInput.

Fits a regularized pairwise/listwise linear ranking model over exact runtime
`CandidateFeatureRecord` dumps exported by `mixed-bench --dump-features`,
optimizing action-cost weighted ranking metrics (`Reachable@1/2/3`,
`Mean Extra Actions`) subject to a strict CN-Hijack FPR red-line.

Zero external dependencies (Python 3 stdlib only).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


BASE_FEATURE_NAMES = [
    "p1_score",
    "p2_unnorm_lp",
    "lex_score",
    "has_en",
    "n_switches",
    "n_spaces",
    "char_len",
    "cn_ratio",
]

EXTRA_FEATURE_NAMES = [
    "lang_prior_en",
    "lang_prior_non_cn",
    "verified_lex",
    "known_clean_en",
    "cjk_ctx_en",
    "empty_ctx_rescorer_scale",
    "empty_ctx_lex_prior_weight",
    "app_prior_scale",
]

DEFAULT_EXTRA_WEIGHTS: dict[str, float] = {
    "lang_prior_en": 0.0,
    "lang_prior_non_cn": 0.0,
    "verified_lex": 0.0,
    "known_clean_en": 0.0,
    "cjk_ctx_en": 0.0,
    "empty_ctx_rescorer_scale": 0.20,
    "empty_ctx_lex_prior_weight": 0.70,
    "app_prior_scale": 1.0,
}

# Parameter indices in the 16-element theta vector:
# [0..7]: base calibrator weights
# [8]:  lang_prior_en
# [9]:  lang_prior_non_cn
# [10]: verified_lex
# [11]: known_clean_en
# [12]: cjk_ctx_en
# [13]: empty_ctx_rescorer_scale
# [14]: empty_ctx_lex_prior_weight
# [15]: app_prior_scale
PARAM_NAMES = BASE_FEATURE_NAMES + EXTRA_FEATURE_NAMES


def contains_ascii_letter(text: str) -> bool:
    return any(ch.isascii() and ch.isalpha() for ch in text)


def load_calibrator_theta(path: Path) -> tuple[list[float], dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    weights = [float(x) for x in raw["weights"]]
    if len(weights) != 8:
        raise ValueError(f"Expected 8 base weights in {path}, got {len(weights)}")
    extra = raw.get("extra_weights")
    if not isinstance(extra, dict):
        raise ValueError(f"Missing required v2 'extra_weights' block in {path}")
    missing = [name for name in EXTRA_FEATURE_NAMES if name not in extra]
    if missing:
        raise ValueError(f"Missing required extra_weights keys in {path}: {missing}")
    theta = weights + [float(extra[name]) for name in EXTRA_FEATURE_NAMES]
    return theta, raw


def theta_to_calibrator_json(
    theta: list[float],
    template: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out = dict(template)
    out["feature_names"] = list(BASE_FEATURE_NAMES)
    out["weights"] = [round(float(x), 6) for x in theta[:8]]
    out["extra_weights"] = {
        name: round(float(theta[8 + idx]), 6)
        for idx, name in enumerate(EXTRA_FEATURE_NAMES)
    }
    if metadata is not None:
        out["calibration_metadata"] = metadata
    return out


def candidate_score_and_grad(
    cand: dict[str, Any],
    theta: list[float],
    baseline_theta: list[float],
) -> tuple[float, list[float]]:
    """Reproduce exact Swift `CandidateFeatures.totalScore` + dynamic safety adjustments.

    Returns `(score, d_score / d_theta)` for gradient-based optimization.
    """
    grad = [0.0] * len(theta)
    mode = cand["scoreMode"]
    if mode in ("tail", "deferred_edit"):
        return float(cand["currentFinalScore"]), grad

    p1 = float(cand["p1Score"])
    p2 = float(cand["p2Score"])
    lex = float(cand["lexScore"])
    lex_prior = cand.get("lexiconPrior")
    has_en = 1.0 if cand["hasEn"] else 0.0
    n_switches = float(cand["nSwitches"])
    n_spaces = float(cand["nSpaces"])
    char_len = float(cand["charLen"])
    cn_ratio = float(cand["cnRatio"])
    lang_centered = float(cand["languagePrior"]) - 0.5
    is_ver_lex = 1.0 if cand["isVerifiedLex"] else 0.0
    is_clean_en = 1.0 if cand["isKnownCleanEn"] else 0.0
    cjk_en = 1.0 if (cand["precedingEndsWithCJK"] and cand["hasEn"]) else 0.0
    app_prior_delta = float(cand["appPriorDelta"])
    fixed_pers = float(cand["fixedPersonalizationDelta"])
    empty_uni = bool(cand["emptyCtxUnigramActive"]) and (lex_prior is not None)

    # Separate static safety penalty from the baseline w-dependent safety deductions.
    raw_safety = float(cand["safetyPenalty"])
    base_dyn_safety = 0.0
    if cand.get("unverifiedSplicePenaltyActive"):
        base_dyn_safety -= baseline_theta[3]
    if cand.get("cjkShortEnNeutralizeActive"):
        len_delta = float(cand.get("cjkShortEnLenDelta", 0))
        base_dyn_safety -= max(
            0.0, baseline_theta[3] - baseline_theta[7] + baseline_theta[6] * len_delta
        )
    static_safety = raw_safety - base_dyn_safety

    # Recompute w-dependent safety penalty under current theta.
    dyn_safety = 0.0
    if cand.get("unverifiedSplicePenaltyActive"):
        dyn_safety -= theta[3]
        grad[3] -= 1.0
    if cand.get("cjkShortEnNeutralizeActive"):
        len_delta = float(cand.get("cjkShortEnLenDelta", 0))
        expr = theta[3] - theta[7] + theta[6] * len_delta
        if expr > 0.0:
            dyn_safety -= expr
            grad[3] -= 1.0
            grad[7] += 1.0
            grad[6] -= len_delta

    score = fixed_pers + app_prior_delta * theta[15] + static_safety + dyn_safety
    grad[15] += app_prior_delta

    if mode == "decoder_only":
        return p1 + score, grad

    if mode == "unrescored":
        score += theta[0] * p1 + theta[1] * p2 + theta[2] * lex
        grad[0] += p1
        grad[1] += p2
        grad[2] += lex
        return score, grad

    # rescored or early_exit
    f_lang_en = has_en * lang_centered
    f_lang_non_cn = (1.0 - cn_ratio) * lang_centered
    structural = (
        theta[3] * has_en
        + theta[4] * n_switches
        + theta[5] * n_spaces
        + theta[6] * char_len
        + theta[7] * cn_ratio
        + theta[8] * f_lang_en
        + theta[9] * f_lang_non_cn
        + theta[10] * is_ver_lex
        + theta[11] * is_clean_en
        + theta[12] * cjk_en
    )
    grad[3] += has_en
    grad[4] += n_switches
    grad[5] += n_spaces
    grad[6] += char_len
    grad[7] += cn_ratio
    grad[8] += f_lang_en
    grad[9] += f_lang_non_cn
    grad[10] += is_ver_lex
    grad[11] += is_clean_en
    grad[12] += cjk_en

    if mode == "early_exit":
        score += theta[0] * p1 + theta[2] * lex + structural
        grad[0] += p1
        grad[2] += lex
        return score, grad

    # rescored
    if empty_uni:
        lp = float(lex_prior)
        scale = theta[13]
        score += (
            theta[0] * p1
            + (scale * theta[1]) * p2
            + theta[2] * lex
            + theta[14] * lp
            + structural
        )
        grad[0] += p1
        grad[1] += scale * p2
        grad[13] += theta[1] * p2
        grad[2] += lex
        grad[14] += lp
        return score, grad

    score += theta[0] * p1 + theta[1] * p2 + theta[2] * lex + structural
    grad[0] += p1
    grad[1] += p2
    grad[2] += lex
    return score, grad


def load_feature_dump(paths: list[Path]) -> list[dict[str, Any]]:
    queries: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                queries.append(json.loads(s))
    return queries


def verify_zero_skew(
    queries: list[dict[str, Any]],
    baseline_theta: list[float],
    tol: float = 1e-5,
) -> tuple[float, int]:
    max_diff = 0.0
    checked = 0
    for q in queries:
        for cand in q["candidates"]:
            score, _ = candidate_score_and_grad(cand, baseline_theta, baseline_theta)
            diff = abs(score - float(cand["currentFinalScore"]))
            if diff > max_diff:
                max_diff = diff
            checked += 1
    if max_diff > tol:
        raise RuntimeError(
            f"Train/serve skew detected: max |reconstructed - runtime| = {max_diff:.6g} > {tol}"
        )
    return max_diff, checked


@dataclass
class EvalMetrics:
    total: int
    top1_exact: int
    top1_ci: int
    reachable_1: int
    reachable_2: int
    reachable_3: int
    first_page_7: int
    mean_extra_actions: float
    cn_target_total: int
    cn_hijack_fp: int
    oracle_top1: int

    @property
    def top1_rate(self) -> float:
        return self.top1_exact / max(1, self.total)

    @property
    def reachable_2_rate(self) -> float:
        return self.reachable_2 / max(1, self.total)

    @property
    def reachable_3_rate(self) -> float:
        return self.reachable_3 / max(1, self.total)

    @property
    def cn_hijack_fpr(self) -> float:
        return self.cn_hijack_fp / max(1, self.cn_target_total)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "top1_exact": self.top1_exact,
            "top1_rate": round(self.top1_rate, 6),
            "top1_ci": self.top1_ci,
            "reachable_1": round(self.top1_rate, 6),
            "reachable_2": round(self.reachable_2_rate, 6),
            "reachable_3": round(self.reachable_3_rate, 6),
            "first_page_7": round(self.first_page_7 / max(1, self.total), 6),
            "mean_extra_actions": round(self.mean_extra_actions, 4),
            "cn_target_total": self.cn_target_total,
            "cn_hijack_fp": self.cn_hijack_fp,
            "cn_hijack_fpr": round(self.cn_hijack_fpr, 6),
            "oracle_top1": self.oracle_top1,
        }


def evaluate_queries(
    queries: list[dict[str, Any]],
    theta: list[float],
    baseline_theta: list[float],
) -> EvalMetrics:
    total = 0
    top1_exact = 0
    top1_ci = 0
    r1 = 0
    r2 = 0
    r3 = 0
    fp7 = 0
    total_extra = 0.0
    cn_total = 0
    cn_fp = 0
    oracle_top1 = 0

    for q in queries:
        expected = q["expected"]
        exp_lower = expected.lower()
        is_pure_cn = bool(q["is_pure_cn_target"])
        cands = q["candidates"]
        if not cands:
            continue
        total += 1
        if is_pure_cn:
            cn_total += 1

        scored = []
        min_tier_for_exact = None
        min_tier_overall = 99
        for cand in cands:
            sc, _ = candidate_score_and_grad(cand, theta, baseline_theta)
            tier = int(cand["tier"])
            if not cand["forgotten"] and not cand["incompleteTail"]:
                if tier < min_tier_overall:
                    min_tier_overall = tier
                if cand["resolvedText"] == expected:
                    if min_tier_for_exact is None or tier < min_tier_for_exact:
                        min_tier_for_exact = tier
            scored.append((
                1 if cand["forgotten"] else 0,
                1 if cand["incompleteTail"] else 0,
                tier,
                -sc,
                int(cand["origIdx"]),
                cand["resolvedText"],
            ))
        scored.sort()

        if min_tier_for_exact is not None and min_tier_for_exact == min_tier_overall:
            oracle_top1 += 1

        deduped: list[str] = []
        seen: set[str] = set()
        for item in scored:
            txt = item[5]
            if txt not in seen:
                seen.add(txt)
                deduped.append(txt)

        top_text = deduped[0] if deduped else ""
        if top_text == expected:
            top1_exact += 1
        if top_text.lower() == exp_lower:
            top1_ci += 1
        if is_pure_cn and contains_ascii_letter(top_text):
            cn_fp += 1

        try:
            rank = deduped.index(expected)
        except ValueError:
            rank = -1

        if rank == 0:
            r1 += 1
            r2 += 1
            r3 += 1
            fp7 += 1
            extra = 0
        elif rank > 0:
            if rank < 2:
                r2 += 1
            if rank < 3:
                r3 += 1
            if rank < 7:
                fp7 += 1
                extra = 1
            else:
                extra = 1 + (rank // 7)
        else:
            extra = 4
        total_extra += extra

    return EvalMetrics(
        total=total,
        top1_exact=top1_exact,
        top1_ci=top1_ci,
        reachable_1=r1,
        reachable_2=r2,
        reachable_3=r3,
        first_page_7=fp7,
        mean_extra_actions=total_extra / max(1, total),
        cn_target_total=cn_total,
        cn_hijack_fp=cn_fp,
        oracle_top1=oracle_top1,
    )


def get_trainable_indices(mode: str) -> list[int]:
    if mode == "base8":
        return [0, 1, 2, 3, 4, 5, 6, 7]
    if mode == "extra_only":
        return [8, 9, 10, 11, 12, 13, 14]
    if mode == "anchored_structural":
        return [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    if mode == "joint":
        return [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    if mode == "joint_with_app":
        return list(range(16))
    if mode == "pipeline_v2":
        # Clean Pipeline v2 subset: drops dead `lex_score` (2) and `lang_prior_*` (8, 9),
        # allowing `has_en` (3) and `cn_ratio` (7) to balance freely without legacy patch bias.
        return [0, 1, 3, 4, 5, 6, 7, 10, 11, 12, 14]
    raise ValueError(f"Unknown training mode: {mode}")


def prepare_trainable_groups(
    queries: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]]:
    """Extract (query, positives, negatives) strictly within the winning active tier."""
    groups = []
    for q in queries:
        expected = q["expected"]
        active = [
            c
            for c in q["candidates"]
            if not c["forgotten"]
            and not c["incompleteTail"]
            and c["scoreMode"] in ("rescored", "early_exit")
        ]
        if len(active) < 2:
            continue
        min_tier = min(int(c["tier"]) for c in active)
        same_tier = [c for c in active if int(c["tier"]) == min_tier]
        if len(same_tier) < 2:
            continue
        positives = [c for c in same_tier if c["resolvedText"] == expected]
        if not positives:
            # Fall back to case-insensitive match when exact casing wasn't resolved
            exp_l = expected.lower()
            positives = [c for c in same_tier if c["resolvedText"].lower() == exp_l]
        if not positives:
            continue
        pos_texts = {c["resolvedText"] for c in positives}
        negatives = [c for c in same_tier if c["resolvedText"] not in pos_texts]
        if not negatives:
            continue
        groups.append((q, positives, negatives))
    return groups


def fit_calibrator(
    train_queries: list[dict[str, Any]],
    baseline_theta: list[float],
    *,
    mode: str = "joint",
    l2_anchor: float = 0.05,
    hijack_penalty_weight: float = 8.0,
    margin: float = 0.35,
    temperature: float = 1.0,
    lr: float = 0.03,
    epochs: int = 120,
    preserve_neural_scale: bool = True,
    seed: int = 42,
) -> list[float]:
    """Fit linear ranker via proximal Adam on action-cost weighted pairwise logistic loss."""
    groups = prepare_trainable_groups(train_queries)
    if not groups:
        return list(baseline_theta)

    trainable = set(get_trainable_indices(mode))
    theta = list(baseline_theta)
    if mode == "pipeline_v2":
        # Zero dead features (`lex_score`, `lang_prior_*`) and center structural L2 anchor at 0.0
        # so legacy pro-EN bias (+0.54 has_en / -0.75 cn_ratio) is not artificially preserved.
        theta[2] = 0.0
        theta[8] = 0.0
        theta[9] = 0.0
    l2_targets = list(baseline_theta)
    if mode == "pipeline_v2":
        for j in (3, 4, 5, 6, 7, 10, 11, 12):
            l2_targets[j] = 0.0
    dim = len(theta)
    m = [0.0] * dim
    v = [0.0] * dim
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    inv_n = 1.0 / float(len(groups))

    # Clamp bounds to prevent degenerate inversions of core neural/scale weights
    bounds: dict[int, tuple[float, float]] = {
        0: (0.15, 2.0),   # p1_score must remain positive
        1: (0.15, 2.0),   # p2_unnorm_lp must remain positive
        13: (0.05, 0.80), # empty_ctx_rescorer_scale
        14: (0.10, 1.50), # empty_ctx_lex_prior_weight
        15: (0.30, 1.80), # app_prior_scale
    }

    rng = random.Random(seed)
    order = list(range(len(groups)))
    base_neural_sum = baseline_theta[0] + baseline_theta[1]

    for step in range(1, epochs + 1):
        rng.shuffle(order)
        grad_sum = [0.0] * dim

        for gi in order:
            q, positives, negatives = groups[gi]
            is_pure_cn = bool(q["is_pure_cn_target"])

            # Use the highest-scoring positive candidate (best representative)
            best_pos = None
            best_pos_score = -1e18
            best_pos_grad: list[float] = []
            for p in positives:
                ps, pg = candidate_score_and_grad(p, theta, baseline_theta)
                if ps > best_pos_score:
                    best_pos_score = ps
                    best_pos_grad = pg
                    best_pos = p

            # Rank negatives so top-competing negatives get higher action-cost weight
            neg_evals = []
            for n in negatives:
                ns, ng = candidate_score_and_grad(n, theta, baseline_theta)
                neg_evals.append((ns, ng, n))
            neg_evals.sort(key=lambda x: -x[0])

            for rank_idx, (ns, ng, n_cand) in enumerate(neg_evals):
                # Focus strongly on top-3 competitors (drives Reachable@1/2/3 & Mean Extra Actions)
                rank_w = 1.5 if rank_idx == 0 else (1.0 if rank_idx < 3 else 0.4)
                is_hijack_neg = is_pure_cn and contains_ascii_letter(n_cand["resolvedText"])
                pair_w = rank_w * (hijack_penalty_weight if is_hijack_neg else 1.0)
                if is_hijack_neg:
                    eff_margin = margin + 0.45
                else:
                    eff_margin = margin

                diff = (best_pos_score - ns - eff_margin) / temperature
                if diff > 30.0:
                    prob = 0.0
                elif diff < -30.0:
                    prob = 1.0
                else:
                    prob = 1.0 / (1.0 + math.exp(diff))

                coeff = -pair_w * prob / temperature
                for j in trainable:
                    grad_sum[j] += coeff * (best_pos_grad[j] - ng[j])

        # Average gradient + proximal L2 regularization toward proven baseline anchor
        step_lr = lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, epochs)))
        b1_corr = 1.0 - (beta1 ** step)
        b2_corr = 1.0 - (beta2 ** step)
        for j in trainable:
            g = grad_sum[j] * inv_n + l2_anchor * (theta[j] - l2_targets[j])
            m[j] = beta1 * m[j] + (1.0 - beta1) * g
            v[j] = beta2 * v[j] + (1.0 - beta2) * (g * g)
            m_hat = m[j] / b1_corr
            v_hat = v[j] / b2_corr
            theta[j] -= step_lr * m_hat / (math.sqrt(v_hat) + eps)
            if j in bounds:
                lo, hi = bounds[j]
                theta[j] = max(lo, min(hi, theta[j]))

    if preserve_neural_scale and 0 in trainable and 1 in trainable:
        cur_sum = theta[0] + theta[1]
        if cur_sum > 1e-6:
            scale = base_neural_sum / cur_sum
            for idx in range(13):
                theta[idx] *= scale
            theta[14] *= scale
            # Never let post-hoc scale normalization inflate static EN-over-CN bias
            # or character-length bias (4-letter EN vs 2-char CN) above baseline.
            theta[3] = min(theta[3], baseline_theta[3])
            theta[6] = min(theta[6], max(baseline_theta[6], 0.05))
            theta[7] = max(theta[7], baseline_theta[7])

    return theta


def run_kfold_cv(
    queries: list[dict[str, Any]],
    baseline_theta: list[float],
    *,
    folds: int,
    mode: str,
    l2_anchor: float,
    hijack_penalty_weight: float,
    margin: float,
    lr: float,
    epochs: int,
    seed: int,
) -> tuple[EvalMetrics, EvalMetrics]:
    rng = random.Random(seed)
    indices = list(range(len(queries)))
    rng.shuffle(indices)
    fold_buckets: list[list[int]] = [[] for _ in range(folds)]
    for pos, idx in enumerate(indices):
        fold_buckets[pos % folds].append(idx)

    oof_base_queries: list[dict[str, Any]] = []
    oof_fit_preds = {
        "total": 0,
        "top1_exact": 0,
        "top1_ci": 0,
        "r1": 0,
        "r2": 0,
        "r3": 0,
        "fp7": 0,
        "extra": 0.0,
        "cn_total": 0,
        "cn_fp": 0,
        "oracle": 0,
    }

    for f in range(folds):
        val_set = set(fold_buckets[f])
        train_q = [queries[i] for i in range(len(queries)) if i not in val_set]
        val_q = [queries[i] for i in fold_buckets[f]]
        oof_base_queries.extend(val_q)
        fitted = fit_calibrator(
            train_q,
            baseline_theta,
            mode=mode,
            l2_anchor=l2_anchor,
            hijack_penalty_weight=hijack_penalty_weight,
            margin=margin,
            lr=lr,
            epochs=epochs,
            seed=seed + f,
        )
        m = evaluate_queries(val_q, fitted, baseline_theta)
        oof_fit_preds["total"] += m.total
        oof_fit_preds["top1_exact"] += m.top1_exact
        oof_fit_preds["top1_ci"] += m.top1_ci
        oof_fit_preds["r1"] += m.reachable_1
        oof_fit_preds["r2"] += m.reachable_2
        oof_fit_preds["r3"] += m.reachable_3
        oof_fit_preds["fp7"] += m.first_page_7
        oof_fit_preds["extra"] += m.mean_extra_actions * m.total
        oof_fit_preds["cn_total"] += m.cn_target_total
        oof_fit_preds["cn_fp"] += m.cn_hijack_fp
        oof_fit_preds["oracle"] += m.oracle_top1

    base_metrics = evaluate_queries(oof_base_queries, baseline_theta, baseline_theta)
    tot = max(1, oof_fit_preds["total"])
    fit_metrics = EvalMetrics(
        total=oof_fit_preds["total"],
        top1_exact=oof_fit_preds["top1_exact"],
        top1_ci=oof_fit_preds["top1_ci"],
        reachable_1=oof_fit_preds["r1"],
        reachable_2=oof_fit_preds["r2"],
        reachable_3=oof_fit_preds["r3"],
        first_page_7=oof_fit_preds["fp7"],
        mean_extra_actions=oof_fit_preds["extra"] / tot,
        cn_target_total=oof_fit_preds["cn_total"],
        cn_hijack_fp=oof_fit_preds["cn_fp"],
        oracle_top1=oof_fit_preds["oracle"],
    )
    return base_metrics, fit_metrics


def format_metrics_line(label: str, m: EvalMetrics) -> str:
    return (
        f"{label:24s} | Top1={m.top1_exact:4d}/{m.total:4d} ({m.top1_rate*100:5.2f}%) "
        f"| R@2={m.reachable_2_rate*100:5.2f}% R@3={m.reachable_3_rate*100:5.2f}% "
        f"| ExtraAct={m.mean_extra_actions:.4f} "
        f"| CN-FP={m.cn_hijack_fp:2d}/{m.cn_target_total:4d} ({m.cn_hijack_fpr*100:4.2f}%)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train MixedInput ranking calibrator from runtime feature dumps.")
    parser.add_argument("--train-features", nargs="+", required=True, help="One or more training feature JSONL files.")
    parser.add_argument("--val-features", nargs="*", default=[], help="Optional heldout Dev validation feature JSONL files.")
    parser.add_argument("--guard-features", nargs="*", default=[], help="Optional CN-hijack guard feature JSONL files.")
    parser.add_argument("--base-calibrator", required=True, help="Baseline calibrator.json path.")
    parser.add_argument("--mode", choices=["base8", "extra_only", "anchored_structural", "joint", "joint_with_app", "pipeline_v2"], default="joint")
    parser.add_argument("--l2", type=float, default=0.08, help="Proximal L2 regularization toward baseline.")
    parser.add_argument("--hijack-weight", type=float, default=10.0, help="Pairwise weight multiplier for CN-hijack negatives.")
    parser.add_argument("--margin", type=float, default=0.35, help="Pairwise target margin.")
    parser.add_argument("--lr", type=float, default=0.03, help="Initial Adam learning rate.")
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs.")
    parser.add_argument("--folds", type=int, default=5, help="K-fold CV folds (0 to skip CV).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", help="Optional path to write fitted calibrator JSON.")
    parser.add_argument("--report-json", help="Optional path to write JSON calibration report.")
    args = parser.parse_args()

    base_path = Path(args.base_calibrator)
    baseline_theta, template = load_calibrator_theta(base_path)

    train_queries = load_feature_dump([Path(p) for p in args.train_features])
    val_queries = load_feature_dump([Path(p) for p in args.val_features]) if args.val_features else []
    guard_queries = load_feature_dump([Path(p) for p in args.guard_features]) if args.guard_features else []

    max_diff, n_checked = verify_zero_skew(train_queries + val_queries + guard_queries, baseline_theta)
    print(f"[Calibrator] Zero-skew verified across {n_checked} candidates (max |diff| = {max_diff:.2e})")
    trainable_groups = prepare_trainable_groups(train_queries)
    print(f"[Calibrator] Train queries={len(train_queries)} (trainable_groups={len(trainable_groups)}), val={len(val_queries)}, guard={len(guard_queries)}")

    cv_report: dict[str, Any] = {}
    if args.folds >= 2:
        cv_base, cv_fit = run_kfold_cv(
            train_queries,
            baseline_theta,
            folds=args.folds,
            mode=args.mode,
            l2_anchor=args.l2,
            hijack_penalty_weight=args.hijack_weight,
            margin=args.margin,
            lr=args.lr,
            epochs=args.epochs,
            seed=args.seed,
        )
        print(format_metrics_line("CV Baseline", cv_base))
        print(format_metrics_line(f"CV Fitted ({args.mode})", cv_fit))
        cv_report = {"baseline": cv_base.to_dict(), "fitted": cv_fit.to_dict()}

    fitted_theta = fit_calibrator(
        train_queries,
        baseline_theta,
        mode=args.mode,
        l2_anchor=args.l2,
        hijack_penalty_weight=args.hijack_weight,
        margin=args.margin,
        lr=args.lr,
        epochs=args.epochs,
        seed=args.seed,
    )

    train_base_m = evaluate_queries(train_queries, baseline_theta, baseline_theta)
    train_fit_m = evaluate_queries(train_queries, fitted_theta, baseline_theta)
    print(format_metrics_line("Train Baseline", train_base_m))
    print(format_metrics_line(f"Train Fitted ({args.mode})", train_fit_m))

    val_report: dict[str, Any] = {}
    if val_queries:
        val_base_m = evaluate_queries(val_queries, baseline_theta, baseline_theta)
        val_fit_m = evaluate_queries(val_queries, fitted_theta, baseline_theta)
        print(format_metrics_line("Val Baseline", val_base_m))
        print(format_metrics_line(f"Val Fitted ({args.mode})", val_fit_m))
        val_report = {"baseline": val_base_m.to_dict(), "fitted": val_fit_m.to_dict()}

    guard_report: dict[str, Any] = {}
    if guard_queries:
        g_base_m = evaluate_queries(guard_queries, baseline_theta, baseline_theta)
        g_fit_m = evaluate_queries(guard_queries, fitted_theta, baseline_theta)
        print(format_metrics_line("Guard Baseline", g_base_m))
        print(format_metrics_line(f"Guard Fitted ({args.mode})", g_fit_m))
        guard_report = {"baseline": g_base_m.to_dict(), "fitted": g_fit_m.to_dict()}

    print("\n[Calibrator] Parameter Delta:")
    for name, b_val, f_val in zip(PARAM_NAMES, baseline_theta, fitted_theta):
        if abs(f_val - b_val) > 1e-5:
            print(f"  {name:28s}: {b_val:+.4f} -> {f_val:+.4f} (delta={f_val - b_val:+.4f})")

    cal_obj = theta_to_calibrator_json(
        fitted_theta,
        template,
        metadata={
            "mode": args.mode,
            "l2": args.l2,
            "hijack_weight": args.hijack_weight,
            "margin": args.margin,
            "epochs": args.epochs,
            "train_queries": len(train_queries),
            "trainable_groups": len(trainable_groups),
        },
    )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(cal_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[Calibrator] Wrote fitted calibrator to {out_path}")

    if args.report_json:
        rep_path = Path(args.report_json)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "zero_skew_max_diff": max_diff,
                    "baseline_theta": dict(zip(PARAM_NAMES, baseline_theta)),
                    "fitted_theta": dict(zip(PARAM_NAMES, fitted_theta)),
                    "cv": cv_report,
                    "train": {"baseline": train_base_m.to_dict(), "fitted": train_fit_m.to_dict()},
                    "val": val_report,
                    "guard": guard_report,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
