"""Train L2-regularized pairwise logistic-loss linear reranker (`config/reranker_weights.json`).

Pure Python stdlib (no external ML dependencies). Trains on dumped 20-dim candidate feature
JSONL (`mixed-bench --dump-v2-features`) with mini-batch Adam, L2 regularization toward
linear priors, and an asymmetric CN-hijack margin hinge penalty.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


DEFAULT_LINEAR_PRIOR: List[float] = [
    1.0,     # f0: lattice_margin (anchored at 1.0)
    -1.3434, # f1: cn_unmatched_ratio
    0.3717,  # f2: cn_avg_bonus
    -2.457,  # f3: has_short_tech_en
    2.7359,  # f4: short_en_x_sent_tech
    2.0875,  # f5: short_en_x_prev_tech
    -2.2,    # f6: short_en_x_sent_prose
    -1.6,    # f7: short_en_x_prev_prose
    1.1715,  # f8: short_en_x_other_en
    1.6,     # f9: short_en_x_workspace_tier2
    0.9,     # f10: short_en_x_app_en_heavy
    -1.0,    # f11: short_en_x_app_cn_heavy
    1.2797,  # f12: tech_cn_in_tech_ctx
    -0.4786, # f13: single_char_cn_ratio
    0.65,    # f14: class_lm_score
    0.85,    # f15: cache_lm_score
    1.0,     # f16: user_context_margin
    -1.0,    # f17: fuzzy_penalty
    0.55,    # f18: prev_english_proper_noun
    0.7,     # f19: clause_consistency
]

FEATURE_NAMES: List[str] = [
    "lattice_margin",
    "cn_unmatched_ratio",
    "cn_avg_bonus",
    "has_short_tech_en",
    "short_en_x_sent_tech",
    "short_en_x_prev_tech",
    "short_en_x_sent_prose",
    "short_en_x_prev_prose",
    "short_en_x_other_en",
    "short_en_x_workspace_tier2",
    "short_en_x_app_en_heavy",
    "short_en_x_app_cn_heavy",
    "tech_cn_in_tech_ctx",
    "single_char_cn_ratio",
    "class_lm_score",
    "cache_lm_score",
    "user_context_margin",
    "fuzzy_penalty",
    "prev_english_proper_noun",
    "clause_consistency",
]


@dataclass
class PairExample:
    pos: List[float]
    neg: List[float]
    weight: float
    is_hijack_pair: bool


@dataclass
class QueryGroup:
    query_id: str
    is_pure_cn: bool
    candidates: List[Tuple[List[float], bool, bool]]  # (features, is_gold, is_cn_hijack)


def sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def pad_features(vec: Sequence[float], target_dim: int) -> List[float]:
    if len(vec) >= target_dim:
        return [float(v) for v in vec[:target_dim]]
    return [float(v) for v in vec] + [0.0] * (target_dim - len(vec))


def load_dataset(
    feature_paths: Sequence[Path],
    target_dim: int,
    fp_weight: float = 4.0,
) -> Tuple[List[PairExample], List[QueryGroup]]:
    pairs: List[PairExample] = []
    groups: List[QueryGroup] = []

    for path in feature_paths:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                cands = row.get("candidates", [])
                gold_cands = [c for c in cands if c.get("is_gold")]
                if not gold_cands:
                    continue

                is_pure_cn = bool(row.get("is_pure_cn_target", False))
                group_cands: List[Tuple[List[float], bool, bool]] = []
                for c in cands:
                    feats = pad_features(c["features"], target_dim)
                    group_cands.append((feats, bool(c.get("is_gold")), bool(c.get("is_cn_hijack"))))
                groups.append(QueryGroup(str(row.get("id", "")), is_pure_cn, group_cands))

                pos_feats = pad_features(gold_cands[0]["features"], target_dim)
                for neg in cands:
                    if neg.get("is_gold"):
                        continue
                    neg_feats = pad_features(neg["features"], target_dim)
                    is_hijack = is_pure_cn and bool(neg.get("is_cn_hijack"))
                    weight = fp_weight if is_hijack else 1.0
                    pairs.append(PairExample(pos=pos_feats, neg=neg_feats, weight=weight, is_hijack_pair=is_hijack))

    return pairs, groups


class LinearRerankerModel:
    def __init__(self, input_dim: int, linear_prior: Sequence[float]) -> None:
        self.input_dim = input_dim
        self.linear_prior = pad_features(linear_prior, input_dim)
        self.w_linear = list(self.linear_prior)
        self.b2: float = 0.0

    def score(self, x: Sequence[float]) -> float:
        return sum(self.w_linear[i] * x[i] for i in range(self.input_dim)) + self.b2

    def clamp_domain_invariants(self) -> None:
        if self.input_dim > 0:
            self.w_linear[0] = 1.0
        if self.input_dim > 3:
            self.w_linear[3] = min(self.w_linear[3], -1.0)
        if self.input_dim > 6:
            self.w_linear[6] = min(self.w_linear[6], -0.5)
        if self.input_dim > 7:
            self.w_linear[7] = min(self.w_linear[7], -0.5)
        if self.input_dim > 9:
            self.w_linear[9] = max(self.w_linear[9], 0.8)
        if self.input_dim > 10:
            self.w_linear[10] = max(self.w_linear[10], 0.4)
        if self.input_dim > 11:
            self.w_linear[11] = min(self.w_linear[11], -0.4)
        if self.input_dim > 17:
            self.w_linear[17] = min(self.w_linear[17], -0.2)

    def to_payload(self) -> Dict[str, object]:
        names = FEATURE_NAMES[: self.input_dim]
        if len(names) < self.input_dim:
            names = names + [f"feature_{i}" for i in range(len(names), self.input_dim)]
        return {
            "version": 2,
            "inputDim": self.input_dim,
            "featureNames": names,
            "wLinear": [round(v, 6) for v in self.w_linear],
            "b2": round(self.b2, 6),
        }


def evaluate_groups(model: LinearRerankerModel, groups: Sequence[QueryGroup]) -> Tuple[int, int, int, int]:
    top1 = 0
    hijacks = 0
    pure_cn = 0
    for g in groups:
        if g.is_pure_cn:
            pure_cn += 1
        best_idx = 0
        best_score = -1e18
        for idx, (feats, _, _) in enumerate(g.candidates):
            s = model.score(feats)
            if s > best_score:
                best_score = s
                best_idx = idx
        _, is_gold, is_hijack = g.candidates[best_idx]
        if is_gold:
            top1 += 1
        if g.is_pure_cn and is_hijack:
            hijacks += 1
    return top1, len(groups), hijacks, pure_cn


def train_reranker(
    pairs: List[PairExample],
    model: LinearRerankerModel,
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 0.02,
    l2_linear: float = 0.05,
    hijack_margin_target: float = 1.5,
    hijack_margin_weight: float = 1.5,
    seed: int = 42,
) -> None:
    if not pairs:
        return

    d = model.input_dim
    rng = random.Random(seed)
    m_lin, v_lin = [0.0] * d, [0.0] * d
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    indices = list(range(len(pairs)))
    for _epoch in range(epochs):
        rng.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            inv_bs = 1.0 / max(1, len(batch_idx))
            step += 1

            g_lin = [l2_linear * (model.w_linear[i] - model.linear_prior[i]) for i in range(d)]

            for idx in batch_idx:
                ex = pairs[idx]
                margin = model.score(ex.pos) - model.score(ex.neg)
                d_margin = -ex.weight * (1.0 - sigmoid(margin)) * inv_bs
                if ex.is_hijack_pair and margin < hijack_margin_target:
                    d_margin -= hijack_margin_weight * inv_bs
                for i in range(d):
                    g_lin[i] += d_margin * (ex.pos[i] - ex.neg[i])

            g_lin[0] = 0.0
            b1_corr = 1.0 - beta1**step
            b2_corr = 1.0 - beta2**step
            for i in range(1, d):
                m_lin[i] = beta1 * m_lin[i] + (1.0 - beta1) * g_lin[i]
                v_lin[i] = beta2 * v_lin[i] + (1.0 - beta2) * (g_lin[i] * g_lin[i])
                model.w_linear[i] -= lr * (m_lin[i] / b1_corr) / (math.sqrt(v_lin[i] / b2_corr) + eps)

            model.clamp_domain_invariants()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train linear CandidateReranker weights.")
    parser.add_argument("--features", type=Path, action="append", required=True, help="Dumped candidate feature JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Output reranker_weights.json path")
    parser.add_argument("--input-dim", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--l2-linear", type=float, default=0.05)
    parser.add_argument("--fp-weight", type=float, default=4.0)
    parser.add_argument("--hijack-margin", type=float, default=1.5)
    parser.add_argument("--hijack-weight", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pairs, groups = load_dataset(args.features, target_dim=args.input_dim, fp_weight=args.fp_weight)
    model = LinearRerankerModel(input_dim=args.input_dim, linear_prior=DEFAULT_LINEAR_PRIOR)

    before_top1, total_q, before_fp, total_cn = evaluate_groups(model, groups)
    train_reranker(
        pairs=pairs,
        model=model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        l2_linear=args.l2_linear,
        hijack_margin_target=args.hijack_margin,
        hijack_margin_weight=args.hijack_weight,
        seed=args.seed,
    )
    after_top1, _, after_fp, _ = evaluate_groups(model, groups)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model.to_payload(), indent=2) + "\n", encoding="utf-8")

    print(
        f"Trained on {total_q} queries ({len(pairs)} pairs) -> {args.output} "
        f"({args.output.stat().st_size} bytes)"
    )
    print(f"  Train Top1     : {before_top1}/{total_q} -> {after_top1}/{total_q}")
    print(f"  Train CN-Hijack: {before_fp}/{total_cn} -> {after_fp}/{total_cn}")


if __name__ == "__main__":
    main()
