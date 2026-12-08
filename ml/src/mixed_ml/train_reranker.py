"""Train L2-regularized pairwise logistic-loss 2-layer MLP + linear skip reranker.

Pure Python stdlib (no external ML dependencies). Trains on dumped candidate feature
JSONL (`mixed-bench --dump-features`, supporting both 14-dim v1 dumps zero-padded to 20
and 20-dim v2 dumps) with mini-batch Adam, L2 regularization toward linear priors, and
an asymmetric CN-hijack margin hinge penalty. Outputs `config/reranker_weights.json`
matching Swift `RerankerModel`.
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


class MLPResidualModel:
    def __init__(self, input_dim: int, hidden_dim: int, linear_prior: Sequence[float], seed: int = 42) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.linear_prior = pad_features(linear_prior, input_dim)
        self.w_linear = list(self.linear_prior)

        rng = random.Random(seed)
        scale1 = math.sqrt(2.0 / max(1, input_dim)) * 0.05
        scale2 = math.sqrt(1.0 / max(1, hidden_dim)) * 0.05
        self.w1: List[List[float]] = [
            [rng.gauss(0.0, scale1) for _ in range(input_dim)]
            for _ in range(hidden_dim)
        ]
        self.b1: List[float] = [0.0] * hidden_dim
        # Alternating tiny weights break ReLU symmetry while starting near zero MLP contribution.
        self.w2: List[float] = [
            (scale2 if h % 2 == 0 else -scale2) for h in range(hidden_dim)
        ]
        self.b2: float = 0.0

    def forward_with_cache(self, x: Sequence[float]) -> Tuple[float, List[float]]:
        score = sum(self.w_linear[i] * x[i] for i in range(self.input_dim)) + self.b2
        hidden_acts: List[float] = [0.0] * self.hidden_dim
        for h in range(self.hidden_dim):
            pre = self.b1[h]
            row = self.w1[h]
            for i in range(self.input_dim):
                pre += row[i] * x[i]
            if pre > 0.0:
                hidden_acts[h] = pre
                score += self.w2[h] * pre
        return score, hidden_acts

    def score(self, x: Sequence[float]) -> float:
        s, _ = self.forward_with_cache(x)
        return s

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
            "hiddenDim": self.hidden_dim,
            "featureNames": names,
            "wLinear": [round(v, 6) for v in self.w_linear],
            "w1": [[round(v, 6) for v in row] for row in self.w1],
            "b1": [round(v, 6) for v in self.b1],
            "w2": [round(v, 6) for v in self.w2],
            "b2": round(self.b2, 6),
        }


def evaluate_groups(model: MLPResidualModel, groups: Sequence[QueryGroup]) -> Tuple[int, int, int, int]:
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
    model: MLPResidualModel,
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 0.02,
    l2_linear: float = 0.05,
    l2_mlp: float = 0.02,
    hijack_margin_target: float = 1.5,
    hijack_margin_weight: float = 1.5,
    seed: int = 42,
) -> None:
    if not pairs:
        return

    d = model.input_dim
    h_dim = model.hidden_dim
    rng = random.Random(seed)

    # Adam moments
    m_lin, v_lin = [0.0] * d, [0.0] * d
    m_w1 = [[0.0] * d for _ in range(h_dim)]
    v_w1 = [[0.0] * d for _ in range(h_dim)]
    m_b1, v_b1 = [0.0] * h_dim, [0.0] * h_dim
    m_w2, v_w2 = [0.0] * h_dim, [0.0] * h_dim
    m_b2, v_b2 = 0.0, 0.0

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
            g_w1 = [[l2_mlp * model.w1[h][i] for i in range(d)] for h in range(h_dim)]
            g_b1 = [l2_mlp * model.b1[h] for h in range(h_dim)]
            g_w2 = [l2_mlp * model.w2[h] for h in range(h_dim)]
            g_b2 = 0.0  # b2 cancels in score(pos) - score(neg), keep anchored at 0

            for idx in batch_idx:
                ex = pairs[idx]
                s_pos, h_pos = model.forward_with_cache(ex.pos)
                s_neg, h_neg = model.forward_with_cache(ex.neg)
                margin = s_pos - s_neg

                # Pairwise logistic loss gradient wrt (s_pos - s_neg)
                d_margin = -ex.weight * (1.0 - sigmoid(margin)) * inv_bs

                # Asymmetric CN-hijack margin hinge penalty
                if ex.is_hijack_pair and margin < hijack_margin_target:
                    d_margin -= hijack_margin_weight * inv_bs

                for i in range(d):
                    g_lin[i] += d_margin * (ex.pos[i] - ex.neg[i])

                for h in range(h_dim):
                    act_pos = h_pos[h]
                    act_neg = h_neg[h]
                    g_w2[h] += d_margin * (act_pos - act_neg)

                    w2h = model.w2[h]
                    if act_pos > 0.0:
                        c_pos = d_margin * w2h
                        g_b1[h] += c_pos
                        for i in range(d):
                            g_w1[h][i] += c_pos * ex.pos[i]
                    if act_neg > 0.0:
                        c_neg = -d_margin * w2h
                        g_b1[h] += c_neg
                        for i in range(d):
                            g_w1[h][i] += c_neg * ex.neg[i]

            # Anchor lattice_margin scale
            g_lin[0] = 0.0
            b1_corr = 1.0 - beta1**step
            b2_corr = 1.0 - beta2**step

            for i in range(1, d):
                m_lin[i] = beta1 * m_lin[i] + (1.0 - beta1) * g_lin[i]
                v_lin[i] = beta2 * v_lin[i] + (1.0 - beta2) * (g_lin[i] * g_lin[i])
                model.w_linear[i] -= lr * (m_lin[i] / b1_corr) / (math.sqrt(v_lin[i] / b2_corr) + eps)

            for h in range(h_dim):
                m_w2[h] = beta1 * m_w2[h] + (1.0 - beta1) * g_w2[h]
                v_w2[h] = beta2 * v_w2[h] + (1.0 - beta2) * (g_w2[h] * g_w2[h])
                model.w2[h] -= lr * (m_w2[h] / b1_corr) / (math.sqrt(v_w2[h] / b2_corr) + eps)

                m_b1[h] = beta1 * m_b1[h] + (1.0 - beta1) * g_b1[h]
                v_b1[h] = beta2 * v_b1[h] + (1.0 - beta2) * (g_b1[h] * g_b1[h])
                model.b1[h] -= lr * (m_b1[h] / b1_corr) / (math.sqrt(v_b1[h] / b2_corr) + eps)

                for i in range(d):
                    g = g_w1[h][i]
                    m_w1[h][i] = beta1 * m_w1[h][i] + (1.0 - beta1) * g
                    v_w1[h][i] = beta2 * v_w1[h][i] + (1.0 - beta2) * (g * g)
                    model.w1[h][i] -= lr * (m_w1[h][i] / b1_corr) / (math.sqrt(v_w1[h][i] / b2_corr) + eps)

            if g_b2 != 0.0:
                m_b2 = beta1 * m_b2 + (1.0 - beta1) * g_b2
                v_b2 = beta2 * v_b2 + (1.0 - beta2) * (g_b2 * g_b2)
                model.b2 -= lr * (m_b2 / b1_corr) / (math.sqrt(v_b2 / b2_corr) + eps)

            model.clamp_domain_invariants()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NeuralPairwiseReranker MLP + linear skip weights.")
    parser.add_argument("--features", type=Path, action="append", required=True, help="Dumped candidate feature JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Output reranker_weights.json path")
    parser.add_argument("--input-dim", type=int, default=20)
    parser.add_argument("--hidden-dim", type=int, default=0, help="Hidden MLP units (default 0: pure linear skip)")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--l2-linear", type=float, default=0.05)
    parser.add_argument("--l2-mlp", type=float, default=0.02)
    parser.add_argument("--fp-weight", type=float, default=4.0)
    parser.add_argument("--hijack-margin", type=float, default=1.5)
    parser.add_argument("--hijack-weight", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pairs, groups = load_dataset(args.features, target_dim=args.input_dim, fp_weight=args.fp_weight)
    model = MLPResidualModel(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        linear_prior=DEFAULT_LINEAR_PRIOR,
        seed=args.seed,
    )

    before_top1, total_q, before_fp, total_cn = evaluate_groups(model, groups)
    train_reranker(
        pairs=pairs,
        model=model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        l2_linear=args.l2_linear,
        l2_mlp=args.l2_mlp,
        hijack_margin_target=args.hijack_margin,
        hijack_margin_weight=args.hijack_weight,
        seed=args.seed,
    )
    after_top1, _, after_fp, _ = evaluate_groups(model, groups)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = model.to_payload()
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"Trained on {total_q} queries ({len(pairs)} pairs) -> {args.output} "
        f"({args.output.stat().st_size} bytes)"
    )
    print(f"  Train Top1     : {before_top1}/{total_q} -> {after_top1}/{total_q}")
    print(f"  Train CN-Hijack: {before_fp}/{total_cn} -> {after_fp}/{total_cn}")


if __name__ == "__main__":
    main()
