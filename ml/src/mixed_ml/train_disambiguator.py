"""Train L2-regularized pairwise RankNet weights for PostLatticeDisambiguator.

Zero external ML dependencies (pure Python + math). Trains ONLY on dumped Swift feature
vectors from `benchmark_v1` (plus optional extra training files), NEVER touching
`benchmark_heldout.jsonl`, with extra hinge/logistic penalty on Chinese-hijack false positives.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List, Tuple


DEFAULT_WEIGHTS = [
    1.00,  # f0: lattice_margin
    -1.40, # f1: cn_unmatched_ratio
    0.35,  # f2: cn_avg_bonus
    -2.40, # f3: has_short_tech_en
    2.80,  # f4: short_en_x_sent_tech
    2.20,  # f5: short_en_x_prev_tech
    -2.20, # f6: short_en_x_sent_prose
    -1.60, # f7: short_en_x_prev_prose
    1.20,  # f8: short_en_x_other_en
    1.60,  # f9: short_en_x_workspace_tier2
    0.90,  # f10: short_en_x_app_en_heavy
    -1.00, # f11: short_en_x_app_cn_heavy
    0.95,  # f12: tech_cn_in_tech_ctx
    -0.55, # f13: single_char_cn_ratio
]

FEATURE_NAMES = [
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
]


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def load_pairs(feature_paths: List[Path], fp_weight: float = 3.0) -> Tuple[List[Tuple[List[float], float]], int]:
    """Build pairwise (f_pos - f_neg, pair_weight) examples from dumped Swift candidate features."""
    pairs: List[Tuple[List[float], float]] = []
    used_rows = 0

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
                used_rows += 1
                pos = gold_cands[0]["features"]
                is_pure_cn = bool(row.get("is_pure_cn_target", False))
                for neg in cands:
                    if neg.get("is_gold"):
                        continue
                    diff = [p - n for p, n in zip(pos, neg["features"])]
                    w = fp_weight if (is_pure_cn and neg.get("is_cn_hijack")) else 1.0
                    pairs.append((diff, w))
    return pairs, used_rows


def train_pairwise_ranker(
    pairs: List[Tuple[List[float], float]],
    prior: List[float],
    l2_prior: float = 0.25,
    lr: float = 0.05,
    epochs: int = 200,
) -> List[float]:
    """L2-regularized pairwise logistic regression anchored toward `prior` weights."""
    dim = len(prior)
    w = list(prior)
    # Adam optimizer for fast, stable convergence on small-to-medium feature sets
    m = [0.0] * dim
    v = [0.0] * dim
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n_pairs = max(len(pairs), 1)
    for t in range(1, epochs + 1):
        grad = [l2_prior * (w[j] - prior[j]) for j in range(dim)]
        for diff, pw in pairs:
            margin = sum(w[j] * diff[j] for j in range(dim))
            # d/dw [ -pw * log(sigmoid(margin)) ] = -pw * (1 - sigmoid(margin)) * diff
            coeff = -pw * (1.0 - sigmoid(margin)) / n_pairs
            for j in range(dim):
                grad[j] += coeff * diff[j]

        # Keep f0 (lattice_margin) strictly anchored at 1.0 as scale reference
        grad[0] = 0.0
        for j in range(1, dim):
            m[j] = beta1 * m[j] + (1.0 - beta1) * grad[j]
            v[j] = beta2 * v[j] + (1.0 - beta2) * (grad[j] * grad[j])
            m_hat = m[j] / (1.0 - beta1**t)
            v_hat = v[j] / (1.0 - beta2**t)
            w[j] -= lr * m_hat / (math.sqrt(v_hat) + eps)

        # Preserve domain sign invariants so sparse features (app_prior, workspace_tier2) never flip sign
        w[0] = 1.0
        w[3] = min(w[3], -1.0)  # short EN base penalty always negative
        w[6] = min(w[6], -0.5)  # sentence prose always suppresses short EN
        w[7] = min(w[7], -0.5)  # preceding prose always suppresses short EN
        w[9] = max(w[9], 0.8)   # workspace Tier-2 always positive
        w[10] = max(w[10], 0.4) # englishHeavy app prior always positive
        w[11] = min(w[11], -0.4) # chineseHeavy app prior always negative

    return [round(x, 4) for x in w]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PostLatticeDisambiguator pairwise weights.")
    parser.add_argument("--features", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--l2", type=float, default=0.05)
    parser.add_argument("--fp-weight", type=float, default=4.0)
    parser.add_argument("--epochs", type=int, default=250)
    args = parser.parse_args()

    pairs, used_rows = load_pairs(args.features, fp_weight=args.fp_weight)
    weights = train_pairwise_ranker(pairs, DEFAULT_WEIGHTS, l2_prior=args.l2, epochs=args.epochs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "weights": weights}
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Trained on {used_rows} queries ({len(pairs)} pairs) -> {args.output}")
    for name, before, after in zip(FEATURE_NAMES, DEFAULT_WEIGHTS, weights):
        print(f"  {name:28s}: {before:+7.3f} -> {after:+7.3f}")


if __name__ == "__main__":
    main()
