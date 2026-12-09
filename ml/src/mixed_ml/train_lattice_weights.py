"""Offline Structured Perceptron & Pairwise Margin trainer for LogLinearLatticeWeights.

Zero external ML dependencies (pure Python stdlib). Reads exported lattice feature
JSONL (`id`, `candidates` with `features`, `is_gold`, `is_cn_hijack`), optimizes
weights with L2 regularization toward prior + asymmetric CN-hijack penalty, and
writes updated `config/lattice_weights.json`.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union


# Ordered 1-to-1 with `LatticeFeatureVector.featureNames` and `LogLinearLatticeWeights.CodingKeys`.
FEATURE_SPEC: List[Tuple[str, str, float]] = [
    ("lexicon_log_prob", "lexicon_log_prob", 1.00),
    ("segment_penalty", "segment_penalty", -2.20),
    ("multi_char_length_bonus", "multi_char_length_bonus", 1.40),
    ("single_char_cn_penalty", "single_char_cn_penalty", -3.00),
    ("incomplete_initial_penalty", "incomplete_initial_penalty", -8.50),
    ("incomplete_phrase_penalty", "incomplete_phrase_penalty", -10.50),
    ("incomplete_prefix_freq_curve", "incomplete_prefix_freq_curve", 1.20),
    ("mixed_cn_en_bonus", "mixed_cn_en_bonus", 2.50),
    ("fuzzy_spatial_penalty", "fuzzy_spatial_penalty", 1.00),
    ("fuzzy_chinese_sub_bias", "fuzzy_chinese_sub_bias", -1.20),
    ("fuzzy_chinese_transpose_bias", "fuzzy_chinese_transpose_bias", -4.80),
    ("fuzzy_english_bias", "fuzzy_english_bias", -1.00),
    ("english_uppercase_bonus", "english_uppercase_bonus", 4.00),
    ("english_tech_char_bonus", "english_tech_char_bonus", 3.50),
    ("english_proper_noun_bonus", "english_proper_noun_bonus", 1.20),
    ("short_en_context_delta", "short_en_context_delta", 1.00),
    ("cross_lang_switch_penalty", "cross_lang_switch_penalty", -0.80),
    ("cross_lang_switch_en_heavy_penalty", "cross_lang_switch_en_heavy_penalty", -0.30),
    ("english_continuity_bonus", "english_continuity_bonus", 1.60),
    ("short_en_in_long_en_path_bonus", "short_en_in_long_en_path_bonus", 3.00),
    ("particle_after_english_relief", "particle_after_english_relief", 4.50),
    ("rime_gram_delta", "rime_gram_weight", 0.80),
    ("class_lm_delta", "class_lm_weight", 1.00),
    ("cache_lm_delta", "cache_lm_weight", 1.00),
    ("user_margin_delta", "user_margin_weight", 1.00),
    ("oov_en_segment_bias", "oov_en_segment_bias", -11.50),
    ("oov_en_char_logp", "oov_en_char_logp", 1.00),
    ("oov_en_sp_llr", "oov_en_sp_llr", 1.50),
    ("en_word_bigram_delta", "en_word_bigram_delta", 0.65),
]

FEATURE_NAMES: List[str] = [spec[0] for spec in FEATURE_SPEC]
WEIGHT_JSON_KEYS: List[str] = [spec[1] for spec in FEATURE_SPEC]
DEFAULT_WEIGHTS: List[float] = [spec[2] for spec in FEATURE_SPEC]


@dataclass
class LatticeCandidate:
    features: List[float]
    is_gold: bool
    is_cn_hijack: bool
    fixed_offset: float = 0.0


@dataclass
class LatticeQuery:
    query_id: str
    candidates: List[LatticeCandidate]


def _extract_feature_vector(raw_features: Union[List[float], Dict[str, float]]) -> List[float]:
    if isinstance(raw_features, dict):
        return [float(raw_features.get(name, 0.0)) for name in FEATURE_NAMES]
    if isinstance(raw_features, list):
        if len(raw_features) != len(FEATURE_NAMES):
            raise ValueError(
                f"Expected {len(FEATURE_NAMES)} features, got {len(raw_features)}"
            )
        return [float(v) for v in raw_features]
    raise TypeError(f"Unsupported features payload: {type(raw_features).__name__}")


def load_lattice_queries(paths: Sequence[Path]) -> List[LatticeQuery]:
    """Load dumped lattice queries containing >= 1 gold candidate and >= 1 negative candidate."""
    queries: List[LatticeQuery] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line_num, raw_line in enumerate(fh, start=1):
                s = raw_line.strip()
                if not s:
                    continue
                row = json.loads(s)
                qid = str(row.get("id", f"{path.name}:{line_num}"))
                raw_cands = row.get("candidates", [])
                cands: List[LatticeCandidate] = []
                for c in raw_cands:
                    vec = _extract_feature_vector(c["features"])
                    cands.append(
                        LatticeCandidate(
                            features=vec,
                            is_gold=bool(c.get("is_gold", False)),
                            is_cn_hijack=bool(c.get("is_cn_hijack", False)),
                            fixed_offset=float(c.get("fixed_offset", 0.0)),
                        )
                    )
                if any(c.is_gold for c in cands) and any(not c.is_gold for c in cands):
                    queries.append(LatticeQuery(query_id=qid, candidates=cands))
    return queries


def load_prior_weights(path: Optional[Path]) -> List[float]:
    if path is None or not path.exists():
        return list(DEFAULT_WEIGHTS)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [float(payload.get(k, default)) for k, default in zip(WEIGHT_JSON_KEYS, DEFAULT_WEIGHTS)]


def dot(w: Sequence[float], x: Sequence[float]) -> float:
    return sum(wi * xi for wi, xi in zip(w, x))


def clamp_invariants(w: List[float]) -> None:
    """Keep scale anchor and domain sign constraints intact."""
    idx = {key: i for i, key in enumerate(WEIGHT_JSON_KEYS)}
    w[idx["lexicon_log_prob"]] = 1.0
    w[idx["segment_penalty"]] = min(w[idx["segment_penalty"]], -0.5)
    w[idx["multi_char_length_bonus"]] = max(w[idx["multi_char_length_bonus"]], 0.2)
    w[idx["single_char_cn_penalty"]] = min(w[idx["single_char_cn_penalty"]], -1.0)
    w[idx["incomplete_initial_penalty"]] = min(w[idx["incomplete_initial_penalty"]], -3.0)
    w[idx["incomplete_phrase_penalty"]] = min(w[idx["incomplete_phrase_penalty"]], -4.0)
    w[idx["incomplete_prefix_freq_curve"]] = max(w[idx["incomplete_prefix_freq_curve"]], 0.0)
    w[idx["fuzzy_spatial_penalty"]] = max(w[idx["fuzzy_spatial_penalty"]], 0.3)
    w[idx["fuzzy_chinese_sub_bias"]] = min(w[idx["fuzzy_chinese_sub_bias"]], -0.3)
    w[idx["fuzzy_chinese_transpose_bias"]] = min(w[idx["fuzzy_chinese_transpose_bias"]], -1.5)
    w[idx["fuzzy_english_bias"]] = min(w[idx["fuzzy_english_bias"]], -0.3)
    w[idx["cross_lang_switch_penalty"]] = min(w[idx["cross_lang_switch_penalty"]], -0.1)
    w[idx["cross_lang_switch_en_heavy_penalty"]] = min(w[idx["cross_lang_switch_en_heavy_penalty"]], 0.0)
    w[idx["rime_gram_weight"]] = max(w[idx["rime_gram_weight"]], 0.1)
    w[idx["class_lm_weight"]] = max(w[idx["class_lm_weight"]], 0.0)
    w[idx["cache_lm_weight"]] = max(w[idx["cache_lm_weight"]], 0.0)
    w[idx["user_margin_weight"]] = max(w[idx["user_margin_weight"]], 0.1)
    w[idx["oov_en_segment_bias"]] = min(w[idx["oov_en_segment_bias"]], -4.0)
    w[idx["oov_en_char_logp"]] = max(w[idx["oov_en_char_logp"]], 0.0)
    w[idx["oov_en_sp_llr"]] = max(w[idx["oov_en_sp_llr"]], 0.0)
    w[idx["en_word_bigram_delta"]] = max(w[idx["en_word_bigram_delta"]], 0.0)


def candidate_score(w: Sequence[float], cand: LatticeCandidate) -> float:
    return dot(w, cand.features) + cand.fixed_offset


def evaluate(queries: Sequence[LatticeQuery], w: Sequence[float]) -> Tuple[float, int]:
    """Return (top1_accuracy, cn_hijack_count)."""
    if not queries:
        return 0.0, 0
    correct = 0
    cn_hijacks = 0
    for q in queries:
        best_cand = max(q.candidates, key=lambda c: candidate_score(w, c))
        if best_cand.is_gold:
            correct += 1
        elif best_cand.is_cn_hijack:
            cn_hijacks += 1
    return correct / len(queries), cn_hijacks


def train_structured_perceptron(
    queries: Sequence[LatticeQuery],
    prior: Sequence[float],
    epochs: int = 30,
    lr: float = 0.05,
    margin: float = 1.0,
    l2_prior: float = 0.02,
    cn_hijack_penalty: float = 3.5,
    val_queries: Optional[Sequence[LatticeQuery]] = None,
    trainable_indices: Optional[Sequence[int]] = None,
) -> List[float]:
    """Averaged margin-infused Structured Perceptron with L2 shrinkage, fixed_offset & CN-hijack cost."""
    dim = len(prior)
    active = list(trainable_indices) if trainable_indices is not None else list(range(1, dim))
    w = list(prior)
    w_sum = [0.0] * dim
    steps = 0
    best_val_key: Tuple[float, int] = (-1.0, -10**9)
    best_w: Optional[List[float]] = None

    for epoch in range(epochs):
        step_lr = lr / (1.0 + 0.05 * epoch)
        for q in queries:
            gold = max((c for c in q.candidates if c.is_gold), key=lambda c: candidate_score(w, c))
            gold_score = candidate_score(w, gold)

            # Cost-augmented most-violating negative candidate
            worst_neg = None
            worst_aug_score = -math.inf
            worst_cost = 1.0
            for neg in q.candidates:
                if neg.is_gold:
                    continue
                cost = cn_hijack_penalty if neg.is_cn_hijack else 1.0
                aug = candidate_score(w, neg) + margin * cost - gold_score
                if aug > worst_aug_score:
                    worst_aug_score = aug
                    worst_neg = neg
                    worst_cost = cost

            if worst_neg is not None and worst_aug_score > 0.0:
                for j in active:
                    diff = gold.features[j] - worst_neg.features[j]
                    reg = l2_prior * (w[j] - prior[j])
                    w[j] += step_lr * (worst_cost * diff - reg)
            else:
                for j in active:
                    w[j] -= step_lr * l2_prior * (w[j] - prior[j])

            clamp_invariants(w)
            steps += 1
            for j in range(dim):
                w_sum[j] += w[j]

        if val_queries and steps > 0:
            avg_now = [s / steps for s in w_sum]
            clamp_invariants(avg_now)
            val_acc, val_fp = evaluate(val_queries, avg_now)
            key = (val_acc, -val_fp)
            if key > best_val_key:
                best_val_key = key
                best_w = list(avg_now)

    if steps == 0:
        return [round(x, 4) for x in prior]
    final_w = best_w if best_w is not None else [s / steps for s in w_sum]
    clamp_invariants(final_w)
    return [round(x, 4) for x in final_w]


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def train_pairwise_margin(
    queries: Sequence[LatticeQuery],
    prior: Sequence[float],
    epochs: int = 200,
    lr: float = 0.03,
    l2_prior: float = 0.08,
    cn_hijack_penalty: float = 4.0,
    val_queries: Optional[Sequence[LatticeQuery]] = None,
    trainable_indices: Optional[Sequence[int]] = None,
) -> List[float]:
    """L2-regularized pairwise logistic margin trainer with Adam (respecting fixed_offset)."""
    pairs: List[Tuple[List[float], float, float]] = []
    for q in queries:
        gold = max((c for c in q.candidates if c.is_gold), key=lambda c: candidate_score(prior, c))
        for neg in q.candidates:
            if neg.is_gold:
                continue
            diff = [g - n for g, n in zip(gold.features, neg.features)]
            offset_diff = gold.fixed_offset - neg.fixed_offset
            pw = cn_hijack_penalty if neg.is_cn_hijack else 1.0
            pairs.append((diff, offset_diff, pw))

    if not pairs:
        return [round(x, 4) for x in prior]

    dim = len(prior)
    active = list(trainable_indices) if trainable_indices is not None else list(range(1, dim))
    w = list(prior)
    m = [0.0] * dim
    v = [0.0] * dim
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n_pairs = len(pairs)
    best_val_key: Tuple[float, int] = (-1.0, -10**9)
    best_w: Optional[List[float]] = None

    for t in range(1, epochs + 1):
        grad = [0.0] * dim
        for j in active:
            grad[j] = l2_prior * (w[j] - prior[j])
        for diff, offset_diff, pw in pairs:
            margin_val = dot(w, diff) + offset_diff
            coeff = -pw * (1.0 - sigmoid(margin_val)) / n_pairs
            for j in active:
                grad[j] += coeff * diff[j]

        for j in active:
            m[j] = beta1 * m[j] + (1.0 - beta1) * grad[j]
            v[j] = beta2 * v[j] + (1.0 - beta2) * (grad[j] * grad[j])
            m_hat = m[j] / (1.0 - beta1**t)
            v_hat = v[j] / (1.0 - beta2**t)
            w[j] -= lr * m_hat / (math.sqrt(v_hat) + eps)

        clamp_invariants(w)
        if val_queries and (t % 5 == 0 or t == epochs):
            val_acc, val_fp = evaluate(val_queries, w)
            key = (val_acc, -val_fp)
            if key > best_val_key:
                best_val_key = key
                best_w = list(w)

    final_w = best_w if best_w is not None else w
    return [round(x, 4) for x in final_w]


def build_json_payload(weights: Sequence[float], version: int = 1) -> Dict[str, Union[int, float]]:
    payload: Dict[str, Union[int, float]] = {"version": version}
    for key, val in zip(WEIGHT_JSON_KEYS, weights):
        payload[key] = round(float(val), 4)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LogLinearLatticeWeights offline.")
    parser.add_argument("--features", type=Path, action="append", required=True, help="Exported lattice feature JSONL.")
    parser.add_argument("--val-features", type=Path, action="append", default=None, help="Optional validation lattice feature JSONL for early stopping.")
    parser.add_argument("--output", type=Path, required=True, help="Output config/lattice_weights.json path.")
    parser.add_argument("--init-weights", type=Path, default=None, help="Optional initial weights JSON.")
    parser.add_argument("--mode", choices=["perceptron", "pairwise"], default="perceptron")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--l2", type=float, default=0.02)
    parser.add_argument("--cn-hijack-penalty", type=float, default=3.5)
    parser.add_argument(
        "--trainable-keys",
        type=str,
        default=None,
        help="Optional comma-separated subset of WEIGHT_JSON_KEYS to update (others frozen at prior).",
    )
    args = parser.parse_args()

    queries = load_lattice_queries(args.features)
    val_queries = load_lattice_queries(args.val_features) if args.val_features else None
    prior = load_prior_weights(args.init_weights)
    trainable_indices: Optional[List[int]] = None
    if args.trainable_keys:
        key_to_idx = {k: i for i, k in enumerate(WEIGHT_JSON_KEYS)}
        trainable_indices = []
        for raw_k in args.trainable_keys.split(","):
            k = raw_k.strip()
            if not k:
                continue
            if k not in key_to_idx:
                raise SystemExit(f"Unknown trainable key: {k!r}")
            trainable_indices.append(key_to_idx[k])

    acc_before, hijacks_before = evaluate(queries, prior)
    if args.mode == "perceptron":
        trained = train_structured_perceptron(
            queries=queries,
            prior=prior,
            epochs=args.epochs,
            lr=args.lr,
            margin=args.margin,
            l2_prior=args.l2,
            cn_hijack_penalty=args.cn_hijack_penalty,
            val_queries=val_queries,
            trainable_indices=trainable_indices,
        )
    else:
        trained = train_pairwise_margin(
            queries=queries,
            prior=prior,
            epochs=args.epochs,
            lr=args.lr,
            l2_prior=args.l2,
            cn_hijack_penalty=args.cn_hijack_penalty,
            val_queries=val_queries,
            trainable_indices=trainable_indices,
        )
    acc_after, hijacks_after = evaluate(queries, trained)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = build_json_payload(trained, version=1)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"Queries={len(queries)} mode={args.mode} | "
        f"Top1: {acc_before:.3%} -> {acc_after:.3%} | "
        f"CN-Hijacks: {hijacks_before} -> {hijacks_after} | -> {args.output}"
    )
    if val_queries:
        val_before, val_fp_before = evaluate(val_queries, prior)
        val_after, val_fp_after = evaluate(val_queries, trained)
        print(
            f"  Val({len(val_queries)}): Top1 {val_before:.3%} -> {val_after:.3%} | "
            f"CN-Hijacks: {val_fp_before} -> {val_fp_after}"
        )
    for key, before, after in zip(WEIGHT_JSON_KEYS, prior, trained):
        print(f"  {key:36s}: {before:+8.4f} -> {after:+8.4f}")


if __name__ == "__main__":
    main()
