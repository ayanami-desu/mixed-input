"""5-gram character Modified Kneser-Ney language model trainer (English & Shuangpin)."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple, Union

from mixed_ml.en_lm.binary import (
    ALL_CHAR_SYMS,
    PREDICTABLE_CHAR_SYMS,
    SYM_BOS,
    SYM_EOS,
    _char_key_first,
    _char_key_last,
    _char_key_prefix,
    _char_key_suffix,
    pack_char_ngram_key,
)
from mixed_ml.lexicon_binary import LexiconBinaryReader, score_q_to_weight

# ---------------------------------------------------------------------------
# 2. 5-gram character Modified Kneser-Ney LM trainer (`train_char_ngram_lm`)
# ---------------------------------------------------------------------------


def extract_shuangpin_weights_from_lexicon(lexicon_bin_path: Path) -> List[Tuple[str, int]]:
    """Extract all Chinese Shuangpin codes and log-weighted frequencies from `lexicon.bin`."""
    reader = LexiconBinaryReader(lexicon_bin_path)
    raw_totals: Dict[str, float] = defaultdict(float)
    for sp_code, rec in reader.iter_cn_entries():
        if not sp_code or len(sp_code) < 2 or not (sp_code.isascii() and sp_code.isalpha()):
            continue
        raw_totals[sp_code] += score_q_to_weight(rec.score_q)

    weighted: List[Tuple[str, int]] = []
    for sp_code, total_w in raw_totals.items():
        log_count = max(1, int(round(math.log1p(max(total_w, 1.0)))))
        weighted.append((sp_code, log_count))
    return weighted


def _estimate_mkn_discounts(counts: Mapping[int, int]) -> Tuple[float, float, float]:
    """Estimate Modified Kneser-Ney discounts `(D1, D2, D3+)` with safe clamping."""
    n1 = n2 = n3 = n4 = 0
    for c in counts.values():
        if c == 1:
            n1 += 1
        elif c == 2:
            n2 += 1
        elif c == 3:
            n3 += 1
        elif c == 4:
            n4 += 1

    if n1 == 0 or n2 == 0:
        return (0.50, 0.75, 0.90)

    y = n1 / float(n1 + 2 * n2)
    d1 = 1.0 - 2.0 * y * (n2 / float(n1))
    d2 = (2.0 - 3.0 * y * (n3 / float(n2))) if n3 > 0 else 0.75
    d3 = (3.0 - 4.0 * y * (n4 / float(n3))) if (n3 > 0 and n4 > 0) else 0.90

    d1 = max(0.10, min(0.95, d1))
    d2 = max(0.20, min(1.85, d2))
    d3 = max(0.30, min(2.75, d3))
    return (d1, d2, d3)


def train_char_ngram_lm(
    weighted_words: Iterable[Tuple[str, Union[int, float]]],
    *,
    max_order: int = 5,
    max_entries: int = 400_000,
) -> Dict[int, Tuple[float, float]]:
    """Train a 1..5-gram character Modified Kneser-Ney LM with prefix-closed pruning.

    Returns `{packed_char_ngram_key: (logP, backoff)}` ready for `write_en_lm_bin`.
    Guarantees:
      - All 28 1-gram keys (`1..26`='a'..'z', `27`=BOS, `28`=EOS) are present.
      - All 1..5-order keys are non-zero.
      - All log-probabilities and backoff weights are finite (no NaN/Inf).
      - Pruned backoff weights are recomputed bottom-up for proper normalization.
    """
    if not (1 <= max_order <= 5):
        raise ValueError(f"max_order must be in 1..5, got {max_order}")
    if max_entries < len(ALL_CHAR_SYMS):
        raise ValueError(f"max_entries must be >= {len(ALL_CHAR_SYMS)}, got {max_entries}")

    raw_counts: List[Dict[int, int]] = [{} for _ in range(max_order + 1)]

    # 1. Accumulate integer n-gram counts for orders 1..max_order
    for word, raw_w in weighted_words:
        lower = word.strip().lower()
        if not lower or not (lower.isascii() and lower.isalpha()):
            continue
        w_int = max(1, int(round(float(raw_w))))
        seq = [SYM_BOS] + [ord(ch) - 96 for ch in lower] + [SYM_EOS]
        seq_len = len(seq)

        for i in range(1, seq_len):
            limit_n = min(max_order, i + 1)
            # Incrementally pack keys of order 1..limit_n ending at seq[i]
            for n in range(1, limit_n + 1):
                start = i - n + 1
                key = n
                shift = 4
                for j in range(start, i + 1):
                    key |= seq[j] << shift
                    shift += 5
                bucket = raw_counts[n]
                bucket[key] = bucket.get(key, 0) + w_int

    # 2. Compute Kneser-Ney effective counts:
    #    - highest order (max_order) and BOS-prefixed n-grams use true counts
    #    - lower-order non-BOS n-grams use continuation counts |{u : c_{n+1}(u, g) > 0}|
    eff_counts: List[Dict[int, int]] = [{} for _ in range(max_order + 1)]
    eff_counts[max_order] = dict(raw_counts[max_order])

    for n in range(max_order - 1, 0, -1):
        cont: Dict[int, int] = {}
        for higher_key in raw_counts[n + 1].keys():
            suf = _char_key_suffix(higher_key)
            cont[suf] = cont.get(suf, 0) + 1

        bucket: Dict[int, int] = {}
        for key, rc in raw_counts[n].items():
            if _char_key_first(key) == SYM_BOS:
                bucket[key] = rc
            else:
                bucket[key] = cont.get(key, rc)
        eff_counts[n] = bucket

    # 3. Unigram probabilities (order 1): normalized over 27 predictable symbols (a..z + EOS)
    uni_eff = eff_counts[1]
    uni_denom = sum(uni_eff.get(pack_char_ngram_key((s,)), 0) + 0.5 for s in PREDICTABLE_CHAR_SYMS)
    probs: List[Dict[int, float]] = [{} for _ in range(max_order + 1)]
    for s in PREDICTABLE_CHAR_SYMS:
        k1 = pack_char_ngram_key((s,))
        probs[1][k1] = (uni_eff.get(k1, 0) + 0.5) / uni_denom

    # 4. Higher-order interpolated Modified Kneser-Ney probabilities (orders 2..max_order)
    for n in range(2, max_order + 1):
        ec = eff_counts[n]
        if not ec:
            continue
        d1, d2, d3 = _estimate_mkn_discounts(ec)

        by_ctx: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for key, c in ec.items():
            by_ctx[_char_key_prefix(key)].append((key, c))

        lower_probs = probs[n - 1]
        cur_probs = probs[n]

        for _, items in by_ctx.items():
            total_c = 0
            n1 = n2 = n3 = 0
            for _, c in items:
                total_c += c
                if c == 1:
                    n1 += 1
                elif c == 2:
                    n2 += 1
                else:
                    n3 += 1
            gamma = (d1 * n1 + d2 * n2 + d3 * n3) / float(total_c)
            inv_total = 1.0 / float(total_c)
            for key, c in items:
                disc = d1 if c == 1 else (d2 if c == 2 else d3)
                p_low = lower_probs.get(_char_key_suffix(key))
                if p_low is None:
                    p_low = probs[1][pack_char_ngram_key((_char_key_last(key),))]
                p = max((c - disc) * inv_total, 0.0) + gamma * p_low
                cur_probs[key] = max(min(p, 1.0 - 1e-12), 1e-12)

    # 5. Select entries up to `max_entries` with Stolcke-style KL gain & prefix closure
    kept_keys: set[int] = set()
    # Always keep all 28 1-grams (including BOS=27 and EOS=28)
    for s in ALL_CHAR_SYMS:
        kept_keys.add(pack_char_ngram_key((s,)))
    # Always keep all observed 2-grams (at most 27*27 = 729)
    if max_order >= 2 and len(kept_keys) + len(probs[2]) <= max_entries:
        kept_keys.update(probs[2].keys())
        start_prune_order = 3
    else:
        start_prune_order = 2

    total_possible = len(kept_keys) + sum(len(probs[n]) for n in range(start_prune_order, max_order + 1))
    if total_possible <= max_entries:
        for n in range(start_prune_order, max_order + 1):
            kept_keys.update(probs[n].keys())
    else:
        candidates: List[Tuple[float, int]] = []
        for n in range(start_prune_order, max_order + 1):
            rc_n = raw_counts[n]
            p_n = probs[n]
            p_prev = probs[n - 1]
            for key, p in p_n.items():
                p_low = p_prev.get(_char_key_suffix(key))
                if p_low is None:
                    p_low = probs[1][pack_char_ngram_key((_char_key_last(key),))]
                gain = rc_n.get(key, 1) * abs(math.log(p) - math.log(p_low))
                candidates.append((gain, key))

        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, key in candidates:
            if len(kept_keys) >= max_entries:
                break
            if key in kept_keys:
                continue
            # Ensure prefix closure so every kept n-gram's history context exists in table
            chain: List[int] = [key]
            cur = key
            while (cur & 0xF) > 1:
                pref = _char_key_prefix(cur)
                if pref in kept_keys:
                    break
                chain.append(pref)
                cur = pref
            if len(kept_keys) + len(chain) <= max_entries:
                kept_keys.update(chain)

    # 6. Build final table and recompute exact normalized backoff weights bottom-up
    min_uni_logp = min(math.log(p) for p in probs[1].values())
    table: Dict[int, Tuple[float, float]] = {}

    # Seed order 1
    for s in ALL_CHAR_SYMS:
        k1 = pack_char_ngram_key((s,))
        if s == SYM_BOS:
            table[k1] = (min_uni_logp, 0.0)
        else:
            table[k1] = (math.log(probs[1][k1]), 0.0)

    # Group kept n-grams by order and context
    kept_by_order: List[List[int]] = [[] for _ in range(max_order + 1)]
    for key in kept_keys:
        order = key & 0xF
        if order >= 2:
            kept_by_order[order].append(key)

    def _backoff_logp_current(key: int) -> float:
        hit = table.get(key)
        if hit is not None:
            return hit[0]
        order = key & 0xF
        if order == 1:
            return min_uni_logp
        pref = _char_key_prefix(key)
        pref_hit = table.get(pref)
        bo = pref_hit[1] if pref_hit is not None else 0.0
        return bo + _backoff_logp_current(_char_key_suffix(key))

    for n in range(2, max_order + 1):
        by_ctx_kept: Dict[int, List[int]] = defaultdict(list)
        p_n = probs[n]
        for key in kept_by_order[n]:
            table[key] = (math.log(p_n[key]), 0.0)
            by_ctx_kept[_char_key_prefix(key)].append(key)

        # Recompute backoff weight for every kept context of length n - 1
        for ctx_key, child_keys in by_ctx_kept.items():
            if ctx_key not in table:
                continue
            sum_p = 0.0
            sum_backoff_p = 0.0
            for child_key in child_keys:
                sum_p += p_n[child_key]
                sum_backoff_p += math.exp(_backoff_logp_current(_char_key_suffix(child_key)))

            if len(child_keys) >= len(PREDICTABLE_CHAR_SYMS):
                bo_log = 0.0
            else:
                rem_num = max(1.0 - sum_p, 1e-12)
                rem_den = max(1.0 - sum_backoff_p, 1e-12)
                bo_log = max(-12.0, min(2.0, math.log(rem_num / rem_den)))

            old_val, _ = table[ctx_key]
            table[ctx_key] = (old_val, bo_log)

    return table
