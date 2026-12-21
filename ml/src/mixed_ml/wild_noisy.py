#!/usr/bin/env python3
"""Dynamic Seeded Wild-Noisy Perturbation Engine for Mixed-Input IME evaluation.

Pure-Python stdlib module implementing reproducible, seed-controlled physical
QWERTY keyboard noise injection (adjacent-key substitution, adjacent-character
transposition, and key omission/drop) over Xiaohe Shuangpin + mixed English
`raw_code` streams.

Usage:
  PYTHONPATH=ml/src python3 -m mixed_ml.wild_noisy \
    --input ml/data/benchmark_wild_blind.jsonl \
    --output /tmp/wild_noisy_seed42.jsonl \
    --seed 42 --limit 500
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path
from collections.abc import Sequence
from typing import Any

# Physical QWERTY rows (lowercase a-z)
QWERTY_ROWS: tuple[str, str, str] = (
    "qwertyuiop",
    "asdfghjkl",
    "zxcvbnm",
)


def _build_qwerty_adjacent() -> dict[str, tuple[str, ...]]:
    """Build exact, symmetric physical QWERTY adjacency map (same-row + diagonal)."""
    adj: dict[str, set[str]] = {ch: set() for row in QWERTY_ROWS for ch in row}

    # Same-row horizontal neighbors
    for row in QWERTY_ROWS:
        for i in range(len(row) - 1):
            a, b = row[i], row[i + 1]
            adj[a].add(b)
            adj[b].add(a)

    # Row 0 <-> Row 1 staggered physical neighbors:
    # row1[i] sits directly below the gap between row0[i] and row0[i+1]
    row0, row1, row2 = QWERTY_ROWS
    for i, ch1 in enumerate(row1):
        for ch0 in (row0[i], row0[i + 1]):
            adj[ch1].add(ch0)
            adj[ch0].add(ch1)

    # Row 1 <-> Row 2 staggered physical neighbors:
    # row2[i] sits directly below the gap between row1[i] and row1[i+1]
    for i, ch2 in enumerate(row2):
        for ch1 in (row1[i], row1[i + 1]):
            adj[ch2].add(ch1)
            adj[ch1].add(ch2)

    return {k: tuple(sorted(v)) for k, v in sorted(adj.items())}


QWERTY_ADJACENT: dict[str, tuple[str, ...]] = _build_qwerty_adjacent()

# Realistic typing error mix weights
OP_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("sub", 0.55),
    ("transpose", 0.35),
    ("drop", 0.10),
)


def _choose_num_edits(length: int, rate: float, max_edits: int, rng: random.Random) -> int:
    """Choose number of realistic edits proportional to raw_code length.

    For default rate=0.06 and max_edits=2:
      - len 4..18: typically 1 edit
      - len >= 19: smoothly scales between 1 and 2 edits
    """
    expected = length * rate
    if length <= 18 and expected <= 1.2:
        return min(max_edits, 1)
    base = int(expected)
    rem = expected - base
    k = base + (1 if rng.random() < rem else 0)
    return max(1, min(max_edits, k))


def _weighted_op_order(rng: random.Random, allow_drop: bool) -> list[str]:
    """Return operation types ordered by weighted random draw (with fallbacks)."""
    pool = [(op, w) for op, w in OP_WEIGHTS if allow_drop or op != "drop"]
    ordered: list[str] = []
    remaining = list(pool)
    while remaining:
        total = sum(w for _, w in remaining)
        pick = rng.random() * total
        acc = 0.0
        chosen_idx = len(remaining) - 1
        for idx, (_, w) in enumerate(remaining):
            acc += w
            if pick <= acc:
                chosen_idx = idx
                break
        ordered.append(remaining.pop(chosen_idx)[0])
    return ordered


def _prefer_spaced(candidates: Sequence[int], touched: set[int]) -> list[int]:
    """Prefer candidate positions spaced at least 2 away from already-edited positions."""
    if not touched:
        return list(candidates)
    spaced = [p for p in candidates if all(abs(p - t) >= 2 for t in touched)]
    return spaced if spaced else list(candidates)


def perturb_raw_code(
    raw_code: str,
    rng: random.Random,
    rate: float = 0.06,
    max_edits: int = 2,
) -> tuple[str, list[dict[str, Any]]]:
    """Inject realistic QWERTY keyboard noise into a Xiaohe Shuangpin + English raw_code.

    Args:
        raw_code: Clean lowercase typing key sequence.
        rng: Caller-supplied random.Random instance for exact reproducibility.
        rate: Approximate per-character perturbation rate (default 0.06).
        max_edits: Maximum edit operations per sequence (default 2).

    Returns:
        (noisy_code, edit_ops) where each edit_op is a dict with keys
        `op` ("sub" | "transpose" | "drop"), `pos`, `from`, and (for sub/transpose) `to`.
    """
    code = raw_code.lower()
    if rate <= 0.0 or max_edits <= 0 or len(code) < 4:
        return code, []

    chars = list(code)
    target_edits = _choose_num_edits(len(chars), rate, max_edits, rng)
    ops: list[dict[str, Any]] = []
    touched: set[int] = set()

    for _ in range(target_edits):
        allow_drop = len(chars) >= 5
        applied = False

        for op in _weighted_op_order(rng, allow_drop=allow_drop):
            if op == "sub":
                cands = [
                    i
                    for i, ch in enumerate(chars)
                    if i not in touched and ch in QWERTY_ADJACENT
                ]
                if not cands:
                    continue
                pos = rng.choice(_prefer_spaced(cands, touched))
                old_ch = chars[pos]
                new_ch = rng.choice(QWERTY_ADJACENT[old_ch])
                chars[pos] = new_ch
                touched.add(pos)
                ops.append({"op": "sub", "pos": pos, "from": old_ch, "to": new_ch})
                applied = True
                break

            if op == "transpose":
                cands = [
                    i
                    for i in range(len(chars) - 1)
                    if i not in touched
                    and (i + 1) not in touched
                    and chars[i] != chars[i + 1]
                ]
                if not cands:
                    continue
                pos = rng.choice(_prefer_spaced(cands, touched))
                a, b = chars[pos], chars[pos + 1]
                chars[pos], chars[pos + 1] = b, a
                touched.add(pos)
                touched.add(pos + 1)
                ops.append({"op": "transpose", "pos": pos, "from": a + b, "to": b + a})
                applied = True
                break

            if op == "drop" and len(chars) >= 5:
                cands = [i for i in range(len(chars)) if i not in touched]
                if not cands:
                    continue
                pos = rng.choice(_prefer_spaced(cands, touched))
                dropped = chars.pop(pos)
                # Shift recorded touched indices after deletion
                touched = {t if t < pos else t - 1 for t in touched}
                touched.add(min(pos, len(chars) - 1))
                ops.append({"op": "drop", "pos": pos, "from": dropped})
                applied = True
                break

        if not applied:
            break

    noisy = "".join(chars)

    # Guarantee non-identical output whenever rate > 0 and len >= 4
    if noisy == code:
        alpha_positions = [i for i, ch in enumerate(chars) if ch in QWERTY_ADJACENT]
        if alpha_positions:
            pos = rng.choice(alpha_positions)
            old_ch = chars[pos]
            new_ch = rng.choice(QWERTY_ADJACENT[old_ch])
            chars[pos] = new_ch
            noisy = "".join(chars)
            ops = [{"op": "sub", "pos": pos, "from": old_ch, "to": new_ch}]

    return noisy, ops


def _stratified_sample(
    rows: Sequence[dict[str, Any]],
    limit: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Deterministically sample up to `limit` rows stratified by category/domain."""
    if limit <= 0 or len(rows) <= limit:
        sampled = [dict(r) for r in rows]
        rng.shuffle(sampled)
        return sampled

    buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        key = str(row.get("category") or row.get("domain") or "default")
        buckets[key].append(dict(row))

    sorted_keys = sorted(buckets.keys())
    for key in sorted_keys:
        rng.shuffle(buckets[key])

    total_rows = len(rows)
    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []

    # Proportional allocation with remainder tracking
    raw_quotas: list[tuple[str, int, float]] = []
    assigned = 0
    for key in sorted_keys:
        exact = (len(buckets[key]) / total_rows) * limit
        floor_q = min(len(buckets[key]), int(exact))
        raw_quotas.append((key, floor_q, exact - floor_q))
        assigned += floor_q

    # Distribute remaining slots to categories with largest fractional remainders
    rem_slots = limit - assigned
    quotas = {key: q for key, q, _ in raw_quotas}
    for key, _, _ in sorted(raw_quotas, key=lambda x: (-x[2], x[0])):
        if rem_slots <= 0:
            break
        if quotas[key] < len(buckets[key]):
            quotas[key] += 1
            rem_slots -= 1

    for key in sorted_keys:
        q = quotas[key]
        selected.extend(buckets[key][:q])
        leftovers.extend(buckets[key][q:])

    if len(selected) < limit and leftovers:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: limit - len(selected)])

    rng.shuffle(selected)
    return selected


def generate_wild_noisy_dataset(
    source_jsonl: Path,
    out_jsonl: Path,
    seed: int,
    limit: int = 500,
    rate: float = 0.06,
    clean_ratio: float = 0.25,
    max_edits: int = 2,
) -> dict[str, Any]:
    """Generate a deterministic, seed-controlled Wild-Noisy benchmark from a clean JSONL source.

    Keeps `clean_ratio` (default 25%) unmodified (`is_noisy: False`) as a built-in
    False-Correction Guard, and perturbs the remaining items (`is_noisy: True`).
    Same `seed` always produces byte-identical JSONL output.
    """
    source_jsonl = Path(source_jsonl)
    out_jsonl = Path(out_jsonl)

    rows: list[dict[str, Any]] = []
    with source_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            raw_code = str(obj.get("raw_code", "")).strip()
            expected = str(obj.get("expected", "")).strip()
            if raw_code and expected:
                rows.append(obj)

    rng = random.Random(seed)
    sampled = _stratified_sample(rows, limit=limit, rng=rng)

    clamped_clean_ratio = max(0.0, min(1.0, float(clean_ratio)))
    target_clean = int(round(len(sampled) * clamped_clean_ratio))

    # Choose which sampled indices remain clean vs noisy; ensure short (<4) rows stay clean
    short_indices = {i for i, r in enumerate(sampled) if len(str(r["raw_code"])) < 4}
    eligible_for_noise = [i for i in range(len(sampled)) if i not in short_indices]
    rng.shuffle(eligible_for_noise)

    remaining_clean_needed = max(0, target_clean - len(short_indices))
    clean_indices = set(short_indices) | set(eligible_for_noise[:remaining_clean_needed])

    op_counts: dict[str, int] = collections.Counter()
    cat_counts: dict[str, int] = collections.Counter()
    clean_count = 0
    noisy_count = 0
    total_edits = 0

    output_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(sampled):
        clean_code = str(row["raw_code"]).lower()
        out_row = dict(row)
        cat = str(row.get("category") or row.get("domain") or "default")
        cat_counts[cat] += 1

        if idx in clean_indices or rate <= 0.0:
            out_row["raw_code"] = clean_code
            out_row["clean_raw_code"] = clean_code
            out_row["is_noisy"] = False
            out_row["noise_ops"] = []
            out_row["noise_seed"] = seed
            clean_count += 1
        else:
            noisy_code, ops = perturb_raw_code(
                clean_code,
                rng=rng,
                rate=rate,
                max_edits=max_edits,
            )
            out_row["raw_code"] = noisy_code
            out_row["clean_raw_code"] = clean_code
            out_row["is_noisy"] = bool(ops and noisy_code != clean_code)
            out_row["noise_ops"] = ops
            out_row["noise_seed"] = seed
            if out_row["is_noisy"]:
                noisy_count += 1
                total_edits += len(ops)
                for op in ops:
                    op_counts[str(op["op"])] += 1
            else:
                clean_count += 1

        output_rows.append(out_row)

    # Interleave clean and noisy rows deterministically
    rng.shuffle(output_rows)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for obj in output_rows:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    total = len(output_rows)
    return {
        "source": str(source_jsonl),
        "output": str(out_jsonl),
        "seed": seed,
        "rate": rate,
        "max_edits": max_edits,
        "total": total,
        "clean_count": clean_count,
        "noisy_count": noisy_count,
        "clean_ratio_actual": round(clean_count / total, 4) if total else 0.0,
        "avg_edits_per_noisy": round(total_edits / noisy_count, 3) if noisy_count else 0.0,
        "op_counts": dict(sorted(op_counts.items())),
        "category_counts": dict(sorted(cat_counts.items())),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a deterministic seeded Wild-Noisy benchmark dataset from clean JSONL."
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Source clean JSONL path")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output noisy JSONL path")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--limit", type=int, default=500, help="Maximum number of sampled cases")
    parser.add_argument("--rate", type=float, default=0.06, help="Perturbation rate (default: 0.06)")
    parser.add_argument(
        "--clean-ratio",
        type=float,
        default=0.25,
        help="Fraction kept clean as False-Correction Guard (default: 0.25)",
    )
    parser.add_argument("--max-edits", type=int, default=2, help="Max edits per noisy case (default: 2)")
    args = parser.parse_args(argv)

    if not args.input.exists():
        print(f"Error: input dataset not found: {args.input}", file=sys.stderr)
        return 2

    stats = generate_wild_noisy_dataset(
        source_jsonl=args.input,
        out_jsonl=args.output,
        seed=args.seed,
        limit=args.limit,
        rate=args.rate,
        clean_ratio=args.clean_ratio,
        max_edits=args.max_edits,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
