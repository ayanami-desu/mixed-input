#!/usr/bin/env python3
"""Sealed-safe corpus audit helper matching lockbox_corpus_audit.py metrics.

Never prints individual sentences. Computes aggregate statistics for OOV English,
ENGLISH_STOPWORDS, >3 English tokens, adjacent multi-word English, token length
extremes (1-char or >18-char), preserved non-canonical casing, and leakage checks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from mixed_ml.build_wild_blind import (
    ADJ_EN_WORDS_RE,
    ENGLISH_STOPWORDS,
    EN_WORD_RE,
    load_canonical_english_map,
    normalize_expected_for_dedup,
    normalize_raw_for_dedup,
)
from mixed_ml.corpus_fetch import load_jsonl_exclusions


def _iter_clauses(path: Path) -> Iterable[Tuple[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if "sentences" in obj and isinstance(obj["sentences"], list):
                for sent in obj["sentences"]:
                    yield str(sent.get("expected") or ""), str(sent.get("raw_code") or "")
            elif "clauses" in obj and isinstance(obj["clauses"], list):
                for cl in obj["clauses"]:
                    yield str(cl.get("expected") or ""), str(cl.get("raw_code") or "")
            else:
                yield str(obj.get("expected") or ""), str(obj.get("raw_code") or "")


def audit_dataset(
    path: Path,
    *,
    en_known: Optional[Set[str]] = None,
    en_canonical: Optional[Dict[str, str]] = None,
    reference_paths: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Audit a JSONL benchmark file and return aggregate-only metrics."""
    excl_norm_exp: Set[str] = set()
    excl_norm_raw: Set[str] = set()
    if reference_paths:
        _, excl_norm_exp, _, excl_norm_raw = load_jsonl_exclusions(
            reference_paths,
            top_text_keys=("expected", "expect_top1", "chosen", "text"),
            step_text_keys=("expected", "expect_top1", "expect_in_top5", "chosen", "text"),
            norm_text_fn=normalize_expected_for_dedup,
            norm_raw_fn=normalize_raw_for_dedup,
        )

    total = 0
    mixed = 0
    oov = 0
    stopwords = 0
    over3 = 0
    adjacent = 0
    single_char_en = 0
    long_en = 0
    noncanonical_casing = 0
    overlap_exp = 0
    overlap_raw = 0

    for expected, raw_code in _iter_clauses(path):
        total += 1
        tokens = EN_WORD_RE.findall(expected)
        low_tokens = [t.lower() for t in tokens]
        if tokens:
            mixed += 1
            if en_known is not None and any(t not in en_known for t in low_tokens):
                oov += 1
            if any(t in ENGLISH_STOPWORDS for t in low_tokens):
                stopwords += 1
            if len(tokens) > 3:
                over3 += 1
            if ADJ_EN_WORDS_RE.search(expected):
                adjacent += 1
            if any(len(t) == 1 for t in tokens):
                single_char_en += 1
            if any(len(t) > 18 for t in tokens):
                long_en += 1
            if en_canonical:
                for tok in tokens:
                    canon = en_canonical.get(tok.lower())
                    if canon and (
                        (tok.islower() and any(c.isupper() for c in canon))
                        or (tok.isupper() and len(tok) >= 4 and canon.islower())
                    ):
                        noncanonical_casing += 1
                        break

        if reference_paths:
            if normalize_expected_for_dedup(expected) in excl_norm_exp:
                overlap_exp += 1
            if normalize_raw_for_dedup(raw_code) in excl_norm_raw:
                overlap_raw += 1

    def _pct(n: int) -> float:
        return round(100.0 * n / total, 2) if total else 0.0

    return {
        "path": str(path),
        "total_clauses": total,
        "mixed_clauses": mixed,
        "mixed_pct": _pct(mixed),
        "pure_cn_clauses": total - mixed,
        "oov_en_clauses": oov if en_known is not None else None,
        "oov_en_pct": _pct(oov) if en_known is not None else None,
        "stopword_en_clauses": stopwords,
        "stopword_en_pct": _pct(stopwords),
        "over3_en_clauses": over3,
        "over3_en_pct": _pct(over3),
        "adjacent_en_clauses": adjacent,
        "adjacent_en_pct": _pct(adjacent),
        "single_char_en_clauses": single_char_en,
        "long_en_token_clauses": long_en,
        "noncanonical_casing_preserved_clauses": noncanonical_casing if en_canonical is not None else None,
        "overlap_norm_expected": overlap_exp if reference_paths else None,
        "overlap_norm_raw": overlap_raw if reference_paths else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Sealed-safe audit for MixedInput evaluation corpora.")
    parser.add_argument("datasets", nargs="+", type=Path, help="JSONL benchmark files to audit")
    parser.add_argument("--lexicon-bin", type=Path, default=None, help="Optional lexicon.bin for post-hoc OOV/casing audit")
    parser.add_argument("--reference", action="append", type=Path, default=[], help="Reference JSONL(s) for zero-overlap check")
    args = parser.parse_args(argv)

    en_canonical: Optional[Dict[str, str]] = None
    en_known: Optional[Set[str]] = None
    if args.lexicon_bin is not None and args.lexicon_bin.is_file():
        en_canonical = load_canonical_english_map(args.lexicon_bin)
        en_known = set(en_canonical.keys())

    results = [
        audit_dataset(p, en_known=en_known, en_canonical=en_canonical, reference_paths=args.reference)
        for p in args.datasets
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
