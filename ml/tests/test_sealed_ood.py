"""Unit tests for the Sealed Cross-Domain & Time-Split OOD Blind Evaluation Dataset.

Verifies schema integrity, zero hotwords, strict `[a-z]+` keystream encoding,
balanced 5-domain representation, and strict ZERO overlap (normalized expected AND
normalized raw_code) against all 9 existing datasets in `ml/data/`.

SEALED DISCIPLINE: assertion messages never print individual sealed benchmark sentences.
"""

from __future__ import annotations

import collections
import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Set

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from mixed_ml.build_sealed_ood import (
    ALL_EXISTING_DATASETS,
    CN_CATEGORIES,
    DEFAULT_OUTPUT,
    DOMAIN_TARGETS,
    MIXED_CATEGORIES,
    load_all_leak_exclusions,
)
from mixed_ml.build_wild_blind import (
    STRICT_RAW_CODE_RE,
    normalize_expected_for_dedup,
    normalize_raw_for_dedup,
)

REQUIRED_NONEMPTY_STR_FIELDS = ("id", "domain", "source", "category", "raw_code", "expected")
EXPECTED_DOMAINS = set(DOMAIN_TARGETS.keys())
ID_RE = re.compile(r"^sood_\d{4,}$")


class TestSealedOODDataset(unittest.TestCase):
    rows: List[Dict[str, Any]]

    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_OUTPUT.exists():
            raise unittest.SkipTest(f"Sealed OOD dataset not yet generated: {DEFAULT_OUTPUT}")
        cls.rows = []
        with DEFAULT_OUTPUT.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    cls.rows.append(json.loads(s))

    def test_minimum_size_and_unique_ids(self) -> None:
        self.assertGreaterEqual(len(self.rows), 2800, f"Expected >= 2800 cases, got {len(self.rows)}")
        ids: Set[str] = set()
        for idx, row in enumerate(self.rows, 1):
            rid = row.get("id")
            self.assertIsInstance(rid, str, f"Row {idx} missing string id")
            self.assertRegex(rid, ID_RE, f"Row {idx} id format invalid: {rid}")
            self.assertNotIn(rid, ids, f"Duplicate id detected: {rid}")
            ids.add(rid)

    def test_schema_fields_zero_hotwords_and_raw_code_format(self) -> None:
        seen_norm_exp: Set[str] = set()
        seen_norm_raw: Set[str] = set()
        for row in self.rows:
            rid = row.get("id", "<unknown>")
            for field in REQUIRED_NONEMPTY_STR_FIELDS:
                val = row.get(field)
                self.assertIsInstance(val, str, f"{rid}: field '{field}' must be str")
                self.assertTrue(val.strip(), f"{rid}: field '{field}' must be non-empty")

            self.assertIn("context", row, f"{rid}: missing 'context' key")
            self.assertIsInstance(row["context"], str, f"{rid}: 'context' must be str")

            self.assertIn("hotwords", row, f"{rid}: missing 'hotwords' key")
            self.assertEqual(row["hotwords"], [], f"{rid}: hotwords must be strictly empty []")

            raw = row["raw_code"]
            self.assertRegex(raw, STRICT_RAW_CODE_RE, f"{rid}: raw_code must match ^[a-z]+$")
            self.assertGreaterEqual(len(raw), 6, f"{rid}: raw_code length {len(raw)} < 6")
            self.assertLessEqual(len(raw), 44, f"{rid}: raw_code length {len(raw)} > 44")

            norm_e = normalize_expected_for_dedup(row["expected"])
            norm_r = normalize_raw_for_dedup(raw)
            self.assertTrue(norm_e, f"{rid}: normalized expected must be non-empty")
            self.assertNotIn(norm_e, seen_norm_exp, f"{rid}: internal duplicate normalized expected")
            self.assertNotIn(norm_r, seen_norm_raw, f"{rid}: internal duplicate normalized raw_code")
            seen_norm_exp.add(norm_e)
            seen_norm_raw.add(norm_r)

    def test_all_five_domains_and_balanced_mix(self) -> None:
        dom_counts = collections.Counter(row["domain"] for row in self.rows)
        self.assertEqual(
            set(dom_counts.keys()),
            EXPECTED_DOMAINS,
            f"Expected exact 5 domains {sorted(EXPECTED_DOMAINS)}, got {sorted(dom_counts.keys())}",
        )
        for dom in EXPECTED_DOMAINS:
            self.assertGreaterEqual(
                dom_counts[dom],
                200,
                f"Domain '{dom}' under-represented: {dom_counts[dom]} < 200",
            )

        cat_counts = collections.Counter(row["category"] for row in self.rows)
        mixed_cnt = sum(cat_counts[c] for c in MIXED_CATEGORIES)
        cn_cnt = sum(cat_counts[c] for c in CN_CATEGORIES)
        self.assertEqual(mixed_cnt + cn_cnt, len(self.rows), "Unexpected category labels present")
        mixed_ratio = mixed_cnt / max(len(self.rows), 1)
        self.assertGreaterEqual(mixed_ratio, 0.35, f"Mixed ratio too low: {mixed_ratio:.3f}")
        self.assertLessEqual(mixed_ratio, 0.55, f"Mixed ratio too high: {mixed_ratio:.3f}")

    def test_strict_zero_overlap_against_all_nine_existing_datasets(self) -> None:
        self.assertEqual(len(ALL_EXISTING_DATASETS), 9)
        for p in ALL_EXISTING_DATASETS:
            self.assertTrue(p.exists(), f"Reference dataset missing for leak check: {p.name}")

        excl_exact_exp, excl_norm_exp, excl_exact_raw, excl_norm_raw = load_all_leak_exclusions(
            ALL_EXISTING_DATASETS
        )
        self.assertGreater(len(excl_norm_exp), 10000, "Exclusion set unexpectedly small")

        overlap_exact_exp = 0
        overlap_norm_exp = 0
        overlap_exact_raw = 0
        overlap_norm_raw = 0
        for row in self.rows:
            exp = row["expected"]
            raw = row["raw_code"]
            if exp in excl_exact_exp:
                overlap_exact_exp += 1
            if normalize_expected_for_dedup(exp) in excl_norm_exp:
                overlap_norm_exp += 1
            if raw in excl_exact_raw:
                overlap_exact_raw += 1
            if normalize_raw_for_dedup(raw) in excl_norm_raw:
                overlap_norm_raw += 1

        self.assertEqual(overlap_exact_exp, 0, f"Exact expected overlap count: {overlap_exact_exp}")
        self.assertEqual(overlap_norm_exp, 0, f"Normalized expected overlap count: {overlap_norm_exp}")
        self.assertEqual(overlap_exact_raw, 0, f"Exact raw_code overlap count: {overlap_exact_raw}")
        self.assertEqual(overlap_norm_raw, 0, f"Normalized raw_code overlap count: {overlap_norm_raw}")

        para_path = REPO_ROOT / "ml" / "data" / "benchmark_paragraphs.jsonl"
        if para_path.exists():
            para_exp: Set[str] = set()
            para_raw: Set[str] = set()
            for line in para_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                for s in json.loads(line).get("sentences", []):
                    para_exp.add(normalize_expected_for_dedup(s["expected"]))
                    para_raw.add(normalize_raw_for_dedup(s["raw_code"]))
            cross_exp = sum(1 for r in self.rows if normalize_expected_for_dedup(r["expected"]) in para_exp)
            cross_raw = sum(1 for r in self.rows if normalize_raw_for_dedup(r["raw_code"]) in para_raw)
            self.assertEqual(cross_exp, 0, f"Normalized expected overlap with paragraphs: {cross_exp}")
            self.assertEqual(cross_raw, 0, f"Normalized raw_code overlap with paragraphs: {cross_raw}")


if __name__ == "__main__":
    unittest.main()
