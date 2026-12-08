#!/usr/bin/env python3
"""Unit tests for the Dynamic Seeded Wild-Noisy engine and benchmark_paragraphs.jsonl."""

from __future__ import annotations

import collections
import json
import random
import re
import string
import tempfile
import unittest
from pathlib import Path

from mixed_ml.build_paragraphs import (
    DEFAULT_OUTPUT as PARAGRAPHS_JSONL,
    EXISTING_NINE_DATASETS,
    load_all_existing_normalized_expected,
)
from mixed_ml.build_wild_blind import normalize_expected_for_dedup
from mixed_ml.wild_noisy import (
    QWERTY_ADJACENT,
    generate_wild_noisy_dataset,
    perturb_raw_code,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WILD_BLIND_JSONL = REPO_ROOT / "ml" / "data" / "benchmark_wild_blind.jsonl"
STRICT_RAW_RE = re.compile(r"^[a-z]+$")


class TestWildNoisy(unittest.TestCase):
    def test_qwerty_adjacency_completeness_and_symmetry(self) -> None:
        self.assertEqual(set(QWERTY_ADJACENT.keys()), set(string.ascii_lowercase))
        for key, neighbors in QWERTY_ADJACENT.items():
            self.assertGreaterEqual(len(neighbors), 2, f"{key} should have >=2 neighbors")
            self.assertNotIn(key, neighbors, f"{key} must not be adjacent to itself")
            self.assertEqual(len(neighbors), len(set(neighbors)), f"{key} has duplicate neighbors")
            for nb in neighbors:
                self.assertIn(nb, string.ascii_lowercase)
                self.assertIn(
                    key,
                    QWERTY_ADJACENT[nb],
                    f"Asymmetric QWERTY adjacency: {key} -> {nb} but not {nb} -> {key}",
                )

        # Spot-check physical neighbors (same-row + diagonal)
        self.assertEqual(set(QWERTY_ADJACENT["q"]), {"a", "w"})
        self.assertEqual(set(QWERTY_ADJACENT["f"]), {"c", "d", "g", "r", "t", "v"})
        self.assertEqual(set(QWERTY_ADJACENT["m"]), {"j", "k", "n"})

    def test_perturb_raw_code_determinism_and_seed_sensitivity(self) -> None:
        samples = [
            "keiyuiui",
            "zduuruihcizu",
            "claudeyijkuizvqldeaile",
            "nggzduligrlivercelyusupabase",
            "vegegsnghfuiys",
            "wwlebcvucache",
            "aaaa",
        ]
        for code in samples:
            noisy1, ops1 = perturb_raw_code(code, random.Random(12345), rate=0.06)
            noisy2, ops2 = perturb_raw_code(code, random.Random(12345), rate=0.06)
            self.assertEqual(noisy1, noisy2)
            self.assertEqual(ops1, ops2)
            self.assertTrue(STRICT_RAW_RE.fullmatch(noisy1), f"Invalid noisy code: {noisy1}")
            self.assertNotEqual(noisy1, code, f"Perturbed code must differ from clean: {code}")
            self.assertGreaterEqual(len(ops1), 1)
            for op in ops1:
                self.assertIn(op["op"], {"sub", "transpose", "drop"})
                self.assertIsInstance(op["pos"], int)

        # Different seeds should produce different perturbations
        out_seed_a = [perturb_raw_code(c, random.Random(101))[0] for c in samples]
        out_seed_b = [perturb_raw_code(c, random.Random(202))[0] for c in samples]
        self.assertNotEqual(out_seed_a, out_seed_b)

        # Edge cases: rate=0 or len < 4
        self.assertEqual(perturb_raw_code("keiyuiui", random.Random(1), rate=0.0), ("keiyuiui", []))
        self.assertEqual(perturb_raw_code("abc", random.Random(1), rate=0.06), ("abc", []))

    def test_perturb_edit_distribution(self) -> None:
        rng = random.Random(777)
        op_counter: collections.Counter[str] = collections.Counter()
        short_edits: list[int] = []
        long_edits: list[int] = []

        for _ in range(300):
            noisy_s, ops_s = perturb_raw_code("vegegsnghfui", rng, rate=0.06, max_edits=2)
            self.assertTrue(STRICT_RAW_RE.fullmatch(noisy_s))
            self.assertNotEqual(noisy_s, "vegegsnghfui")
            short_edits.append(len(ops_s))
            for op in ops_s:
                op_counter[op["op"]] += 1

            long_code = "nggzduligrlivercelyusupabase"
            noisy_l, ops_l = perturb_raw_code(long_code, rng, rate=0.06, max_edits=2)
            self.assertTrue(STRICT_RAW_RE.fullmatch(noisy_l))
            self.assertNotEqual(noisy_l, long_code)
            long_edits.append(len(ops_l))
            for op in ops_l:
                op_counter[op["op"]] += 1

        self.assertTrue(all(k == 1 for k in short_edits))
        self.assertTrue(all(1 <= k <= 2 for k in long_edits))
        self.assertGreater(sum(1 for k in long_edits if k == 2), 50)
        self.assertGreater(op_counter["sub"], op_counter["transpose"])
        self.assertGreater(op_counter["transpose"], op_counter["drop"])
        self.assertGreater(op_counter["drop"], 15)

    def test_generate_wild_noisy_dataset_split_and_reproducibility(self) -> None:
        self.assertTrue(WILD_BLIND_JSONL.exists(), "benchmark_wild_blind.jsonl must exist")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out1 = tmp / "noisy_42_a.jsonl"
            out2 = tmp / "noisy_42_b.jsonl"
            out3 = tmp / "noisy_99.jsonl"

            stats1 = generate_wild_noisy_dataset(
                source_jsonl=WILD_BLIND_JSONL,
                out_jsonl=out1,
                seed=42,
                limit=120,
                rate=0.06,
                clean_ratio=0.25,
            )
            stats2 = generate_wild_noisy_dataset(
                source_jsonl=WILD_BLIND_JSONL,
                out_jsonl=out2,
                seed=42,
                limit=120,
                rate=0.06,
                clean_ratio=0.25,
            )
            generate_wild_noisy_dataset(
                source_jsonl=WILD_BLIND_JSONL,
                out_jsonl=out3,
                seed=99,
                limit=120,
                rate=0.06,
                clean_ratio=0.25,
            )

            # Byte-identical for same seed, distinct for different seed
            self.assertEqual(out1.read_bytes(), out2.read_bytes())
            self.assertNotEqual(out1.read_bytes(), out3.read_bytes())
            self.assertEqual(stats1["total"], 120)
            self.assertEqual(stats1["clean_count"], 30)
            self.assertEqual(stats1["noisy_count"], 90)
            self.assertEqual(stats1["op_counts"], stats2["op_counts"])

            rows = [json.loads(line) for line in out1.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 120)
            clean_rows = [r for r in rows if not r["is_noisy"]]
            noisy_rows = [r for r in rows if r["is_noisy"]]
            self.assertEqual(len(clean_rows), 30)
            self.assertEqual(len(noisy_rows), 90)

            for r in clean_rows:
                self.assertEqual(r["raw_code"], r["clean_raw_code"])
                self.assertEqual(r["noise_ops"], [])
                self.assertEqual(r["noise_seed"], 42)
            for r in noisy_rows:
                self.assertNotEqual(r["raw_code"], r["clean_raw_code"])
                self.assertTrue(STRICT_RAW_RE.fullmatch(r["raw_code"]))
                self.assertGreaterEqual(len(r["noise_ops"]), 1)
                self.assertEqual(r["noise_seed"], 42)


class TestBenchmarkParagraphs(unittest.TestCase):
    def test_paragraphs_schema_and_zero_overlap(self) -> None:
        self.assertTrue(PARAGRAPHS_JSONL.exists(), f"Missing {PARAGRAPHS_JSONL}")
        rows = [
            json.loads(line)
            for line in PARAGRAPHS_JSONL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertGreaterEqual(len(rows), 120, "Must contain >= 120 paragraphs")

        seen_ids: set[str] = set()
        domain_counts: collections.Counter[str] = collections.Counter()
        excluded_norm = load_all_existing_normalized_expected(
            paths=EXISTING_NINE_DATASETS,
            extra_optional=(),
        )
        # Ensure all 9 existing datasets actually exist and were loaded
        for p in EXISTING_NINE_DATASETS:
            self.assertTrue(p.exists(), f"Reference dataset missing: {p}")

        overlap_count = 0
        total_sentences = 0

        for row in rows:
            for key in ("id", "domain", "source", "app_prior", "sentences"):
                self.assertIn(key, row)
            pid = row["id"]
            self.assertIsInstance(pid, str)
            self.assertNotIn(pid, seen_ids, f"Duplicate paragraph ID: {pid}")
            seen_ids.add(pid)
            domain_counts[row["domain"]] += 1

            sentences = row["sentences"]
            self.assertIsInstance(sentences, list)
            self.assertTrue(
                5 <= len(sentences) <= 8,
                f"Paragraph {pid} sentence count {len(sentences)} outside [5, 8]",
            )
            for sent in sentences:
                total_sentences += 1
                raw_code = sent.get("raw_code", "")
                expected = sent.get("expected", "")
                self.assertIsInstance(raw_code, str)
                self.assertIsInstance(expected, str)
                self.assertTrue(bool(expected.strip()), f"Empty expected in {pid}")
                self.assertTrue(
                    STRICT_RAW_RE.fullmatch(raw_code),
                    f"Non-[a-z]+ raw_code in {pid}",
                )
                self.assertTrue(
                    4 <= len(raw_code) <= 44,
                    f"raw_code length {len(raw_code)} outside [4, 44] in {pid}",
                )
                norm = normalize_expected_for_dedup(expected)
                if norm in excluded_norm:
                    overlap_count += 1

        self.assertEqual(overlap_count, 0, f"Found {overlap_count} overlapping sentences with existing 9 datasets")
        self.assertGreaterEqual(total_sentences, 600)
        for dom in ("tech_editorial", "wiki_encyclopedia", "tech_discussion"):
            self.assertGreaterEqual(domain_counts[dom], 35, f"Domain {dom} underrepresented: {domain_counts[dom]}")


if __name__ == "__main__":
    unittest.main()
