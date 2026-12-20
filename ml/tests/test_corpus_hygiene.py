"""Corpus-hygiene and Dim 7 lockbox isolation tests.

Verifies:
  1. Zero ID or exact/normalized (raw_code, expected) overlap between benchmark_dev_core
     and benchmark_heldout.
  2. Zero exact or normalized (raw_code, expected) overlap between any evaluation dataset
     and real_multisource_train.jsonl.
  3. Zero internal duplicate pairs and zero cross-dataset overlaps across core, heldout,
     real_pain, fluency_v2, and cn_hijack_guard.
  4. benchmark_cn_hijack_guard.jsonl has >= 300 unique pure-Chinese (raw_code, expected) pairs.
  5. Zero overlap between sealed lockbox datasets (benchmark_sealed_ood, benchmark_paragraphs)
     and dev/train datasets (SEALED DISCIPLINE: never prints raw sealed sentences).
  6. Dim 7 Wild-Noisy defaults point to benchmark_sealed_ood.jsonl with a non-static rotating
     seed and reject dev-profile sources unless explicitly overridden.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DATA_DIR = ROOT / "data"
sys.path.insert(0, str(ROOT / "src"))

from mixed_ml.build_wild_blind import normalize_expected_for_dedup, normalize_raw_for_dedup
from mixed_ml.eval_suite import cli as eval_cli
from mixed_ml.eval_suite import models as eval_models
from mixed_ml.eval_suite.models import contains_ascii_letter


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _extract_pairs(path: Path) -> Tuple[Set[Tuple[str, str]], Set[Tuple[str, str]]]:
    exact: Set[Tuple[str, str]] = set()
    norm: Set[Tuple[str, str]] = set()
    for row in _load_jsonl(path):
        if "raw_code" in row and "expected" in row:
            raw = str(row["raw_code"])
            exp = str(row["expected"])
            exact.add((raw, exp))
            norm.add((normalize_raw_for_dedup(raw), normalize_expected_for_dedup(exp)))
        for sent in row.get("sentences") or []:
            raw = str(sent.get("raw_code", ""))
            exp = str(sent.get("expected", ""))
            if raw and exp:
                exact.add((raw, exp))
                norm.add((normalize_raw_for_dedup(raw), normalize_expected_for_dedup(exp)))
    return exact, norm


class TestCorpusHygiene(unittest.TestCase):
    def test_dev_core_and_heldout_are_strictly_disjoint(self) -> None:
        dev_core_path = DATA_DIR / "benchmark_dev_core.jsonl"
        heldout_path = DATA_DIR / "benchmark_heldout.jsonl"
        self.assertTrue(dev_core_path.exists(), "benchmark_dev_core.jsonl must exist")
        self.assertTrue(heldout_path.exists(), "benchmark_heldout.jsonl must exist")
        self.assertFalse(
            (DATA_DIR / "benchmark_all.jsonl").exists(),
            "Legacy superset benchmark_all.jsonl must not coexist with benchmark_dev_core.jsonl",
        )

        dev_core = _load_jsonl(dev_core_path)
        heldout = _load_jsonl(heldout_path)

        self.assertTrue(all(r.get("origin") != "heldout" for r in dev_core))
        dev_ids = {str(r["id"]) for r in dev_core}
        ho_ids = {str(r["id"]) for r in heldout}
        self.assertEqual(dev_ids & ho_ids, set(), "Shared case IDs between dev_core and heldout")

        dev_exact, dev_norm = _extract_pairs(dev_core_path)
        ho_exact, ho_norm = _extract_pairs(heldout_path)
        self.assertEqual(dev_exact & ho_exact, set(), "Exact (raw_code, expected) overlap between dev_core and heldout")
        self.assertEqual(dev_norm & ho_norm, set(), "Normalized (raw_code, expected) overlap between dev_core and heldout")

    def test_zero_overlap_between_all_eval_datasets_and_train(self) -> None:
        train_path = DATA_DIR / "real_multisource_train.jsonl"
        self.assertTrue(train_path.exists(), "real_multisource_train.jsonl must exist")
        train_exact, train_norm = _extract_pairs(train_path)
        train_norm_exp = {exp for _, exp in train_norm}

        eval_files = [
            "benchmark_dev_core.jsonl",
            "benchmark_heldout.jsonl",
            "benchmark_real_pain.jsonl",
            "benchmark_fluency_v2.jsonl",
            "benchmark_cn_hijack_guard.jsonl",
            "benchmark_wild_blind.jsonl",
            "real_multisource_heldout.jsonl",
            "benchmark_sealed_ood.jsonl",
            "benchmark_paragraphs.jsonl",
        ]
        for fname in eval_files:
            p = DATA_DIR / fname
            self.assertTrue(p.exists(), f"Missing eval dataset: {fname}")
            ev_exact, ev_norm = _extract_pairs(p)
            # SEALED DISCIPLINE: only report overlap counts, never raw sentences.
            self.assertEqual(len(ev_exact & train_exact), 0, f"{fname}: exact (raw_code, expected) overlap with train")
            self.assertEqual(len(ev_norm & train_norm), 0, f"{fname}: normalized (raw_code, expected) overlap with train")
            if fname in {"benchmark_fluency_v2.jsonl", "benchmark_real_pain.jsonl", "benchmark_sealed_ood.jsonl"}:
                ev_norm_exp = {exp for _, exp in ev_norm}
                self.assertEqual(
                    len(ev_norm_exp & train_norm_exp),
                    0,
                    f"{fname}: normalized expected overlap with train (count={len(ev_norm_exp & train_norm_exp)})",
                )

    def test_no_internal_duplicates_or_cross_dataset_overlaps_in_curated_suites(self) -> None:
        curated = [
            "benchmark_dev_core.jsonl",
            "benchmark_heldout.jsonl",
            "benchmark_real_pain.jsonl",
            "benchmark_fluency_v2.jsonl",
            "benchmark_cn_hijack_guard.jsonl",
        ]
        seen_by_ds: Dict[str, Set[Tuple[str, str]]] = {}
        for fname in curated:
            rows = _load_jsonl(DATA_DIR / fname)
            pairs = [(str(r["raw_code"]), str(r["expected"])) for r in rows]
            self.assertEqual(
                len(pairs),
                len(set(pairs)),
                f"{fname}: contains {len(pairs) - len(set(pairs))} duplicate (raw_code, expected) rows",
            )
            seen_by_ds[fname] = set(pairs)

        for i, n1 in enumerate(curated):
            for n2 in curated[i + 1 :]:
                overlap = seen_by_ds[n1] & seen_by_ds[n2]
                self.assertEqual(
                    len(overlap),
                    0,
                    f"Cross-dataset (raw_code, expected) overlap between {n1} and {n2}: {len(overlap)}",
                )

    def test_cn_hijack_guard_unique_pure_cn_pair_count(self) -> None:
        guard_path = DATA_DIR / "benchmark_cn_hijack_guard.jsonl"
        rows = _load_jsonl(guard_path)
        unique_pairs = {(str(r["raw_code"]), str(r["expected"])) for r in rows}
        self.assertGreaterEqual(len(unique_pairs), 300, f"Expected >= 300 unique pairs, got {len(unique_pairs)}")
        self.assertEqual(len(unique_pairs), len(rows), "Every cn_hijack_guard row must have a unique (raw_code, expected) pair")
        for row in rows:
            self.assertFalse(contains_ascii_letter(str(row["expected"])), f"ASCII letter in pure-CN guard row {row['id']}")

    def test_lockbox_datasets_have_zero_overlap_with_dev_and_train(self) -> None:
        non_lockbox = [
            "real_multisource_train.jsonl",
            "real_multisource_heldout.jsonl",
            "benchmark_dev_core.jsonl",
            "benchmark_heldout.jsonl",
            "benchmark_real_pain.jsonl",
            "benchmark_fluency_v2.jsonl",
            "benchmark_cn_hijack_guard.jsonl",
            "benchmark_wild_blind.jsonl",
        ]
        dev_norm_pairs: Set[Tuple[str, str]] = set()
        dev_norm_exp: Set[str] = set()
        for fname in non_lockbox:
            _, norm_pairs = _extract_pairs(DATA_DIR / fname)
            dev_norm_pairs.update(norm_pairs)
            dev_norm_exp.update(exp for _, exp in norm_pairs)

        for lockbox_name in ("benchmark_sealed_ood.jsonl", "benchmark_paragraphs.jsonl"):
            _, lb_norm_pairs = _extract_pairs(DATA_DIR / lockbox_name)
            lb_norm_exp = {exp for _, exp in lb_norm_pairs}
            # SEALED DISCIPLINE: never print raw sealed sentences in assertion messages.
            pair_ov = len(lb_norm_pairs & dev_norm_pairs)
            exp_ov = len(lb_norm_exp & dev_norm_exp)
            self.assertEqual(pair_ov, 0, f"{lockbox_name}: normalized pair overlap with dev/train count={pair_ov}")
            self.assertEqual(exp_ov, 0, f"{lockbox_name}: normalized expected overlap with dev/train count={exp_ov}")

    def test_dim7_defaults_point_to_sealed_source_with_rotating_seed(self) -> None:
        args = eval_cli.parse_args([])
        self.assertEqual(args.wild_noisy_source.resolve(), eval_models.DEFAULT_SEALED_OOD_DATASET.resolve())
        self.assertIsNone(args.wild_noisy_seed)
        self.assertFalse(args.allow_dev_wild_noisy_source)

        # Default rotating seed helper returns positive non-static ints
        seeds = {eval_models.resolve_wild_noisy_seed(None) for _ in range(5)}
        self.assertGreater(len(seeds), 1, "Rotating seed should not be static")
        self.assertNotIn(20261209, seeds)
        self.assertEqual(eval_models.resolve_wild_noisy_seed(12345), 12345)

        # Dev-profile sources must be rejected unless explicitly overridden
        for forbidden in eval_models.DEV_PROFILE_DIM7_FORBIDDEN_SOURCES:
            with self.assertRaises(ValueError):
                eval_cli._validate_wild_noisy_source(forbidden, allow_dev_source=False)
            eval_cli._validate_wild_noisy_source(forbidden, allow_dev_source=True)

        # Sealed OOD source is accepted without override
        eval_cli._validate_wild_noisy_source(eval_models.DEFAULT_SEALED_OOD_DATASET, allow_dev_source=False)


if __name__ == "__main__":
    unittest.main()
