"""Corpus-hygiene tests for `ml/data/` sources and built `ml/data/eval/` sets.

Verifies:
  1. Zero exact or normalized overlap between evaluation datasets (both legacy sources
     and built `ml/data/eval/{dev,smoke,archive}.jsonl`) and `real_multisource_train.jsonl`.
  2. Structural hygiene of `ml/data/eval/`: unique `doc_id`, unique normalized `expected`
     within each split, `dev` and `archive` strictly disjoint, `smoke` subset of `dev`.
  3. Zero internal duplicate `(raw_code, expected)` rows in `benchmark_real_pain.jsonl`.
  4. `benchmark_all.jsonl` and `benchmark_heldout.jsonl` agree on shared IDs (prevents
     Xiaohe reading drift such as `hae_07`).
  5. `benchmark_cn_hijack_guard.jsonl` contains only pure-Chinese targets (no ASCII letters),
     and the deduplicated `cn_guard` clauses in `ml/data/eval/` are all unique.
  6. Sealed datasets (`benchmark_sealed_ood.jsonl`, `benchmark_paragraphs.jsonl`) never
     leak raw text into assertion messages.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
EVAL_DIR = DATA_DIR / "eval"
sys.path.insert(0, str(ROOT / "src"))

from mixed_ml.build_wild_blind import normalize_expected_for_dedup, normalize_raw_for_dedup
from mixed_ml.eval.dataset import POOL_SOURCES, TRAIN_FILE, normalize_text


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _has_ascii_letter(text: str) -> bool:
    return any("a" <= ch.lower() <= "z" for ch in text)


def _extract_source_pairs(path: Path) -> Tuple[Set[Tuple[str, str]], Set[Tuple[str, str]]]:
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
    @classmethod
    def setUpClass(cls) -> None:
        train_path = DATA_DIR / TRAIN_FILE
        cls.train_exact, cls.train_norm = _extract_source_pairs(train_path)
        cls.train_norm_exp = {exp for _, exp in cls.train_norm}
        cls.train_eval_norm_exp = {
            normalize_text(str(r["expected"]))
            for r in _load_jsonl(train_path)
            if r.get("expected")
        }

    def test_zero_overlap_between_source_datasets_and_train(self) -> None:
        source_files = [name for name, _ in POOL_SOURCES] + ["benchmark_fluency_v2.jsonl"]
        strict_exp_files = {
            "benchmark_fluency_v2.jsonl",
            "benchmark_real_pain.jsonl",
            "benchmark_sealed_ood.jsonl",
            "real_multisource_heldout.jsonl",
        }
        for fname in source_files:
            path = DATA_DIR / fname
            self.assertTrue(path.exists(), f"Missing dataset: {fname}")
            ev_exact, ev_norm = _extract_source_pairs(path)
            # SEALED DISCIPLINE: only report overlap counts, never raw sentences.
            self.assertEqual(len(ev_exact & self.train_exact), 0, f"{fname}: exact overlap with train")
            self.assertEqual(len(ev_norm & self.train_norm), 0, f"{fname}: normalized pair overlap with train")
            if fname in strict_exp_files:
                ev_norm_exp = {exp for _, exp in ev_norm}
                self.assertEqual(
                    len(ev_norm_exp & self.train_norm_exp),
                    0,
                    f"{fname}: normalized expected overlap with train (count={len(ev_norm_exp & self.train_norm_exp)})",
                )

    def test_built_eval_sets_disjoint_unique_and_leak_free(self) -> None:
        sets: Dict[str, List[Dict[str, Any]]] = {}
        for split in ("dev", "smoke", "archive"):
            path = EVAL_DIR / f"{split}.jsonl"
            self.assertTrue(path.exists(), f"Missing built eval split: {path}")
            docs = _load_jsonl(path)
            sets[split] = docs

            doc_ids = [d["doc_id"] for d in docs]
            self.assertEqual(len(doc_ids), len(set(doc_ids)), f"{split}: duplicate doc_id")

            norm_exps: List[str] = []
            train_ov = 0
            for doc in docs:
                for clause in doc["clauses"]:
                    exp = str(clause["expected"])
                    norm_exps.append(normalize_text(exp))
                    if (
                        normalize_text(exp) in self.train_eval_norm_exp
                        or normalize_expected_for_dedup(exp) in self.train_norm_exp
                    ):
                        train_ov += 1
            self.assertEqual(len(norm_exps), len(set(norm_exps)), f"{split}: duplicate normalized expected clause")
            # SEALED DISCIPLINE: report count only.
            self.assertEqual(train_ov, 0, f"{split}: overlap with train count={train_ov}")

        dev_ids = {d["doc_id"] for d in sets["dev"]}
        smoke_ids = {d["doc_id"] for d in sets["smoke"]}
        archive_ids = {d["doc_id"] for d in sets["archive"]}
        self.assertEqual(dev_ids & archive_ids, set(), "dev and archive must be disjoint")
        self.assertTrue(smoke_ids.issubset(dev_ids), "smoke must be a subset of dev")

    def test_real_pain_has_no_internal_duplicates(self) -> None:
        rows = _load_jsonl(DATA_DIR / "benchmark_real_pain.jsonl")
        pairs = [(str(r["raw_code"]), str(r["expected"])) for r in rows]
        self.assertEqual(
            len(pairs),
            len(set(pairs)),
            f"benchmark_real_pain.jsonl contains {len(pairs) - len(set(pairs))} duplicate pairs",
        )

    def test_benchmark_all_matches_heldout_on_shared_ids(self) -> None:
        all_by_id = {str(r["id"]): r for r in _load_jsonl(DATA_DIR / "benchmark_all.jsonl")}
        ho_by_id = {str(r["id"]): r for r in _load_jsonl(DATA_DIR / "benchmark_heldout.jsonl")}
        shared = set(all_by_id) & set(ho_by_id)
        self.assertGreaterEqual(len(shared), 100)
        mismatches = [
            cid
            for cid in sorted(shared)
            if all_by_id[cid]["raw_code"] != ho_by_id[cid]["raw_code"]
            or all_by_id[cid]["expected"] != ho_by_id[cid]["expected"]
        ]
        self.assertEqual(mismatches, [], f"Mismatched shared IDs between benchmark_all and benchmark_heldout: {mismatches}")

    def test_cn_hijack_guard_pure_cn_and_eval_slice_unique(self) -> None:
        rows = _load_jsonl(DATA_DIR / "benchmark_cn_hijack_guard.jsonl")
        for row in rows:
            self.assertFalse(_has_ascii_letter(str(row["expected"])), f"ASCII letter in pure-CN guard row {row['id']}")

        guard_exps: List[str] = []
        for split in ("dev", "archive"):
            for doc in _load_jsonl(EVAL_DIR / f"{split}.jsonl"):
                if doc.get("slice") == "cn_guard":
                    for clause in doc["clauses"]:
                        self.assertFalse(_has_ascii_letter(str(clause["expected"])))
                        guard_exps.append(normalize_text(str(clause["expected"])))
        self.assertEqual(len(guard_exps), len(set(guard_exps)), "cn_guard slice across dev+archive must be unique")


if __name__ == "__main__":
    unittest.main()
