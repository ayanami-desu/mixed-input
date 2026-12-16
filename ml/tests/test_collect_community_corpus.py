import json
import tempfile
import unittest
from pathlib import Path

from mixed_ml.collect_community_corpus import (
    load_frozen_heldout,
    load_sourced_rows,
    main,
    validate_io_paths,
    verify_zero_overlap,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class CollectCommunityCorpusTests(unittest.TestCase):
    def test_validate_io_paths_rejects_self_feeding_and_duplicate_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train.jsonl"
            heldout = root / "heldout.jsonl"
            other = root / "raw.jsonl"

            with self.assertRaises(ValueError):
                validate_io_paths([train], train, heldout)
            with self.assertRaises(ValueError):
                validate_io_paths([heldout], train, heldout)
            with self.assertRaises(ValueError):
                validate_io_paths([other], train, train)

            # Distinct paths succeed
            validate_io_paths([other], train, heldout)

    def test_load_sourced_rows_preserves_sources_and_requires_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "multi.jsonl"
            _write_jsonl(
                raw,
                [
                    {"source": "github", "category": "pure_chinese", "raw_code": "ceuiyi", "expected": "测试一"},
                    {"source": "zhihu", "category": "pure_chinese", "raw_code": "ceuier", "expected": "测试二"},
                ],
            )
            grouped = load_sourced_rows([raw], set(), set())
            self.assertEqual(set(grouped.keys()), {"github", "zhihu"})
            self.assertEqual(grouped["zhihu"][0]["source"], "zhihu")

            bad = root / "missing_source.jsonl"
            _write_jsonl(bad, [{"category": "pure_chinese", "raw_code": "ceuisj", "expected": "测试三"}])
            with self.assertRaises(ValueError):
                load_sourced_rows([bad], set(), set())

    def test_frozen_heldout_prevents_train_leakage_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frozen_in = root / "frozen_heldout.jsonl"
            raw_in = root / "raw_inputs.jsonl"
            train_out = root / "rebuilt_train.jsonl"
            heldout_out = root / "rebuilt_heldout.jsonl"

            frozen_rows = [
                {"source": "github", "category": "pure_chinese", "raw_code": "hoaa", "expected": "保留一"},
                {"source": "zhihu", "category": "pure_chinese", "raw_code": "hobb", "expected": "保留二"},
            ]
            # Deliberately include overlapping raw_code & overlapping expected inside raw_in
            raw_rows = [
                {"source": "github", "category": "pure_chinese", "raw_code": "hoaa", "expected": "同码异文"},
                {"source": "zhihu", "category": "pure_chinese", "raw_code": "diff", "expected": "保留二"},
                {"source": "v2ex", "category": "pure_chinese", "raw_code": "trcc", "expected": "新训练一"},
                {"source": "douban", "category": "pure_chinese", "raw_code": "trdd", "expected": "新训练二"},
            ]
            _write_jsonl(frozen_in, frozen_rows)
            _write_jsonl(raw_in, raw_rows)

            rc = main(
                [
                    "--extra-input",
                    str(raw_in),
                    "--frozen-heldout",
                    str(frozen_in),
                    "--skip-fetch",
                    "--train-out",
                    str(train_out),
                    "--heldout-out",
                    str(heldout_out),
                ]
            )
            self.assertEqual(rc, 0)

            out_train = _read_jsonl(train_out)
            out_heldout = _read_jsonl(heldout_out)

            # Frozen heldout preserved verbatim (with original sources)
            self.assertEqual(len(out_heldout), 2)
            self.assertEqual({r["source"] for r in out_heldout}, {"github", "zhihu"})
            self.assertEqual({r["expected"] for r in out_heldout}, {"保留一", "保留二"})

            # Only non-overlapping rows enter train, preserving real source tags
            self.assertEqual(len(out_train), 2)
            self.assertEqual({r["source"] for r in out_train}, {"v2ex", "douban"})
            self.assertEqual({r["expected"] for r in out_train}, {"新训练一", "新训练二"})

            # Zero overlap on both raw_code and expected
            verify_zero_overlap(out_train, out_heldout)

    def test_verify_zero_overlap_detects_collisions(self) -> None:
        with self.assertRaises(ValueError):
            verify_zero_overlap(
                [{"raw_code": "abcd", "expected": "甲乙"}],
                [{"raw_code": "abcd", "expected": "丙丁"}],
            )
        with self.assertRaises(ValueError):
            verify_zero_overlap(
                [{"raw_code": "abcd", "expected": "甲乙"}],
                [{"raw_code": "efgh", "expected": "甲乙"}],
            )

    def test_real_multisource_dataset_has_zero_overlap(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        train_path = repo_root / "ml" / "data" / "real_multisource_train.jsonl"
        heldout_path = repo_root / "ml" / "data" / "real_multisource_heldout.jsonl"
        if not train_path.exists() or not heldout_path.exists():
            self.skipTest("real_multisource datasets not present")
        seen_exp: set[str] = set()
        seen_raw: set[str] = set()
        ho = load_frozen_heldout(heldout_path, seen_exp, seen_raw)
        tr = _read_jsonl(train_path)
        verify_zero_overlap(tr, ho)


if __name__ == "__main__":
    unittest.main()
