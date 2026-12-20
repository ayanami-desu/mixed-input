"""Unit tests for Xiaohe Shuangpin codec, lexicon compiler, and eval benchmark."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixed_ml.lexicon_binary import LexiconBinaryReader
from mixed_ml.lexicon_compiler import compile_binary_lexicon, parse_simple_hotwords_yaml
from mixed_ml.shuangpin import encode_annotated_segments, load_xiaohe


class TestXiaoheShuangpin(unittest.TestCase):
    def setUp(self) -> None:
        self.scheme = load_xiaohe()

    def test_common_syllables_roundtrip(self) -> None:
        pairs = [
            ("wo", "wo"),
            ("yong", "ys"),
            ("huan", "hr"),
            ("xie", "xp"),
            ("dai", "dd"),
            ("shang", "uh"),
            ("hai", "hd"),
            ("zhi", "vi"),
            ("chu", "iu"),
            ("luo", "lo"),
            ("lv", "lv"),
            ("lve", "lt"),
            ("jue", "jt"),
            ("ang", "ah"),
            ("eng", "eg"),
            ("ai", "ai"),
            ("er", "er"),
            ("a", "aa"),
        ]
        for pinyin, code in pairs:
            self.assertEqual(self.scheme.encode_syllable(pinyin), code, pinyin)
            self.assertEqual(self.scheme.decode_code(code), pinyin, code)

    def test_all_valid_syllables_encodable(self) -> None:
        for syl in self.scheme.valid_syllables:
            code = self.scheme.encode_syllable(syl)
            self.assertIsNotNone(code, f"Missing Xiaohe code for valid syllable: {syl}")
            self.assertEqual(len(code), 2)
            self.assertEqual(self.scheme.decode_code(code), syl)

    def test_mixed_segment_encoding(self) -> None:
        code = encode_annotated_segments(
            [("wo", "我"), ("yong", "用"), "PyTorch", ("xie", "写"), ("dai", "代"), ("ma", "码")],
            scheme=self.scheme,
            lowercase_english=True,
        )
        self.assertEqual(code, "woyspytorchxpddma")

    def test_hotwords_and_lexicon_compile(self) -> None:
        hotwords_path = ROOT.parent / "config" / "user_hotwords.example.yaml"
        rows = parse_simple_hotwords_yaml(hotwords_path)
        keys = {r[0] for r in rows}
        self.assertIn("pytorch", keys)
        self.assertIn("k8s", keys)

        with tempfile.TemporaryDirectory() as tmpdir:
            bin_path = Path(tmpdir) / "lexicon.bin"
            stats = compile_binary_lexicon(output_bin=bin_path, hotwords_yaml=hotwords_path)
            self.assertTrue(bin_path.exists())
            self.assertGreater(stats["en_entries"], 10)
            reader = LexiconBinaryReader(bin_path)
            self.assertEqual(reader.lookup_english("pytorch", limit=1)[0].text, "PyTorch")

    def test_benchmark_schema_integrity(self) -> None:
        dev_core_rows = [
            json.loads(line)
            for line in (ROOT / "data" / "benchmark_dev_core.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        heldout_rows = [
            json.loads(line)
            for line in (ROOT / "data" / "benchmark_heldout.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertGreaterEqual(len(dev_core_rows), 160)
        self.assertGreaterEqual(len(heldout_rows), 120)
        self.assertEqual({r["id"] for r in dev_core_rows} & {r["id"] for r in heldout_rows}, set())
        for row in dev_core_rows + heldout_rows:
            self.assertTrue(row["raw_code"])
            self.assertTrue(row["expected"])

        wild_rows = [
            json.loads(line)
            for line in (ROOT / "data" / "benchmark_wild_blind.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertGreaterEqual(len(wild_rows), 1800)
        self.assertEqual(len({r["id"] for r in wild_rows}), len(wild_rows))


if __name__ == "__main__":
    unittest.main()
