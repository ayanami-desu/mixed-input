"""Unit tests for Lexicon Binary v1 (MXLEX01) compiler (`lexicon_binary.py`), cleaning rules, and CLI."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from mixed_ml.lexicon_binary import (
    FLAG_IS_AMBIGUOUS_TECH_3,
    FLAG_IS_ENGLISH,
    FLAG_IS_FUZZY_ELIGIBLE,
    FLAG_IS_HIGH_CONFLICT_2,
    FLAG_IS_KNOWN_TECH_3,
    FLAG_IS_LOW_FREQ_TITLE_CASE_4,
    FLAG_IS_MIXED_CN_EN,
    FLAG_IS_PARTICLE,
    FLAG_IS_PROPER,
    FLAG_IS_TECH,
    DartsCloneBuilder,
    LexiconBinaryReader,
    dat_exact_lookup,
    score_q_to_score,
    score_to_score_q,
)
from mixed_ml.lexicon_compiler import compile_binary_lexicon


class TestLexiconBinaryAndCleaning(unittest.TestCase):
    def test_darts_clone_builder_roundtrip_and_large_keys(self) -> None:
        items = sorted(
            [
                (b"a", 1),
                (b"ab", 2),
                (b"abc", 3),
                (b"abcd", 4),
                (b"b", 5),
                (b"ba", 6),
                (b"ke", 7),
                (b"key", 8),
                (b"keyi", 9),
                (b"ziddli", 10),
            ]
            + [(f"w{i:05d}".encode("ascii"), 100 + i) for i in range(1500)]
        )
        units = DartsCloneBuilder().build(items)
        for k, v in items:
            self.assertEqual(dat_exact_lookup(units, k), v)
        self.assertIsNone(dat_exact_lookup(units, b"missing"))
        self.assertIsNone(dat_exact_lookup(units, b"abx"))

    def test_darts_clone_no_base_aliasing_false_positives(self) -> None:
        # Regression test: sibling/descendant nodes must never share `node_pos ^ offset`
        # (which previously caused `gghcdu` to alias `gghcdebchu`).
        keys = sorted(
            {
                b"gghc",
                b"gghcdebchu",
                b"gghcdebcdi",
                b"gghcdefu",
                b"gghcdi",
            }
            | {f"aa{c0}{c1}de{c2}u".encode("ascii") for c0 in "abcd" for c1 in "efgh" for c2 in "ijkl"}
            | {f"aa{c0}{c1}".encode("ascii") for c0 in "abcd" for c1 in "efgh"}
        )
        key_set = set(keys)
        units = DartsCloneBuilder().build([(k, idx + 1) for idx, k in enumerate(keys)])
        for idx, k in enumerate(keys):
            self.assertEqual(dat_exact_lookup(units, k), idx + 1)
        # Exhaustively verify single-char suffix probes that are NOT in key_set return None
        self.assertIsNone(dat_exact_lookup(units, b"gghcdu"))
        for k in keys:
            for prefix_len in range(1, len(k)):
                pref = k[:prefix_len]
                for b in b"abcdefghijklmnopqrstuvwxyz":
                    probe = pref + bytes([b])
                    if probe not in key_set:
                        self.assertIsNone(dat_exact_lookup(units, probe), f"False positive DAT hit for {probe!r}")

    def test_cleaning_rules_flags_and_binary_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dict_8105 = tmp / "8105.dict.yaml"
            dict_8105.write_text(
                "---\nname: 8105\n...\n"
                "了\tle\t3480000\n"
                "来\tlai\t14800000\n"
                "把\tba\t5000000\n"
                "吧\tba\t3000000\n"
                "可\tke\t6000000\n"
                "以\tyi\t6000000\n"
                "尝\tchang\t100000\n"
                "自\tzi\t4000000\n"
                "动\tdong\t4000000\n"
                "关\tguan\t4000000\n"
                "还\thai\t5000000\n"
                "是\tshi\t8000000\n"
                "对\tdui\t5000000\n"
                "端\tduan\t2000000\n"
                "什\tshen\t3000000\n"
                "么\tme\t3000000\n"
                "样\tyang\t3000000\n"
                "子\tzi\t3000000\n",
                encoding="utf-8",
            )
            dict_base = tmp / "base.dict.yaml"
            dict_base.write_text(
                "---\nname: base\n...\n"
                "可以\tke yi\t500000\n"
                "还是\thai shi\t400000\n"
                "什么样子\tshen me yang zi\t80000\n"
                "九八七六五四三二一\tjiu ba qi liu wu si san er yi\t99999\n"  # > 16 code len -> dropped
                "安东尼·戴维斯\tan dong ni dai wei si\t5000\n"  # middle dot -> dropped
                "𠀀𠀁\tke yi\t5000\n"  # non-BMP -> dropped
                "阿巴敦重甲\ta ba dun zhong jia\t10\n",  # weight <= 100 4+ char spam -> dropped
                encoding="utf-8",
            )
            dict_ext = tmp / "ext.dict.yaml"
            dict_ext.write_text(
                "---\nname: ext\n...\n"
                "可以的\tke yi de\t100\n"  # dangling tail -> dropped
                "还是把\thai shi ba\t100\n"  # dangling tail -> dropped
                "自动关\tzi dong guan\t100\n",  # kept when non-dangling, dropped if dangling
                encoding="utf-8",
            )
            dict_tencent = tmp / "tencent.dict.yaml"
            dict_tencent.write_text(
                "---\nname: tencent\n...\n"
                "可以尝\t100\n"  # unannotated len >= 3 phrase -> dropped
                "还是把\t100\n",
                encoding="utf-8",
            )
            mixed_tbl = tmp / "cn_en_flypy.txt"
            mixed_tbl.write_text("U盘\tupj\t12000\nB站\tbvj\t12000\n", encoding="utf-8")

            en_dict = tmp / "en.dict.yaml"
            en_dict.write_text(
                "---\nname: en\n...\n"
                "UI\tui\t5000\n"
                "key\tkey\t5000\n"
                "api\tapi\t5000\n"
                "Mark\tmark\t3000\n"
                "Claude\tclaude\t12000\n"
                "PyTorch\tpytorch\t12000\n",
                encoding="utf-8",
            )

            out_bin = tmp / "lexicon.bin"
            stats = compile_binary_lexicon(
                output_bin=out_bin,
                rime_dicts=[dict_8105, dict_base, dict_ext],
                rime_unannotated_dicts=[dict_tencent],
                rime_en_dicts=[en_dict],
                rime_mixed_tables=[mixed_tbl],
                hotwords_yaml=REPO_ROOT / "config" / "user_hotwords.example.yaml",
                clean_noise=True,
            )
            self.assertTrue(out_bin.exists())
            self.assertEqual(stats["file_size_bytes"], out_bin.stat().st_size)

            reader = LexiconBinaryReader(out_bin, verify_crc=True)
            # Bitmap checks
            self.assertTrue(reader.is_valid_pair("ke"))
            self.assertTrue(reader.is_valid_pair("yi"))
            self.assertTrue(reader.is_valid_initial("l"))

            # Cleaned junk must be absent (`还是把` dropped while curated `tech_cn_supplement` `还是吧` preserved)
            self.assertEqual([r.text for r in reader.lookup_chinese("abadvsjxx")], [])
            self.assertEqual([r.text for r in reader.lookup_chinese("keyide")], [])
            hduiba_texts = [r.text for r in reader.lookup_chinese("hduiba")]
            self.assertNotIn("还是把", hduiba_texts)
            self.assertIn("还是吧", hduiba_texts)
            self.assertEqual([r.text for r in reader.lookup_chinese("keyiih")], [])
            self.assertNotIn("𠀀𠀁", [r.text for r in reader.lookup_chinese("keyi")])

            # Preserved clean entries + tech_cn_supplement
            self.assertEqual(reader.lookup_chinese("keyi")[0].text, "可以")
            self.assertEqual(reader.lookup_chinese("dvdr")[0].text, "对端")
            self.assertTrue(reader.lookup_chinese("dvdr")[0].flags & FLAG_IS_TECH)
            self.assertTrue(reader.lookup_chinese("ba")[0].flags & FLAG_IS_PARTICLE)

            # Initial l -> 了 priority
            init_l = reader.lookup_chinese_initial("l", limit=5)
            self.assertEqual(init_l[0].text, "了")

            # Odd prefix precomputation (7-code ufmeyhz -> 什么样子)
            odd_hits = reader.lookup_chinese_odd_prefix("ufmeyhz", limit=3)
            self.assertEqual([r.text for r in odd_hits], ["什么样子"])

            # Mixed CN-EN
            upj = reader.lookup_mixed_cn_en("upj")
            self.assertEqual(len(upj), 1)
            self.assertEqual(upj[0].text, "U盘")
            self.assertTrue(upj[0].flags & FLAG_IS_MIXED_CN_EN)

            # English EntryFlags + SymSpell
            ui_rec = reader.lookup_english("ui")[0]
            self.assertTrue(ui_rec.flags & FLAG_IS_ENGLISH)
            self.assertTrue(ui_rec.flags & FLAG_IS_HIGH_CONFLICT_2)

            key_rec = reader.lookup_english("key")[0]
            self.assertTrue(key_rec.flags & FLAG_IS_KNOWN_TECH_3)
            self.assertTrue(key_rec.flags & FLAG_IS_AMBIGUOUS_TECH_3)

            mark_rec = reader.lookup_english("mark")[0]
            self.assertTrue(mark_rec.flags & FLAG_IS_LOW_FREQ_TITLE_CASE_4)
            self.assertTrue(mark_rec.flags & FLAG_IS_PROPER)

            claude_rec = reader.lookup_english("claude")[0]
            self.assertTrue(claude_rec.flags & FLAG_IS_FUZZY_ELIGIBLE)

            sym_hits = reader.lookup_symspell_delete1("claud")
            self.assertIn("Claude", [r.text for r in sym_hits])

            # Score quantization precision check (< 0.001 log-prob)
            sq = score_to_score_q(500000)
            import math
            expected_score = math.log(500001.0) - math.log(1_000_000_000.0)
            self.assertAlmostEqual(score_q_to_score(sq), expected_score, delta=0.001)

            # Corrupt CRC detection
            raw = bytearray(out_bin.read_bytes())
            raw[-1] ^= 0xFF
            bad_bin = tmp / "bad.bin"
            bad_bin.write_bytes(raw)
            with self.assertRaises(ValueError):
                LexiconBinaryReader(bad_bin, verify_crc=True)

    def test_cli_binary_output_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_bin = tmp / "cli.bin"
            res = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "mixed_ml.lexicon_compiler",
                    "--binary-output",
                    str(out_bin),
                    "--en-dict",
                    str(REPO_ROOT / "config" / "en_dicts" / "tech_supplement.txt"),
                ],
                cwd=str(REPO_ROOT),
                env={"PYTHONPATH": str(ROOT / "src")},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Compiled binary lexicon", res.stdout)
            reader = LexiconBinaryReader(out_bin, verify_crc=True)
            self.assertEqual(reader.lookup_english("pytorch")[0].text, "PyTorch")

    def test_general_en_dict_safety_filter_and_symspell_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dict_8105 = tmp / "8105.dict.yaml"
            dict_8105.write_text(
                "---\nname: 8105\n...\n"
                "北\tbei\t5000000\n"
                "京\tjing\t5000000\n"
                "测\tce\t5000000\n"
                "试\tshi\t5000000\n",
                encoding="utf-8",
            )
            dict_base = tmp / "base.dict.yaml"
            dict_base.write_text(
                "---\nname: base\n...\n"
                "北京\tbei jing\t500000\n"
                "测试\tce shi\t400000\n"
                "北京测\tbei jing ce\t10000\n",
                encoding="utf-8",
            )
            tech_en = tmp / "tech.txt"
            tech_en.write_text(
                "PyTorch\t30000\n"
                "Docker\t25000\n",
                encoding="utf-8",
            )
            gen_en = tmp / "general.tsv"
            gen_en.write_text(
                "hoon\t1500\n"        # len 4 -> dropped
                "bwjkce\t2000\n"      # collides with CN Shuangpin `北京测` -> dropped
                "reids\t5\n"          # below min_general_en_weight (web typo tail) -> dropped
                "pytorch\t100\n"      # already in tech_en -> must not overwrite PyTorch
                "flexible\t4000\n"    # clean general word -> kept, is_tech=False
                "astronomy\t3000\n"   # clean general word -> kept
                "quintessential\t25\n",  # clean general word -> kept in EnDAT, capped out of SymSpell
                encoding="utf-8",
            )
            out_bin = tmp / "safe_expanded.bin"
            stats = compile_binary_lexicon(
                output_bin=out_bin,
                rime_dicts=[dict_8105, dict_base],
                cn_dicts=[],
                en_dicts=[tech_en],
                general_en_dicts=[gen_en],
                min_general_en_weight=20,
                max_symspell_words=3,
            )
            reader = LexiconBinaryReader(out_bin, verify_crc=True)
            # Short, low-weight typo tail, and CN-colliding general words must be excluded
            self.assertEqual(reader.lookup_english("hoon"), [])
            self.assertEqual(reader.lookup_english("bwjkce"), [])
            self.assertEqual(reader.lookup_english("reids"), [])
            # Curated tech word casing & weight preserved
            pt = reader.lookup_english("pytorch")[0]
            self.assertEqual(pt.text, "PyTorch")
            self.assertTrue(pt.flags & FLAG_IS_TECH)
            # Clean general word added with is_tech=False
            flex = reader.lookup_english("flexible")[0]
            self.assertEqual(flex.text, "flexible")
            self.assertFalse(flex.flags & FLAG_IS_TECH)
            # All 3 clean general words exist in EnDAT for exact O(1) lookup
            self.assertEqual(reader.lookup_english("quintessential")[0].text, "quintessential")
            # SymSpell cap=3 keeps the 2 tech words (PyTorch, Docker) + top 1 general word (flexible)
            self.assertIn("PyTorch", [r.text for r in reader.lookup_symspell_delete1("pytorc")])
            self.assertIn("Docker", [r.text for r in reader.lookup_symspell_delete1("docke")])
            self.assertIn("flexible", [r.text for r in reader.lookup_symspell_delete1("flexibl")])
            self.assertEqual(reader.lookup_symspell_delete1("quintessentia"), [])
            self.assertEqual(stats["kept_by_source"].get("general_en"), 3)

    def test_wanxiang_yaml_general_en_and_mixed_dict_compilation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wx_en = tmp / "en.dict.yaml"
            wx_en.write_text(
                "---\nname: wanxiang_english\n...\n"
                "observability\tobservability\t120\n"
                "short\tshort\t500\n"
                "ab\tab\t500\n"
                "multi word\tmulti word\t500\n",
                encoding="utf-8",
            )
            wx_mixed = tmp / "mixed.dict.yaml"
            wx_mixed.write_text(
                "---\nname: mixed\n...\n"
                "A股\tA'gǔ\n"
                "AB胶\tAB'jiāo\n"
                "鄂C\tè'C\n"
                "川A\tchuān'A\n",
                encoding="utf-8",
            )
            out_bin = tmp / "wx_expanded.bin"
            stats = compile_binary_lexicon(
                output_bin=out_bin,
                cn_dicts=[],
                en_dicts=[],
                general_en_dicts=[wx_en],
                rime_mixed_tables=[wx_mixed],
                min_general_en_weight=5,
            )
            reader = LexiconBinaryReader(out_bin, verify_crc=True)
            self.assertEqual(reader.lookup_english("observability")[0].text, "observability")
            self.assertEqual(reader.lookup_english("ab"), [])
            self.assertEqual(stats["kept_by_source"].get("mixed"), 2)
            # `A股` -> `agu`, `AB胶` -> `abjn` must be present; license plates (`鄂C`, `川A`) filtered out.
            self.assertEqual([r.text for r in reader.lookup_mixed_cn_en("agu")], ["A股"])
            self.assertEqual([r.text for r in reader.lookup_mixed_cn_en("abjn")], ["AB胶"])
            self.assertEqual(reader.lookup_mixed_cn_en("eec"), [])
            self.assertEqual(reader.lookup_mixed_cn_en("ira"), [])

    def test_base_en_calibration_zi_tone_summing_and_blocklist(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wx_zi = tmp / "zi.dict.yaml"
            wx_zi.write_text(
                "---\nname: zi\n...\n"
                "啊\ta\t1000\n"
                "啊\tā\t2000\n"
                "啊\tá\t3000\n"
                "期\tqī\t900\n"
                "柒\tqī\t5000\n"
                "屏蔽词\tping bi ci\t5000\n",
                encoding="utf-8",
            )
            wx_base = tmp / "jichu.dict.yaml"
            wx_base.write_text(
                "---\nname: jichu\n...\n"
                "星期\txīng qī\t1500000\n"
                "日期\trì qī\t1000000\n",
                encoding="utf-8",
            )
            wx_en = tmp / "en.dict.yaml"
            wx_en.write_text(
                "---\nname: wanxiang_english\n...\n"
                "in\tin\t1433250\n"
                "In\tIn\t1433250\n"
                "IN\tIN\t1433250\n"
                "ii\tii\t20000\n"
                "Windows\tWindows\t6698\n"
                "zzq\tzzq\t2\n"
                "observability\tobservability\t120\n",
                encoding="utf-8",
            )
            blocklist = tmp / "blocklist.txt"
            blocklist.write_text(
                "# Block noisy 2-letter token and CN phrase\n"
                "en:ii\n"
                "cn:屏蔽词\n",
                encoding="utf-8",
            )
            out_bin = tmp / "wanxiang_only.bin"
            stats = compile_binary_lexicon(
                output_bin=out_bin,
                rime_dicts=[wx_zi, wx_base],
                base_en_dicts=[wx_en],
                cn_dicts=[],
                en_dicts=[],
                blocklist_path=blocklist,
            )
            reader = LexiconBinaryReader(out_bin, verify_crc=True)
            # Case-tie `in`/`In`/`IN` must resolve to lowercase `in` (not `IN`!) and weight capped <= 5000.
            in_rec = reader.lookup_english("in")[0]
            self.assertEqual(in_rec.text, "in")
            self.assertFalse(in_rec.flags & 1)
            # Strictly proper `Windows` stays capitalized; low-weight 3-char `zzq` and blocklisted `ii` excluded.
            self.assertEqual(reader.lookup_english("windows")[0].text, "Windows")
            self.assertEqual(reader.lookup_english("ii"), [])
            self.assertEqual(reader.lookup_english("zzq"), [])
            self.assertEqual(reader.lookup_english("observability")[0].text, "observability")
            # `zi.dict.yaml` sums tones for `啊` (6000) and blends in-word frequency from `jichu.dict.yaml`
            # so bound/classifier chars like `期` (2.5M in-word) outrank rare standalone chars like `柒`.
            self.assertEqual(reader.lookup_chinese("aa")[0].text, "啊")
            qi_texts = [r.text for r in reader.lookup_chinese("qi")]
            self.assertEqual(qi_texts[:2], ["期", "柒"])
            self.assertEqual(stats["kept_by_source"].get("zi"), 3)


if __name__ == "__main__":
    unittest.main()
