"""Tests for lexicon compiler filtering, CN tech supplement, real-pain curation, and DB hygiene."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from mixed_ml.lexicon_binary import LexiconBinaryReader
from mixed_ml.lexicon_compiler import (
    DEFAULT_CN_TECH_SUPPLEMENT_PATH,
    compile_binary_lexicon,
    parse_chinese_tsv,
    parse_rime_dict_yaml,
    parse_rime_en_dict_yaml,
    strip_pinyin_tones,
)


class TestLexiconCompilerAndHygiene(unittest.TestCase):
    def test_strip_pinyin_tones_and_tone_marked_dict_parsing(self) -> None:
        self.assertEqual(strip_pinyin_tones("ā"), "a")
        self.assertEqual(strip_pinyin_tones("zhǎng"), "zhang")
        self.assertEqual(strip_pinyin_tones("lǜ"), "lv")
        self.assertEqual(strip_pinyin_tones("nǚ"), "nv")
        self.assertEqual(strip_pinyin_tones("jūn"), "jun")
        self.assertEqual(strip_pinyin_tones("ni"), "ni")
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "jichu.dict.yaml"
            p.write_text("---\nname: jichu\n...\n绿色\tlǜ sè\t1200\n长大\tzhǎng dà\t800\n", encoding="utf-8")
            rows = list(parse_rime_dict_yaml(p))
            self.assertEqual(rows, [("绿色", ["lv", "se"], 1200), ("长大", ["zhang", "da"], 800)])

    def test_filters_verbose_multiword_acronym_expansions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            en_yaml = tmp / "en_ext.dict.yaml"
            en_yaml.write_text(
                "\n".join(
                    [
                        "---",
                        "name: en_ext",
                        "...",
                        "IP\tip\t10000",
                        "internet protocol\tip\t5000",
                        "Domain Name System\tdns\t5000",
                        "Hong Kong\thk\t5000",
                        "Secure Shell\tssh\t5000",
                        "Central Processing Unit\tcpu\t5000",
                        "Graphics Processing Unit\tgpu\t5000",
                        "Request for Comments\trfc\t5000",
                        "International Organization for Standardization\tiso\t5000",
                        "OS X\tosx\t999",
                        "GTA Ⅴ\tgta5\t5000",
                        "JavaScript\tjs\t5000",
                    ]
                ),
                encoding="utf-8",
            )
            parsed = list(parse_rime_en_dict_yaml(en_yaml))
            pairs = {(lk, can) for lk, can, _, _ in parsed}

            self.assertIn(("ip", "IP"), pairs)
            self.assertIn(("osx", "OS X"), pairs)
            self.assertIn(("gta5", "GTA Ⅴ"), pairs)
            self.assertIn(("js", "JavaScript"), pairs)

            for bad_key, bad_can in [
                ("ip", "internet protocol"),
                ("dns", "Domain Name System"),
                ("hk", "Hong Kong"),
                ("ssh", "Secure Shell"),
                ("cpu", "Central Processing Unit"),
                ("gpu", "Graphics Processing Unit"),
                ("rfc", "Request for Comments"),
                ("iso", "International Organization for Standardization"),
            ]:
                self.assertNotIn((bad_key, bad_can), pairs)

    def test_cn_tech_supplement_default_loading_and_calibration(self) -> None:
        self.assertTrue(DEFAULT_CN_TECH_SUPPLEMENT_PATH.exists())
        entries = list(parse_chinese_tsv(DEFAULT_CN_TECH_SUPPLEMENT_PATH))
        by_text = {text: (syllables, weight) for text, syllables, weight in entries}
        for term in [
            "对端",
            "流控",
            "子代理",
            "灰测",
            "隧道池",
            "工作树",
            "合入",
            "运维",
            "移除",
            "入站",
            "出站",
            "私钥",
            "延时",
            "重试",
            "选字",
            "带宽",
            "触发",
            "并发",
            "重载",
            "词频",
            "知乎",
        ]:
            self.assertIn(term, by_text)

        # Everyday high-frequency words must not be hijacked unconditionally.
        self.assertLess(by_text["移除"][1], 215795)
        self.assertLess(by_text["带宽"][1], 500512)
        self.assertLess(by_text["延时"][1], 244215)
        self.assertLess(by_text["触发"][1], 500276)

        with tempfile.TemporaryDirectory() as tmpdir:
            bin_path = Path(tmpdir) / "lexicon.bin"
            stats = compile_binary_lexicon(output_bin=bin_path)
            self.assertEqual(stats["cn_entries"], len(entries))
            # Atomic swap must leave no stray temp files.
            leftovers = [p.name for p in Path(tmpdir).iterdir() if p.name != "lexicon.bin"]
            self.assertEqual(leftovers, [])
            reader = LexiconBinaryReader(bin_path)
            rows = {rec.text: sp_code for sp_code, rec in reader.iter_cn_entries()}
            self.assertEqual(rows["对端"], "dvdr")
            self.assertEqual(rows["流控"], "lqks")
            self.assertEqual(rows["子代理"], "ziddli")
            self.assertEqual(rows["灰测"], "hvce")
            self.assertEqual(rows["隧道池"], "svdcii")
            self.assertEqual(rows["工作树"], "gszouu")

    def test_real_pain_benchmark_valid_and_sanitized(self) -> None:
        pain_path = ROOT / "data" / "benchmark_real_pain.jsonl"
        lines = [line.strip() for line in pain_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(lines), 40)
        seen_ids = set()
        for line in lines:
            obj = json.loads(line)
            cid = obj["id"]
            self.assertNotIn(cid, seen_ids)
            seen_ids.add(cid)
            self.assertTrue(obj["raw_code"])
            self.assertTrue(obj["expected"])
            combined = f"{obj.get('context', '')} {obj['raw_code']} {obj['expected']}".lower()
            for banned in ("ipv4", "ipv6", "v1", "v2"):
                self.assertNotIn(banned, combined)

    def test_export_local_replay_cleaning_dedupe_and_cold_start(self) -> None:
        import importlib.util

        script_path = ROOT.parent / "scripts" / "export_local_replay.py"
        spec = importlib.util.spec_from_file_location("export_local_replay", script_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        events = [
            {"timestamp": 100.0, "type": "punctuation_flip", "raw_code": ",", "chosen_text": "，"},
            {"timestamp": 101.0, "type": "non_top1_select", "raw_code": "dvl", "chosen_text": "对了", "preceding_tail": "嗯", "app_prior": "balanced"},
            {"timestamp": 102.0, "type": "non_top1_select", "raw_code": "dvl", "chosen_text": "对了", "preceding_tail": "嗯", "app_prior": "balanced"},
            {"timestamp": 103.0, "type": "multi_step_compose", "raw_code": "v1bjbf", "chosen_text": "V1 版本", "preceding_tail": "", "app_prior": "englishHeavy"},
            {"timestamp": 104.0, "type": "backspace_retype", "raw_code": "jijm", "chosen_text": "界面", "preceding_tail": "编辑", "app_prior": "balanced"},
        ]
        rows, stats = mod.build_replay_cases(events, dedupe=True)
        self.assertEqual(len(rows), 3)
        self.assertEqual(stats["deduped"], 1)
        self.assertEqual([r["category"] for r in rows], ["partial_initial", "mixed_cn_en", "backspace_retype"])
        self.assertEqual(rows[0]["occurrences"], 2)
        self.assertEqual(mod.DEFAULT_LEXICON_BIN.name, "lexicon.bin")


if __name__ == "__main__":
    unittest.main()
