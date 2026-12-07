"""Tests for lexicon compiler filtering, CN tech supplement, real-pain curation, and DB hygiene."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import clean_adaptive_memory as hygiene
from mixed_ml.lexicon_compiler import (
    DEFAULT_CN_TECH_SUPPLEMENT_PATH,
    compile_lexicon,
    parse_chinese_tsv,
    parse_rime_en_dict_yaml,
)


class TestLexiconCompilerAndHygiene(unittest.TestCase):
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
            db_path = Path(tmpdir) / "lexicon.sqlite"
            stats = compile_lexicon(output_db=db_path)
            self.assertEqual(stats["cn_entries"], len(entries))
            # Atomic swap must leave no stray temp files or WAL/SHM sidecars.
            leftovers = [p.name for p in Path(tmpdir).iterdir() if p.name != "lexicon.sqlite"]
            self.assertEqual(leftovers, [])
            conn = sqlite3.connect(str(db_path))
            rows = dict(
                conn.execute("SELECT text, sp_code FROM cn_entries").fetchall()
            )
            conn.close()
            self.assertEqual(rows["对端"], "dvdr")
            self.assertEqual(rows["流控"], "lqks")
            self.assertEqual(rows["子代理"], "ziddli")
            self.assertEqual(rows["灰测"], "hvce")
            self.assertEqual(rows["隧道池"], "svdcii")
            self.assertEqual(rows["工作树"], "gszouu")

            # Recompiling over an existing DB preserves user_freq cleanly via temp file + atomic replace.
            conn2 = sqlite3.connect(str(db_path))
            conn2.execute("INSERT INTO user_freq VALUES ('dujnjk', '独角鲸', 3, 1700000000)")
            conn2.commit()
            conn2.close()
            stats2 = compile_lexicon(output_db=db_path, preserve_user_data=True)
            self.assertEqual(stats2["preserved_user_freq"], 1)
            leftovers2 = [p.name for p in Path(tmpdir).iterdir() if p.name != "lexicon.sqlite"]
            self.assertEqual(leftovers2, [])

    def test_clean_adaptive_memory_is_safe_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "lexicon.sqlite"
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE user_freq (
                    raw_code TEXT NOT NULL,
                    selected_text TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 1,
                    last_used_ts INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (raw_code, selected_text)
                );
                CREATE TABLE user_context_margin (
                    app_scope TEXT NOT NULL,
                    prev_token TEXT NOT NULL,
                    raw_code TEXT NOT NULL,
                    text TEXT NOT NULL,
                    margin REAL NOT NULL,
                    count INTEGER NOT NULL,
                    last_used_ts INTEGER NOT NULL,
                    PRIMARY KEY (app_scope, prev_token, raw_code, text)
                );
                INSERT INTO user_freq VALUES ('ziddli', '子代理', 5, 1000);
                -- Mismatched negative feedback rows (should be deleted)
                INSERT INTO user_context_margin VALUES ('balanced', '', 'xpyi', '协议是先', -0.9, 0, 1000);
                INSERT INTO user_context_margin VALUES ('balanced', '', 'de', '的使用', -0.45, 0, 1000);
                INSERT INTO user_context_margin VALUES ('balanced', '', 'ceuide', '测试的 UI', -0.45, 0, 1000);
                -- Valid negative feedback row (must stay)
                INSERT INTO user_context_margin VALUES ('balanced', '', 'vihu', '直呼', -0.45, 0, 1000);
                -- Runaway short unconditioned rows (must be deleted)
                INSERT INTO user_context_margin VALUES ('balanced', '', 'd', '的', 6.0, 14, 1000);
                INSERT INTO user_context_margin VALUES ('balanced', '', 'ba', '把', 6.0, 10, 1000);
                -- Bounded short / bigram / multi-char rows (must stay)
                INSERT INTO user_context_margin VALUES ('balanced', '', 'ba', '吧', 1.0, 1, 1000);
                INSERT INTO user_context_margin VALUES ('balanced', '决定', 'ba', '把', 3.0, 3, 1000);
                INSERT INTO user_context_margin VALUES ('balanced', '', 'ziddli', '子代理', 6.0, 6, 1000);
                """
            )
            conn.close()

            # Dry run makes no backup and no deletions
            rc = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            plan = hygiene.inspect_cleanup(rc)
            rc.close()
            self.assertEqual(len(plan.mismatched_negative_keys), 3)
            self.assertEqual(len(plan.runaway_short_keys), 2)

            # First apply creates backup and deletes only the 5 polluted rows
            _, deleted1, bak1 = hygiene.apply_cleanup(db_path)
            self.assertEqual(deleted1, 5)
            self.assertIsNotNone(bak1)
            self.assertTrue(bak1.exists())

            # Second apply is idempotent (0 deletions, no redundant backup)
            _, deleted2, bak2 = hygiene.apply_cleanup(db_path)
            self.assertEqual(deleted2, 0)
            self.assertIsNone(bak2)

            verify_conn = sqlite3.connect(str(db_path))
            remaining = {
                (r[0], r[1], r[2], r[3])
                for r in verify_conn.execute(
                    "SELECT app_scope, prev_token, raw_code, text FROM user_context_margin"
                ).fetchall()
            }
            freq_count = verify_conn.execute("SELECT COUNT(*) FROM user_freq").fetchone()[0]
            verify_conn.close()

            self.assertEqual(freq_count, 1)
            self.assertEqual(
                remaining,
                {
                    ("balanced", "", "vihu", "直呼"),
                    ("balanced", "", "ba", "吧"),
                    ("balanced", "决定", "ba", "把"),
                    ("balanced", "", "ziddli", "子代理"),
                },
            )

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


if __name__ == "__main__":
    unittest.main()
