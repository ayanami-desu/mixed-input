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

    def test_rime_gram_calibration_and_explicit_weight_protection(self) -> None:
        from mixed_ml.rime_gram import RimeGramReader, rime_encode

        # Compact encoding sanity check for ASCII and CJK scalars.
        self.assertEqual(rime_encode("a$"), b"a$")
        self.assertEqual(len(rime_encode("独角鲸")), 6)

        live_gram = Path.home() / "Library" / "Application Support" / "MixedInput" / "zh-hans-t-essay-bgw-compact.gram"
        if not live_gram.exists():
            return

        reader = RimeGramReader(live_gram)
        # Curated ext word present in .gram (`设计稿`) must be boosted far above zero-evidence tencent junk (`缩阴药`).
        w_design = reader.calibrate_flat_weight("设计稿", is_unannotated=False)
        w_narwhal = reader.calibrate_flat_weight("独角鲸", is_unannotated=False)
        w_junk = reader.calibrate_flat_weight("缩阴药", is_unannotated=True)
        self.assertGreater(w_design, 1000)
        self.assertGreater(w_narwhal, 150)
        self.assertEqual(w_junk, 10)

        # Compiler must calibrate flat-weight dicts and never let unannotated flat entries overwrite explicit base weights.
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            char_dict = tmp / "8105.dict.yaml"
            char_dict.write_text(
                "---\nname: 8105\n...\n"
                "缩\tsuo\t10000\n阴\tyin\t10000\n药\tyao\t10000\n"
                "设\tshe\t10000\n计\tji\t10000\n稿\tgao\t10000\n"
                "稀\txi\t10000\n有\tyou\t10000\n词\tci\t10000\n",
                encoding="utf-8",
            )
            base_dict = tmp / "base.dict.yaml"
            base_dict.write_text(
                "---\nname: base\n...\n"
                "稀有词\txi you ci\t15\n",
                encoding="utf-8",
            )
            unannotated = tmp / "tencent.dict.yaml"
            unannotated.write_text(
                "---\nname: tencent\n...\n"
                "缩阴药\t100\n"
                "稀有词\t100\n"
                "设计稿\t100\n",
                encoding="utf-8",
            )
            db_path = tmp / "lexicon.sqlite"
            stats = compile_lexicon(
                output_db=db_path,
                rime_dicts=[char_dict, base_dict],
                rime_unannotated_dicts=[unannotated],
                cn_dicts=[],
                gram_path=live_gram,
            )
            self.assertGreaterEqual(stats["cn_calibrated_unannotated"], 2)
            conn = sqlite3.connect(str(db_path))
            weights = dict(conn.execute("SELECT text, weight FROM cn_entries").fetchall())
            conn.close()
            self.assertEqual(weights["稀有词"], 15, "Explicit base weight must not be overwritten by flat tencent entry")
            self.assertEqual(weights["缩阴药"], 10, "Zero-evidence tencent entry must be demoted to 10")
            self.assertGreater(weights["设计稿"], 100, "Gram-backed entry should be calibrated above default 100")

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

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_db = tmp / "live.sqlite"
            conn = sqlite3.connect(str(src_db))
            conn.execute("CREATE TABLE cn_entries (text TEXT, weight INT)")
            conn.execute("CREATE TABLE user_freq (text TEXT, count INT)")
            conn.execute("CREATE TABLE user_context_margin (k TEXT, v REAL)")
            conn.execute("INSERT INTO cn_entries VALUES ('界面', 5000)")
            conn.execute("INSERT INTO user_freq VALUES ('界面', 99)")
            conn.execute("INSERT INTO user_context_margin VALUES ('k', 1.5)")
            conn.commit()
            conn.close()

            cold_db = mod.make_cold_start_db(src_db, tmp / "cold.sqlite")
            conn = sqlite3.connect(str(cold_db))
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM cn_entries").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM user_freq").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM user_context_margin").fetchone()[0], 0)
            conn.close()

    def test_train_lattice_weights_respects_fixed_offset_and_val_selection(self) -> None:
        from mixed_ml.train_lattice_weights import (
            DEFAULT_WEIGHTS,
            LatticeCandidate,
            LatticeQuery,
            evaluate,
            train_structured_perceptron,
        )

        # Gold relies on fixed_offset (+5.0) while negative has stronger raw feature[2] (multi_char_length_bonus).
        gold_feats = [0.0] * len(DEFAULT_WEIGHTS)
        gold_feats[1] = 2.0  # segment_penalty
        gold_feats[2] = 0.0  # multi_char_length_bonus
        neg_feats = [0.0] * len(DEFAULT_WEIGHTS)
        neg_feats[1] = 1.0
        neg_feats[2] = 2.0

        q = LatticeQuery(
            query_id="q1",
            candidates=[
                LatticeCandidate(features=gold_feats, is_gold=True, is_cn_hijack=False, fixed_offset=5.0),
                LatticeCandidate(features=neg_feats, is_gold=False, is_cn_hijack=False, fixed_offset=0.0),
            ],
        )
        # With DEFAULT_WEIGHTS: gold = 2*(-2.2) + 5.0 = +0.6; neg = 1*(-2.2) + 2*(1.4) = +0.6 (tie/borderline)
        # Training with perceptron + val_queries must separate gold cleanly above negative.
        trained = train_structured_perceptron(
            queries=[q],
            prior=DEFAULT_WEIGHTS,
            epochs=10,
            lr=0.05,
            val_queries=[q],
        )
        acc, fp = evaluate([q], trained)
        self.assertEqual(acc, 1.0)
        self.assertEqual(fp, 0)


if __name__ == "__main__":
    unittest.main()
