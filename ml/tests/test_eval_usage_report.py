import json
import tempfile
import unittest
from pathlib import Path

from mixed_ml.eval.cli import main as eval_main
from mixed_ml.eval.usage_report import (
    load_friction_summary,
    load_usage_daily,
    render_usage_markdown,
    summarize_usage,
    wilson_ci,
)


def _usage_row(**overrides):
    base = {
        "schema_version": 1,
        "date": "2026-12-20",
        "engine_build_hash": "eng_abc123",
        "model_manifest_hash": "mod_deadbeef01",
        "app_prior": "balanced",
        "commits": 100,
        "committed_chars": 400,
        "rank_1_commits": 80,
        "rank_2_to_7_commits": 15,
        "rank_paged_commits": 5,
        "prefix_commits": 10,
        "post_commit_backspace_5s": 4,
        "page_flips": 8,
        "forgets": 1,
    }
    base.update(overrides)
    return base


class WilsonCITests(unittest.TestCase):
    def test_zero_total_returns_none(self):
        self.assertIsNone(wilson_ci(0, 0))
        self.assertIsNone(wilson_ci(5, -1))

    def test_bounds_are_valid_and_contain_estimate(self):
        lo, hi = wilson_ci(20, 100)
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 1.0)
        self.assertLess(lo, 0.20)
        self.assertGreater(hi, 0.20)

        lo0, hi0 = wilson_ci(0, 100)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.0)
        self.assertLess(hi0, 0.05)

        lo1, hi1 = wilson_ci(100, 100)
        self.assertGreater(lo1, 0.95)
        self.assertLessEqual(hi1, 1.0)


class UsageDailyLoaderTests(unittest.TestCase):
    def test_missing_file_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = load_usage_daily(Path(tmp) / "missing.jsonl")
            self.assertEqual(res.rows, [])
            self.assertEqual(res.skipped_lines, 0)
            self.assertEqual(res.raw_rows, 0)

    def test_merges_append_only_deltas_and_skips_malformed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "usage_daily.jsonl"
            lines = [
                json.dumps(_usage_row(commits=10, committed_chars=40, rank_1_commits=8, rank_2_to_7_commits=2, rank_paged_commits=0)),
                "",
                "{not json",
                json.dumps(["a", "list"]),
                json.dumps(_usage_row(schema_version=99)),  # unsupported schema
                json.dumps(_usage_row(commits=-3)),  # negative counter
                json.dumps(_usage_row(commits=True)),  # bool masquerading as int
                json.dumps({k: v for k, v in _usage_row().items() if k != "app_prior"}),  # missing key
                json.dumps(_usage_row(commits=15, committed_chars=60, rank_1_commits=12, rank_2_to_7_commits=1, rank_paged_commits=2)),
                json.dumps(_usage_row(app_prior="englishHeavy", commits=5, committed_chars=25, rank_1_commits=5, rank_2_to_7_commits=0, rank_paged_commits=0, prefix_commits=0, post_commit_backspace_5s=0, page_flips=0, forgets=0)),
            ]
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            res = load_usage_daily(path)
            self.assertEqual(res.raw_rows, 3)
            self.assertEqual(res.skipped_lines, 6)
            self.assertEqual(len(res.rows), 2)

            balanced = next(r for r in res.rows if r["app_prior"] == "balanced")
            self.assertEqual(balanced["commits"], 25)
            self.assertEqual(balanced["committed_chars"], 100)
            self.assertEqual(balanced["rank_1_commits"], 20)
            self.assertEqual(balanced["rank_2_to_7_commits"], 3)
            self.assertEqual(balanced["rank_paged_commits"], 2)
            self.assertEqual(balanced["page_flips"], 16)
            self.assertEqual(balanced["forgets"], 2)


class UsageSummarizeAndRenderTests(unittest.TestCase):
    def test_groups_by_version_filters_dates_and_computes_metrics(self):
        rows = [
            _usage_row(date="2026-12-10", engine_build_hash="eng_v1", model_manifest_hash="mod_v1", app_prior="balanced"),
            _usage_row(
                date="2026-12-11",
                engine_build_hash="eng_v1",
                model_manifest_hash="mod_v1",
                app_prior="englishHeavy",
                commits=50,
                committed_chars=200,
                rank_1_commits=45,
                rank_2_to_7_commits=4,
                rank_paged_commits=1,
                prefix_commits=2,
                post_commit_backspace_5s=1,
                page_flips=2,
                forgets=0,
            ),
            _usage_row(date="2026-12-20", engine_build_hash="eng_v2", model_manifest_hash="mod_v2", app_prior="balanced"),
        ]
        summary = summarize_usage(rows, since_date="2026-12-10", until_date="2026-12-15")
        self.assertEqual(summary["total_rows"], 2)
        self.assertEqual(len(summary["groups"]), 1)

        g = summary["groups"][0]
        self.assertEqual(g["engine_build_hash"], "eng_v1")
        self.assertEqual(g["commits"], 150)
        self.assertEqual(g["committed_chars"], 600)
        # non_top1 = (15+4) + (5+1) = 25 / 150
        self.assertAlmostEqual(g["non_top1_rate"], 25 / 150, places=5)
        self.assertIsNotNone(g["non_top1_ci95"])
        # post_commit_edit = (4+1) / 150
        self.assertAlmostEqual(g["post_commit_edit_rate"], 5 / 150, places=5)
        # paged = (5+1) / 150
        self.assertAlmostEqual(g["paged_rate"], 6 / 150, places=5)
        # real_ea_approx = 100 * (19 + 6 + 10 + 12 + 5) / 600 = 100 * 52 / 600
        self.assertAlmostEqual(g["real_ea_per_100c_approx"], 100.0 * 52 / 600, places=3)
        self.assertEqual(set(g["by_app_prior"].keys()), {"balanced", "englishHeavy"})

        md = render_usage_markdown(summary)
        self.assertIn("Real Usage Report", md)
        self.assertIn("eng_v1", md)
        self.assertIn("englishHeavy", md)
        self.assertNotIn("eng_v2", md)

    def test_zero_denominator_safety(self):
        rows = [
            _usage_row(
                commits=0,
                committed_chars=0,
                rank_1_commits=0,
                rank_2_to_7_commits=0,
                rank_paged_commits=0,
                prefix_commits=0,
                post_commit_backspace_5s=0,
                page_flips=0,
                forgets=0,
            )
        ]
        summary = summarize_usage(rows)
        g = summary["groups"][0]
        self.assertIsNone(g["non_top1_rate"])
        self.assertIsNone(g["non_top1_ci95"])
        self.assertIsNone(g["post_commit_edit_rate"])
        self.assertIsNone(g["post_commit_edit_ci95"])
        self.assertIsNone(g["paged_rate"])
        self.assertIsNone(g["real_ea_per_100c_approx"])
        md = render_usage_markdown(summary)
        self.assertIn("N/A", md)

    def test_friction_summary_tolerates_legacy_punctuation_flip_and_omits_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "friction_log.jsonl"
            lines = [
                json.dumps({"type": "punctuation_flip", "timestamp": 1796554646, "raw_code": "SECRET_RAW", "chosen_text": "SECRET_TXT"}),
                json.dumps({"type": "non_top1_select", "timestamp": "2026-12-18T12:00:00Z", "raw_code": "ABC"}),
                json.dumps({"type": "future_event_v9", "timestamp": "1797742723"}),
                json.dumps({}),
                "{corrupt",
            ]
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            f_sum = load_friction_summary(path)
            self.assertTrue(f_sum["exists"])
            self.assertEqual(f_sum["total_events"], 4)
            self.assertEqual(f_sum["skipped_lines"], 1)
            self.assertEqual(
                f_sum["counts_by_type"],
                {"future_event_v9": 1, "non_top1_select": 1, "punctuation_flip": 1, "unknown": 1},
            )
            self.assertIsNotNone(f_sum["date_min"])
            self.assertIsNotNone(f_sum["date_max"])
            self.assertLessEqual(f_sum["date_min"], f_sum["date_max"])

            usage_sum = summarize_usage([], friction_summary=f_sum)
            md = render_usage_markdown(usage_sum)
            self.assertIn("punctuation_flip", md)
            self.assertIn("future_event_v9", md)
            self.assertNotIn("SECRET_RAW", md)
            self.assertNotIn("SECRET_TXT", md)

    def test_cli_usage_only_writes_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            usage_path = root / "usage_daily.jsonl"
            friction_path = root / "friction_log.jsonl"
            out_md = root / "report.md"
            out_json = root / "report.json"

            usage_path.write_text(json.dumps(_usage_row()) + "\n", encoding="utf-8")
            friction_path.write_text(json.dumps({"type": "punctuation_flip", "timestamp": 1796554646}) + "\n", encoding="utf-8")

            rc = eval_main([
                "--usage-only",
                "--usage-daily", str(usage_path),
                "--friction-log", str(friction_path),
                "--output", str(out_md),
                "--json-output", str(out_json),
            ])
            self.assertEqual(rc, 0)
            self.assertIn("punctuation_flip", out_md.read_text(encoding="utf-8"))
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["overall"]["commits"], 100)
            self.assertEqual(data["friction"]["counts_by_type"]["punctuation_flip"], 1)


if __name__ == "__main__":
    unittest.main()
