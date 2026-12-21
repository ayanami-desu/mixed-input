import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mixed_ml.eval.cli import main as eval_main, parse_args
from mixed_ml.eval.runner import ReplayRunResult


def _fake_replay_result(doc_id: str = "d1", extra_actions: int = 0) -> ReplayRunResult:
    return ReplayRunResult(
        rows=[
            {
                "doc_id": doc_id,
                "clause_index": 0,
                "slice": "tech",
                "category": "mixed",
                "expected": "测试一下",
                "target_chars": 4,
                "extra_actions": extra_actions,
                "outcome": "one_shot_top1",
                "cn_target": False,
                "cn_hijack_fp": False,
                "normalization_fixes": 0,
                "initial_top1_exact": True,
                "initial_first_page": ["测试一下"],
                "decodes": 1,
                "decode_ms": 10.0,
            }
        ],
        wall_seconds=0.5,
        workers=1,
        diagnostics=None,
        policy={"page_size": 7, "max_pages": 3},
    )


class EvalCLITests(unittest.TestCase):
    def test_help_includes_milestone_and_diagnostics_flags(self):
        buf = io.StringIO()
        with self.assertRaises(SystemExit) as ctx, redirect_stdout(buf):
            parse_args(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_text = buf.getvalue()
        for flag in (
            "--holdout",
            "--baseline-report",
            "--allow-self-baseline",
            "--run-perf",
            "--rime-results",
            "--run-rime",
            "--rime-bin",
            "--rime-schema",
            "--rime-shared-dir",
            "--rime-user-dir",
            "--retire",
            "--unsealed",
            "--with-diagnostics",
            "--skip-diagnostics",
            "--usage-only",
        ):
            self.assertIn(flag, help_text)

    def test_milestone_requires_holdout_or_dataset(self):
        err = io.StringIO()
        with redirect_stderr(err):
            rc = eval_main(["--profile", "milestone"])
        self.assertEqual(rc, 2)
        self.assertIn("--holdout", err.getvalue())

    def test_milestone_dispatch_passes_args_and_defaults_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout = root / "holdout.jsonl"
            holdout.write_text('{"doc_id":"d1","clauses":[{"expected":"a","raw_code":"aa"}]}\n', encoding="utf-8")
            base_report = root / "base.json"
            base_report.write_text("{}", encoding="utf-8")
            archive = root / "archive.jsonl"
            rime = root / "rime.json"
            rime.write_text("{}", encoding="utf-8")

            captured = {}

            def _fake_run_milestone_cli(args):
                captured["args"] = args
                return 0

            with patch("mixed_ml.eval.cli.run_milestone_cli", side_effect=_fake_run_milestone_cli):
                rc = eval_main([
                    "--profile", "milestone",
                    "--holdout", str(holdout),
                    "--baseline-report", str(base_report),
                    "--run-perf",
                    "--perf-runs", "3",
                    "--rime-results", str(rime),
                    "--retire",
                    "--archive-path", str(archive),
                    "--unsealed",
                ])

            self.assertEqual(rc, 0)
            args = captured["args"]
            self.assertEqual(args.holdout, holdout)
            self.assertEqual(args.baseline_report, base_report)
            self.assertEqual(args.workers, 2)
            self.assertTrue(args.run_perf)
            self.assertEqual(args.perf_runs, 3)
            self.assertEqual(args.rime_results, rime)
            self.assertTrue(args.retire)
            self.assertEqual(args.archive_path, archive)
            self.assertTrue(args.unsealed)

    def test_milestone_explicit_workers_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            holdout = Path(tmp) / "holdout.jsonl"
            holdout.write_text('{"doc_id":"d1","clauses":[{"expected":"a","raw_code":"aa"}]}\n', encoding="utf-8")
            captured = {}
            with patch("mixed_ml.eval.cli.run_milestone_cli", side_effect=lambda a: captured.setdefault("w", a.workers) and 0):
                rc = eval_main(["--profile", "milestone", "--holdout", str(holdout), "--workers", "1"])
            self.assertEqual(rc, 0)
            self.assertEqual(captured["w"], 1)

    def test_usage_only_dispatch_works_without_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            usage = root / "usage_daily.jsonl"
            friction = root / "friction_log.jsonl"
            out_json = root / "usage.json"
            usage.write_text(
                json.dumps({
                    "schema_version": 1,
                    "date": "2026-12-20",
                    "engine_build_hash": "e1",
                    "model_manifest_hash": "m1",
                    "app_prior": "balanced",
                    "commits": 10,
                    "committed_chars": 40,
                    "rank_1_commits": 9,
                    "rank_2_to_7_commits": 1,
                    "rank_paged_commits": 0,
                    "prefix_commits": 0,
                    "post_commit_backspace_5s": 0,
                    "page_flips": 0,
                    "forgets": 0,
                }) + "\n",
                encoding="utf-8",
            )
            friction.write_text('{"type":"punctuation_flip","timestamp":1796554646}\n', encoding="utf-8")

            out = io.StringIO()
            with redirect_stdout(out):
                rc = eval_main([
                    "--usage-only",
                    "--usage-daily", str(usage),
                    "--friction-log", str(friction),
                    "--json-output", str(out_json),
                ])
            self.assertEqual(rc, 0)
            self.assertIn("Real Usage Report", out.getvalue())
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["overall"]["commits"], 10)
            self.assertEqual(data["friction"]["counts_by_type"]["punctuation_flip"], 1)

    def test_with_and_skip_diagnostics_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "dev.jsonl"
            ds.write_text('{"doc_id":"d1","clauses":[{"expected":"测试一下","raw_code":"ceuiyixx"}]}\n', encoding="utf-8")
            fake_stream = {
                "name": "streaming",
                "gated": False,
                "skipped": False,
                "workers": 1,
                "wall_seconds": 0.2,
                "total_cases": 1,
                "total_keystrokes": 8,
                "flicker_rate": 0.0,
                "harmful_flicker_rate": 0.0,
                "prefix_stability": 1.0,
                "even_to_odd_stability": 1.0,
                "candidate_monotonicity": 1.0,
                "keystroke_p50_ms": 5.0,
                "keystroke_p95_ms": 6.0,
                "keystroke_p99_ms": 7.0,
            }
            fake_fluency = {
                "name": "fluency",
                "gated": False,
                "skipped": True,
                "reason": "test",
            }
            out_with = root / "with.json"
            out_skip = root / "skip.json"
            fake_fp = {
                "profile": "dev",
                "git_commit": "0123456789",
                "git_dirty": False,
                "environment": {},
                "config": {"neural_enabled": False, "noise_mode": "filtered", "strict_assets": False, "workers": 1, "sealed": False},
                "assets_sha256": {},
                "dataset": {"path": str(ds), "sha256": "abc123"},
                "diagnostics": None,
            }

            with (
                patch("mixed_ml.eval.cli.run_replay", return_value=_fake_replay_result()),
                patch("mixed_ml.eval.cli.collect_fingerprint", return_value=fake_fp),
                patch("mixed_ml.eval.cli.run_streaming_diagnostic", return_value=fake_stream) as mock_stream,
                patch("mixed_ml.eval.cli.run_fluency_diagnostic", return_value=fake_fluency) as mock_fluency,
                redirect_stdout(io.StringIO()),
            ):
                rc1 = eval_main([
                    "--profile", "dev",
                    "--dataset", str(ds),
                    "--no-compare",
                    "--no-archive",
                    "--with-diagnostics",
                    "--json-output", str(out_with),
                ])
                self.assertEqual(rc1, 0)
                self.assertEqual(mock_stream.call_count, 1)
                self.assertEqual(mock_fluency.call_count, 1)
                rep1 = json.loads(out_with.read_text(encoding="utf-8"))
                self.assertEqual(rep1["diagnostics_slices"]["streaming"]["total_cases"], 1)

                # `--skip-diagnostics` overrides `--with-diagnostics`.
                rc2 = eval_main([
                    "--profile", "dev",
                    "--dataset", str(ds),
                    "--no-compare",
                    "--no-archive",
                    "--with-diagnostics",
                    "--skip-diagnostics",
                    "--json-output", str(out_skip),
                ])
                self.assertEqual(rc2, 0)
                self.assertEqual(mock_stream.call_count, 1)
                self.assertEqual(mock_fluency.call_count, 1)
                rep2 = json.loads(out_skip.read_text(encoding="utf-8"))
                self.assertIsNone(rep2["diagnostics_slices"])

    def test_milestone_dispatch_passes_rime_and_self_baseline_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout = root / "holdout.jsonl"
            holdout.write_text('{"doc_id":"d1","clauses":[{"expected":"a","raw_code":"aa"}]}\n', encoding="utf-8")
            base_report = root / "base.json"
            base_report.write_text("{}", encoding="utf-8")
            rime_bin = root / "rime_eval"
            shared_dir = root / "shared"
            user_dir = root / "user"

            captured = {}

            def _fake_run_milestone_cli(args):
                captured["args"] = args
                return 0

            with patch("mixed_ml.eval.cli.run_milestone_cli", side_effect=_fake_run_milestone_cli):
                rc = eval_main([
                    "--profile", "milestone",
                    "--holdout", str(holdout),
                    "--baseline-report", str(base_report),
                    "--allow-self-baseline",
                    "--run-rime",
                    "--rime-bin", str(rime_bin),
                    "--rime-schema", "custom_schema",
                    "--rime-shared-dir", str(shared_dir),
                    "--rime-user-dir", str(user_dir),
                    "--strict",
                ])

            self.assertEqual(rc, 0)
            args = captured["args"]
            self.assertTrue(args.allow_self_baseline)
            self.assertTrue(args.run_rime)
            self.assertEqual(args.rime_bin, rime_bin)
            self.assertEqual(args.rime_schema, "custom_schema")
            self.assertEqual(args.rime_shared_dir, shared_dir)
            self.assertEqual(args.rime_user_dir, user_dir)

    def test_dev_and_test_strict_fail_fast_when_baseline_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "ds.jsonl"
            ds.write_text('{"doc_id":"d1","clauses":[{"expected":"测试一下","raw_code":"ceuiyixx"}]}\n', encoding="utf-8")
            missing_base = root / "missing_dev_baseline.json"

            for profile in ("dev", "test"):
                err = io.StringIO()
                with (
                    patch("mixed_ml.eval.cli.run_replay") as mock_replay,
                    redirect_stderr(err),
                ):
                    rc = eval_main([
                        "--profile", profile,
                        "--dataset", str(ds),
                        "--baseline-path", str(missing_base),
                        "--no-archive",
                        "--strict",
                    ])
                self.assertEqual(rc, 2)
                mock_replay.assert_not_called()
                self.assertIn("--pin-baseline --no-compare", err.getvalue())
                self.assertIn(str(missing_base), err.getvalue())

    def test_dev_initial_pin_and_no_compare_and_nonstrict_allowed_without_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "dev.jsonl"
            ds.write_text('{"doc_id":"d1","clauses":[{"expected":"测试一下","raw_code":"ceuiyixx"}]}\n', encoding="utf-8")
            base_path = root / "dev_baseline.json"
            fake_rows = ReplayRunResult(
                rows=[
                    {
                        "doc_id": f"d{i}",
                        "clause_index": 0,
                        "slice": "cn_guard",
                        "category": "pure_chinese",
                        "expected": "测试一下",
                        "target_chars": 4,
                        "extra_actions": 0,
                        "outcome": "one_shot_top1",
                        "cn_target": True,
                        "cn_hijack_fp": False,
                        "normalization_fixes": 0,
                        "initial_top1_exact": True,
                        "initial_first_page": ["测试一下"],
                        "decodes": 1,
                        "decode_ms": 10.0,
                    }
                    for i in range(400)
                ],
                wall_seconds=0.5,
                workers=1,
                diagnostics=None,
                policy={"page_size": 7, "max_pages": 3},
            )
            fake_fp = {
                "profile": "dev",
                "git_commit": "0123456789",
                "git_dirty": False,
                "environment": {},
                "config": {"neural_enabled": False, "noise_mode": "filtered", "strict_assets": False, "workers": 1, "sealed": False},
                "assets_sha256": {},
                "dataset": {"path": str(ds), "sha256": "abc123"},
                "diagnostics": None,
            }

            with (
                patch("mixed_ml.eval.cli.run_replay", return_value=fake_rows),
                patch("mixed_ml.eval.cli.collect_fingerprint", return_value=fake_fp),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                # 1. Non-strict without baseline still works.
                rc_nonstrict = eval_main([
                    "--profile", "dev",
                    "--dataset", str(ds),
                    "--baseline-path", str(base_path),
                    "--no-archive",
                ])
                self.assertEqual(rc_nonstrict, 0)
                self.assertFalse(base_path.exists())

                # 2. Strict with --no-compare works.
                rc_nocompare = eval_main([
                    "--profile", "dev",
                    "--dataset", str(ds),
                    "--baseline-path", str(base_path),
                    "--no-compare",
                    "--no-archive",
                    "--strict",
                ])
                self.assertEqual(rc_nocompare, 0)

                # 3. Initial --pin-baseline --no-compare creates baseline.
                rc_pin = eval_main([
                    "--profile", "dev",
                    "--dataset", str(ds),
                    "--baseline-path", str(base_path),
                    "--pin-baseline",
                    "--no-compare",
                    "--no-archive",
                ])
                self.assertEqual(rc_pin, 0)
                self.assertTrue(base_path.is_file())

    def test_test_strict_fails_gate_when_compare_baseline_unmatched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "smoke.jsonl"
            ds.write_text('{"doc_id":"smoke_1","clauses":[{"expected":"测试一下","raw_code":"ceuiyixx"}]}\n', encoding="utf-8")
            unmatched_base = root / "other_baseline.json"
            unmatched_base.write_text(
                json.dumps({
                    "fingerprint": {"dataset": {"sha256": "different_sha"}},
                    "summary": {"ea_per_100c": 10.0},
                    "clauses": [{"doc_id": "other_doc", "target_chars": 4, "extra_actions": 0, "outcome": "one_shot_top1", "cn_target": False, "cn_hijack_fp": False}],
                }),
                encoding="utf-8",
            )
            out_json = root / "test_report.json"
            fake_fp = {
                "profile": "test",
                "git_commit": "0123456789",
                "git_dirty": False,
                "environment": {},
                "config": {"neural_enabled": False, "noise_mode": "filtered", "strict_assets": False, "workers": 1, "sealed": False},
                "assets_sha256": {},
                "dataset": {"path": str(ds), "sha256": "smoke_sha"},
                "diagnostics": None,
            }

            with (
                patch("mixed_ml.eval.cli.run_replay", return_value=_fake_replay_result(doc_id="smoke_1")),
                patch("mixed_ml.eval.cli.collect_fingerprint", return_value=fake_fp),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc = eval_main([
                    "--profile", "test",
                    "--dataset", str(ds),
                    "--compare", str(unmatched_base),
                    "--no-archive",
                    "--json-output", str(out_json),
                    "--strict",
                ])

            self.assertEqual(rc, 1)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertFalse(rep["passed"])
            names = [c["name"] for c in rep["checks"] if not c["passed"]]
            self.assertIn("Baseline Required", names)

    def test_build_holdout_subcommand_dispatches_to_holdout_builder(self):
        buf = io.StringIO()
        with self.assertRaises(SystemExit) as ctx, redirect_stdout(buf):
            eval_main(["build-holdout", "--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_text = buf.getvalue()
        for flag in (
            "--last-milestone-date",
            "--model-train-cutoff-date",
            "--extra-candidates",
            "--allow-partial-quotas",
            "--offline",
        ):
            self.assertIn(flag, help_text)


if __name__ == "__main__":
    unittest.main()
