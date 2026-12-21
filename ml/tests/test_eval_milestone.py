import argparse
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mixed_ml.eval.milestone import (
    add_milestone_arguments,
    render_milestone_markdown,
    retire_holdout_to_archive,
    run_milestone,
    run_milestone_cli,
    run_rime_anchor,
)
from mixed_ml.eval.runner import ReplayRunResult, RunnerConfig


def _write_holdout(path: Path, n_docs: int = 80) -> str:
    docs = []
    for i in range(n_docs):
        docs.append(
            {
                "doc_id": f"mh_{i:04d}",
                "domain": "tech" if i < n_docs // 2 else "community",
                "slice": "tech" if i < n_docs // 2 else "community",
                "source": "github_issue" if i < n_docs // 2 else "v2ex",
                "date": "2026-12-15",
                "app_prior": "code" if i < n_docs // 2 else "balanced",
                "preceding_context": "",
                "setup": {},
                "clauses": [
                    {
                        "expected": f"秘密测试句子{i}",
                        "segments": ["秘密", "测试", f"句子{i}"],
                        "raw_code": f"mimiceuijuzi{i}",
                        "accept": [],
                        "category": "pure_chinese",
                    }
                ],
            }
        )
    payload = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs)
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _fake_rows(n_docs: int, *, extra_actions: int, outcome: str):
    return [
        {
            "doc_id": f"mh_{i:04d}",
            "clause_index": 0,
            "slice": "tech" if i < n_docs // 2 else "community",
            "category": "pure_chinese",
            "expected": f"秘密测试句子{i}",
            "target_chars": 6,
            "extra_actions": extra_actions,
            "outcome": outcome,
            "cn_target": True,
            "cn_hijack_fp": False,
            "normalization_fixes": 0,
            "initial_top1_exact": outcome == "one_shot_top1",
            "initial_first_page": [f"秘密测试句子{i}"],
            "decodes": 1,
            "decode_ms": 10.0,
        }
        for i in range(n_docs)
    ]


def _fake_fp(commit: str):
    def _fn(cfg, dataset_path, *, profile, diagnostics=None):
        sha = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
        return {
            "profile": profile,
            "git_commit": commit,
            "git_dirty": False,
            "environment": {"hardware_model": "Mac", "macos_version": "26.0", "python_version": "3.13"},
            "config": {"neural_enabled": True, "noise_mode": "filtered", "strict_assets": True, "workers": 1, "sealed": True},
            "assets_sha256": {"lexicon_bin": "lexhash"},
            "dataset": {"path": str(dataset_path), "sha256": sha},
            "diagnostics": diagnostics,
        }

    return _fn


class MilestoneOrchestratorTests(unittest.TestCase):
    def test_paired_replay_with_perf_usage_rime_and_retirement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout = root / "holdout.jsonl"
            ho_sha = _write_holdout(holdout, n_docs=400)
            access_log = root / "holdout_access.jsonl"
            archive = root / "archive.jsonl"
            # Pre-seed one duplicate doc_id in archive to verify dedup on retirement.
            archive.write_text(json.dumps({"doc_id": "mh_0000", "clauses": []}) + "\n", encoding="utf-8")

            base_cfg = RunnerConfig(
                bench_bin=root / "base_bench",
                lexicon_bin=root / "base_lex",
                scheme=root / "scheme.json",
                models_dir=None,
            )
            cand_cfg = RunnerConfig(
                bench_bin=root / "cand_bench",
                lexicon_bin=root / "cand_lex",
                scheme=root / "scheme.json",
                models_dir=None,
            )

            seen_bins = []

            def _fake_replay(ds_path, cfg):
                self.assertEqual(ds_path, holdout)
                self.assertTrue(cfg.sealed)
                seen_bins.append(cfg.bench_bin.name)
                if cfg.bench_bin.name == "base_bench":
                    return ReplayRunResult(_fake_rows(400, extra_actions=2, outcome="prefix_steps"), 5.0, 1, None, {"page_size": 7})
                return ReplayRunResult(_fake_rows(400, extra_actions=0, outcome="one_shot_top1"), 4.5, 1, None, {"page_size": 7})

            def _fp(cfg, ds_path, *, profile, diagnostics=None):
                commit = "base00000000" if cfg.bench_bin.name == "base_bench" else "cand11111111"
                return _fake_fp(commit)(cfg, ds_path, profile=profile, diagnostics=diagnostics)

            perf_base = {
                "runs_completed": 5,
                "forced": False,
                "preconditions": {"ok": True, "checks": [], "reasons": []},
                "distributions": {
                    "candidate_paint_p50_ms": {"median": 10.0, "iqr": 0.4, "q25": 9.8, "q75": 10.2, "min": 9.5, "max": 10.5}
                },
            }
            perf_cur = {
                "runs_completed": 5,
                "forced": False,
                "preconditions": {"ok": True, "checks": [], "reasons": []},
                "distributions": {
                    "candidate_paint_p50_ms": {"median": 8.0, "iqr": 0.2, "q25": 7.9, "q75": 8.1, "min": 7.8, "max": 8.2}
                },
            }

            payload = run_milestone(
                holdout_path=holdout,
                candidate_config=cand_cfg,
                baseline_config=base_cfg,
                access_log_path=access_log,
                bootstrap_resamples=300,
                perf_current=perf_cur,
                perf_baseline=perf_base,
                usage_summary={"commits": 1200, "non_top1_rate": 0.08},
                rime_summary={"ea_per_100c": 24.5, "one_shot_top1_rate": 0.62, "unreachable_rate": 0.03},
                retire=True,
                archive_path=archive,
                sealed=True,
                replay_fn=_fake_replay,
                fingerprint_fn=_fp,
            )

            self.assertEqual(seen_bins, ["base_bench", "cand_bench"])
            self.assertTrue(payload["passed"])
            self.assertEqual(payload["holdout"]["sha256"], ho_sha)
            self.assertEqual(payload["comparison"]["ea_per_100c"]["verdict"], "improved")
            self.assertEqual(payload["perf"]["comparison"]["metrics"]["candidate_paint_p50_ms"]["status"], "improved")
            self.assertTrue(payload["usage"]["available"])
            self.assertTrue(payload["rime_anchor"]["available"])

            # Sealed payload strips sentence text from movers
            for mover in payload["comparison"]["top_improved"] + payload["comparison"]["top_regressed"]:
                self.assertNotIn("expected", mover)

            # Retirement deduped mh_0000
            self.assertEqual(payload["retirement"]["appended_docs"], 399)
            self.assertEqual(payload["retirement"]["skipped_existing_docs"], 1)
            self.assertEqual(len(archive.read_text(encoding="utf-8").splitlines()), 400)

            events = [json.loads(ln)["event"] for ln in access_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(events, ["holdout_accessed", "holdout_retired"])

            md = render_milestone_markdown(payload)
            self.assertIn("MixedInput Evaluation (`milestone`) — **PASS**", md)
            self.assertIn("Paired Quality on Fresh Holdout", md)
            self.assertIn("Performance Bench", md)
            self.assertIn("Real Usage Report", md)
            self.assertIn("External Anchor (Rime)", md)
            self.assertIn("MixedInput − Rime", md)
            self.assertIn("Holdout Retirement", md)
            self.assertNotIn("秘密测试句子", md)

    def test_precomputed_baseline_rejects_mismatched_holdout_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout = root / "holdout.jsonl"
            _write_holdout(holdout, n_docs=10)
            bad_baseline = {
                "fingerprint": {"dataset": {"sha256": "deadbeef"}},
                "clauses": [],
            }
            cand_cfg = RunnerConfig(bench_bin=root / "b", lexicon_bin=root / "l", scheme=root / "s", models_dir=None)
            with self.assertRaises(ValueError) as ctx:
                run_milestone(holdout_path=holdout, candidate_config=cand_cfg, baseline_report=bad_baseline)
            self.assertIn("SHA-256 mismatch", str(ctx.exception))

    def test_retire_handles_missing_trailing_newline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout = root / "h.jsonl"
            holdout.write_text(json.dumps({"doc_id": "new_1", "clauses": []}) + "\n", encoding="utf-8")
            archive = root / "a.jsonl"
            archive.write_text(json.dumps({"doc_id": "old_1", "clauses": []}), encoding="utf-8")
            res = retire_holdout_to_archive(holdout, archive)
            self.assertEqual(res["appended_docs"], 1)
            ids = [json.loads(ln)["doc_id"] for ln in archive.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(ids, ["old_1", "new_1"])

    def test_rime_anchor_command_and_missing_file(self):
        res_missing = run_rime_anchor(rime_results_path=Path("/nonexistent/rime.json"))
        self.assertFalse(res_missing["available"])

        res_cmd = run_rime_anchor(
            rime_cmd=["rime_eval", "--json"],
            run_cmd=lambda cmd: (0, json.dumps({"ea_per_100c": 31.2}), ""),
        )
        self.assertTrue(res_cmd["available"])
        self.assertEqual(res_cmd["ea_per_100c"], 31.2)

    def test_milestone_integrates_usage_daily_jsonl_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout = root / "holdout.jsonl"
            _write_holdout(holdout, n_docs=20)
            usage_file = root / "usage_daily.jsonl"
            usage_file.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "date": "2026-12-18",
                        "engine_build_hash": "eng1",
                        "model_manifest_hash": "mdl1",
                        "app_prior": "balanced",
                        "commits": 100,
                        "committed_chars": 400,
                        "rank_1_commits": 90,
                        "rank_2_to_7_commits": 8,
                        "rank_paged_commits": 2,
                        "prefix_commits": 5,
                        "post_commit_backspace_5s": 3,
                        "page_flips": 4,
                        "forgets": 1,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            base_cfg = RunnerConfig(bench_bin=root / "base", lexicon_bin=root / "l", scheme=root / "s", models_dir=None)
            cand_cfg = RunnerConfig(bench_bin=root / "cand", lexicon_bin=root / "l", scheme=root / "s", models_dir=None)
            payload = run_milestone(
                holdout_path=holdout,
                candidate_config=cand_cfg,
                baseline_config=base_cfg,
                bootstrap_resamples=100,
                usage_daily_path=usage_file,
                replay_fn=lambda ds, cfg: ReplayRunResult(_fake_rows(20, extra_actions=0, outcome="one_shot_top1"), 1.0, 1, None, {}),
                fingerprint_fn=_fake_fp("abc123456789"),
            )
            self.assertTrue(payload["usage"]["available"])
            self.assertIsNotNone(payload["usage"]["markdown"])
            md = render_milestone_markdown(payload)
            self.assertIn("Real Usage Report", md)
            self.assertIn("eng1", md)

    def test_milestone_cli_rejects_missing_baseline_before_holdout_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout = root / "holdout.jsonl"
            _write_holdout(holdout, n_docs=10)
            access_log = root / "holdout_access.jsonl"

            parser = argparse.ArgumentParser()
            add_milestone_arguments(parser)
            args = parser.parse_args([
                "--holdout", str(holdout),
                "--access-log", str(access_log),
                "--strict",
            ])

            err = io.StringIO()
            with (
                patch("mixed_ml.eval.milestone.record_holdout_access") as mock_access,
                patch("mixed_ml.eval.milestone.run_replay") as mock_replay,
                redirect_stderr(err),
            ):
                rc = run_milestone_cli(args)

            self.assertEqual(rc, 2)
            self.assertFalse(access_log.exists())
            mock_access.assert_not_called()
            mock_replay.assert_not_called()
            self.assertIn("no baseline source", err.getvalue())
            self.assertIn("--allow-self-baseline", err.getvalue())

    def test_milestone_cli_rejects_identical_resolved_baseline_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout = root / "holdout.jsonl"
            _write_holdout(holdout, n_docs=10)
            bench = root / "mixed-bench"
            lex = root / "lexicon.bin"
            models = root / "models"
            bench.write_text("b", encoding="utf-8")
            lex.write_text("l", encoding="utf-8")
            models.mkdir()
            bench_link = root / "mixed-bench-link"
            bench_link.symlink_to(bench)

            parser = argparse.ArgumentParser()
            add_milestone_arguments(parser)
            args = parser.parse_args([
                "--holdout", str(holdout),
                "--bench-bin", str(bench),
                "--lexicon-bin", str(lex),
                "--models-dir", str(models),
                "--baseline-bench-bin", str(bench_link),
                "--baseline-lexicon-bin", str(root / "." / "lexicon.bin"),
                "--baseline-models-dir", str(models),
                "--strict",
            ])

            err = io.StringIO()
            with (
                patch("mixed_ml.eval.milestone.record_holdout_access") as mock_access,
                patch("mixed_ml.eval.milestone.run_replay") as mock_replay,
                redirect_stderr(err),
            ):
                rc = run_milestone_cli(args)

            self.assertEqual(rc, 2)
            mock_access.assert_not_called()
            mock_replay.assert_not_called()
            self.assertIn("resolve identically", err.getvalue())

    def test_milestone_cli_allow_self_baseline_marks_payload_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout = root / "holdout.jsonl"
            _write_holdout(holdout, n_docs=400)
            out_md = root / "out.md"
            out_json = root / "out.json"

            parser = argparse.ArgumentParser()
            add_milestone_arguments(parser)
            args = parser.parse_args([
                "--holdout", str(holdout),
                "--allow-self-baseline",
                "--bootstrap-resamples", "100",
                "--output", str(out_md),
                "--json-output", str(out_json),
                "--strict",
            ])

            fake_res = ReplayRunResult(_fake_rows(400, extra_actions=0, outcome="one_shot_top1"), 1.0, 1, None, {"page_size": 7})
            out = io.StringIO()
            err = io.StringIO()
            with (
                patch("mixed_ml.eval.milestone.run_replay", return_value=fake_res),
                patch("mixed_ml.eval.milestone.collect_fingerprint", side_effect=_fake_fp("same123456")),
                redirect_stdout(out),
                redirect_stderr(err),
            ):
                rc = run_milestone_cli(args)

            self.assertEqual(rc, 0)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(payload["replay"]["self_baseline"])
            md = out_md.read_text(encoding="utf-8")
            self.assertIn("self_baseline", md)
            self.assertIn("WARNING", md)

    def test_run_milestone_run_rime_invokes_eval_and_renders_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout = root / "holdout.jsonl"
            _write_holdout(holdout, n_docs=20)
            base_cfg = RunnerConfig(bench_bin=root / "base", lexicon_bin=root / "l", scheme=root / "s", models_dir=None)
            cand_cfg = RunnerConfig(bench_bin=root / "cand", lexicon_bin=root / "l", scheme=root / "s", models_dir=None)
            rime_bin = root / "rime_eval"
            shared_dir = root / "shared"
            user_dir = root / "user"

            captured = {}

            def _fake_rime_eval(ds_path, **kwargs):
                captured["ds_path"] = ds_path
                captured.update(kwargs)
                cand_ea = kwargs["candidate_ea_per_100c"]
                return {
                    "available": True,
                    "source": str(kwargs["rime_bin"]),
                    "ea_per_100c": 22.0,
                    "one_shot_top1_rate": 0.55,
                    "unreachable_rate": 0.02,
                    "delta_ea_vs_rime": round(cand_ea - 22.0, 4),
                }

            payload = run_milestone(
                holdout_path=holdout,
                candidate_config=cand_cfg,
                baseline_config=base_cfg,
                bootstrap_resamples=100,
                run_rime=True,
                rime_bin=rime_bin,
                rime_schema="double_pinyin_flypy",
                rime_shared_dir=shared_dir,
                rime_user_dir=user_dir,
                replay_fn=lambda ds, cfg: ReplayRunResult(_fake_rows(20, extra_actions=0, outcome="one_shot_top1"), 1.0, 1, None, {}),
                fingerprint_fn=_fake_fp("abc123456789"),
                rime_eval_fn=_fake_rime_eval,
            )

            self.assertEqual(captured["ds_path"], holdout)
            self.assertEqual(captured["rime_bin"], rime_bin)
            self.assertEqual(captured["schema"], "double_pinyin_flypy")
            self.assertEqual(captured["shared_dir"], shared_dir)
            self.assertEqual(captured["user_dir"], user_dir)
            self.assertEqual(captured["candidate_ea_per_100c"], 0.0)
            self.assertTrue(payload["rime_anchor"]["available"])
            self.assertEqual(payload["rime_anchor"]["delta_ea_vs_rime"], -22.0)

            md = render_milestone_markdown(payload)
            self.assertIn("External Anchor (Rime)", md)
            self.assertIn("MixedInput − Rime = `-22.00`", md)

    def test_run_milestone_run_rime_graceful_degradation_when_binary_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout = root / "holdout.jsonl"
            _write_holdout(holdout, n_docs=400)
            base_cfg = RunnerConfig(bench_bin=root / "base", lexicon_bin=root / "l", scheme=root / "s", models_dir=None)
            cand_cfg = RunnerConfig(bench_bin=root / "cand", lexicon_bin=root / "l", scheme=root / "s", models_dir=None)

            payload = run_milestone(
                holdout_path=holdout,
                candidate_config=cand_cfg,
                baseline_config=base_cfg,
                bootstrap_resamples=100,
                run_rime=True,
                rime_bin=root / "missing_rime_eval",
                replay_fn=lambda ds, cfg: ReplayRunResult(_fake_rows(400, extra_actions=0, outcome="one_shot_top1"), 1.0, 1, None, {}),
                fingerprint_fn=_fake_fp("abc123456789"),
            )

            self.assertTrue(payload["passed"])
            self.assertFalse(payload["rime_anchor"]["available"])
            self.assertIn("not executable", payload["rime_anchor"]["error"])
            md = render_milestone_markdown(payload)
            self.assertIn("External Anchor (Rime)", md)
            self.assertIn("Unavailable:", md)

    def test_run_milestone_rime_results_path_computes_delta_via_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout = root / "holdout.jsonl"
            _write_holdout(holdout, n_docs=20)
            rime_json = root / "rime_summary.json"
            rime_json.write_text(
                json.dumps({"ea_per_100c": 25.0, "one_shot_top1_rate": 0.6, "unreachable_rate": 0.01}),
                encoding="utf-8",
            )
            base_cfg = RunnerConfig(bench_bin=root / "base", lexicon_bin=root / "l", scheme=root / "s", models_dir=None)
            cand_cfg = RunnerConfig(bench_bin=root / "cand", lexicon_bin=root / "l", scheme=root / "s", models_dir=None)

            payload = run_milestone(
                holdout_path=holdout,
                candidate_config=cand_cfg,
                baseline_config=base_cfg,
                bootstrap_resamples=100,
                rime_results_path=rime_json,
                run_rime=True,  # rime_results_path takes precedence
                replay_fn=lambda ds, cfg: ReplayRunResult(_fake_rows(20, extra_actions=0, outcome="one_shot_top1"), 1.0, 1, None, {}),
                fingerprint_fn=_fake_fp("abc123456789"),
            )

            self.assertTrue(payload["rime_anchor"]["available"])
            self.assertEqual(payload["rime_anchor"]["delta_ea_vs_rime"], -25.0)
            self.assertEqual(payload["rime_anchor"]["candidate_ea_per_100c"], 0.0)


if __name__ == "__main__":
    unittest.main()
