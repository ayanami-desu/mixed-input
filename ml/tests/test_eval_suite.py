"""Unit tests for unified profile-based eval_suite CLI, gate split, archival, comparison, and Dim 9 integration."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mixed_ml.eval_suite import (
    BENCH_ROOT,
    DEFAULT_ARCHIVE_DIR,
    DEFAULT_BENCH_BIN,
    DEFAULT_EXTERNAL_CACHE_DIR,
    DEFAULT_MODELS_DIR,
    PROFILES,
    build_comparison,
    evaluate_gates,
    main,
    parse_args,
    render_comparison_markdown,
    run_mixed_bench,
)


class TestEvalSuiteContract(unittest.TestCase):
    def test_exported_constants_and_cli_profiles(self) -> None:
        self.assertTrue(BENCH_ROOT.exists())
        self.assertEqual(DEFAULT_BENCH_BIN.name, "mixed-bench")
        self.assertEqual(DEFAULT_MODELS_DIR.parts[-2:], ("models", "neural"))
        self.assertEqual(DEFAULT_ARCHIVE_DIR.parts[-3:], ("ml", "artifacts", "eval"))
        self.assertEqual(DEFAULT_EXTERNAL_CACHE_DIR.parts[-3:], ("ml", "cache", "external_benchmarks"))
        self.assertEqual(PROFILES, ("quick", "dev", "milestone", "external"))

        default_args = parse_args([])
        self.assertEqual(default_args.profile, "dev")
        self.assertFalse(default_args.with_no_fuzzy)
        self.assertFalse(default_args.with_rime)
        self.assertFalse(default_args.no_archive)

        args = parse_args(["--profile", "milestone", "--no-neural", "--with-no-fuzzy", "--models-dir", "/tmp/m"])
        self.assertEqual(args.profile, "milestone")
        self.assertTrue(args.no_neural)
        self.assertTrue(args.with_no_fuzzy)
        self.assertEqual(args.models_dir, Path("/tmp/m"))

        for removed in (
            "--bench-only",
            "--skip-rime",
            "--skip-wild",
            "--include-sealed",
            "--include-paragraphs",
            "--include-multisource",
            "--v2-bin",
            "--v2-only",
            "--gram",
            "--no-gram",
            "--en-lm",
            "--no-en-lm",
            "--neural-lm",
            "--no-neural-lm",
            "--g15-dir",
        ):
            with self.assertRaises(SystemExit):
                parse_args(
                    [removed]
                    if removed.startswith(("--no-", "--skip-", "--include-", "--bench-")) or removed == "--v2-only"
                    else [removed, "/tmp/x"]
                )

    def test_gate_split_hard_vs_tracked(self) -> None:
        streaming_slow = {
            "total_cases": 10,
            "total_keystrokes": 100,
            "preedit_fidelity": 1.0,
            "preedit_fidelity_hits": 100,
            "candidate_monotonicity": 1.0,
            "monotonic_hits": 100,
            "keystroke_p50_us": 6800.0,
            "keystroke_p95_us": 9400.0,  # > 8.0 ms tracked target
            "keystroke_p99_us": 11000.0,
        }
        sessions_partial = {"passed": 44, "total": 60, "pass_rate": 44 / 60}
        formatting_ok = {"passed": 240, "total": 240, "pass_rate": 1.0}
        from mixed_ml.eval_suite import StaticSystemMetrics

        heldout_ok = StaticSystemMetrics(
            system="MixedInput (Full)",
            dataset="benchmark_heldout",
            total=128,
            top1=115,
            top5=120,
            cn_target_total=60,
            cn_hijack_fp=0,
            p50_ms=6.5,
            p95_ms=9.0,
        )

        hard_gates, tracked = evaluate_gates(
            heldout_ok, streaming_slow, sessions_partial, formatting_ok, enforce_lexicon_latency_gate=False
        )
        self.assertEqual(len(hard_gates), 4)
        self.assertTrue(all(g.passed for g in hard_gates))
        self.assertEqual(len(tracked), 2)
        self.assertTrue(all(not g.passed for g in tracked))

        hard_lex, _ = evaluate_gates(
            heldout_ok, streaming_slow, sessions_partial, formatting_ok, enforce_lexicon_latency_gate=True
        )
        self.assertEqual(len(hard_lex), 5)
        self.assertFalse(all(g.passed for g in hard_lex))

    def test_run_mixed_bench_passes_models_dir_only_when_neural_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            models_dir = tmp / "models" / "neural"
            models_dir.mkdir(parents=True)
            flags = {"--mode", "--lexicon-bin", "--scheme", "--dataset", "--models-dir", "--summary-json"}

            recorded_cmds = []

            def fake_run(cmd, **_kwargs):
                recorded_cmds.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("mixed_ml.eval_suite.runners.subprocess.run", side_effect=fake_run):
                run_mixed_bench(
                    binary=tmp / "mixed-bench",
                    supported_flags=flags,
                    mode="static",
                    dataset_path=tmp / "ds.jsonl",
                    lexicon_bin_path=tmp / "lexicon.bin",
                    scheme_path=tmp / "xiaohe.json",
                    hotwords_path=None,
                    noise_path=None,
                    noise_mode="filtered",
                    extra_args=[],
                    out_jsonl=None,
                    summary_json=None,
                    models_dir=models_dir,
                    use_neural=True,
                )
                run_mixed_bench(
                    binary=tmp / "mixed-bench",
                    supported_flags=flags,
                    mode="static",
                    dataset_path=tmp / "ds.jsonl",
                    lexicon_bin_path=tmp / "lexicon.bin",
                    scheme_path=tmp / "xiaohe.json",
                    hotwords_path=None,
                    noise_path=None,
                    noise_mode="filtered",
                    extra_args=[],
                    out_jsonl=None,
                    summary_json=None,
                    models_dir=models_dir,
                    use_neural=False,
                )

            self.assertIn("--models-dir", recorded_cmds[0])
            self.assertNotIn("--models-dir", recorded_cmds[1])
            for cmd in recorded_cmds:
                for forbidden in ("--g15-dir", "--gram", "--en-lm", "--neural-lm"):
                    self.assertNotIn(forbidden, cmd)

    def test_profiles_strict_archival_and_compare(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bench_bin = tmp / "mixed-bench"
            bench_bin.write_text("", encoding="utf-8")
            lexicon_bin = tmp / "lexicon.bin"
            lexicon_bin.write_text("", encoding="utf-8")
            scheme = tmp / "xiaohe.json"
            scheme.write_text("{}", encoding="utf-8")
            models_dir = tmp / "models" / "neural"
            models_dir.mkdir(parents=True)
            archive_dir = tmp / "archive"

            heldout_ds = tmp / "heldout.jsonl"
            heldout_ds.write_text('{"id":"1","raw_code":"nihk","expected":"你好"}\n', encoding="utf-8")
            sessions_ds = tmp / "sessions.jsonl"
            sessions_ds.write_text('{"id":"s1","steps":[]}\n', encoding="utf-8")
            formatting_ds = tmp / "formatting.jsonl"
            formatting_ds.write_text('{"id":"f1","expected":"a"}\n', encoding="utf-8")
            fluency_ds = tmp / "missing_fluency.jsonl"

            def fake_subproc(cmd, **_kwargs):
                if "--help" in cmd:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout="Usage: mixed-bench --mode --lexicon-bin --scheme --dataset --models-dir --output --summary-json --sealed --no-fuzzy",
                        stderr="",
                    )
                if "--output" in cmd:
                    out_p = Path(cmd[cmd.index("--output") + 1])
                    out_p.write_text(
                        json.dumps(
                            {"id": "1", "predicted": "你好", "top_candidates": ["你好"], "exact": True, "latency_ms": 6.0}
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                if "--summary-json" in cmd:
                    sum_p = Path(cmd[cmd.index("--summary-json") + 1])
                    mode = cmd[cmd.index("--mode") + 1]
                    if mode == "streaming":
                        payload = {
                            "total_cases": 1,
                            "total_keystrokes": 4,
                            "preedit_fidelity": 1.0,
                            "preedit_fidelity_hits": 4,
                            "prefix_stability": 0.75,
                            "candidate_monotonicity": 1.0,
                            "monotonic_hits": 4,
                            "keystroke_p50_us": 6500.0,
                            "keystroke_p95_us": 9400.0,  # Tracked only; must NOT fail --strict
                            "keystroke_p99_us": 10500.0,
                        }
                    elif mode == "session":
                        payload = {"total": 60, "passed": 44, "pass_rate": 44 / 60, "categories": {}}
                    elif mode == "formatting":
                        payload = {"total": 240, "passed": 240, "pass_rate": 1.0, "categories": {}}
                    else:
                        payload = {
                            "total": 1,
                            "top1": 1,
                            "top5": 1,
                            "case_insensitive_top1": 1,
                            "cer": 0.0,
                            "cn_target_total": 1,
                            "cn_hijack_fp": 0,
                            "p50_ms": 6.0,
                            "p95_ms": 8.5,
                        }
                    sum_p.write_text(json.dumps(payload), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("mixed_ml.eval_suite.runners.subprocess.run", side_effect=fake_subproc), mock.patch(
                "mixed_ml.eval_suite.models.DEFAULT_STATIC_DATASETS", [("benchmark_heldout", heldout_ds)]
            ), mock.patch(
                "mixed_ml.eval_suite.models.DEFAULT_WILD_DATASET", tmp / "missing_wild.jsonl"
            ), mock.patch(
                "mixed_ml.eval_suite.models.DEFAULT_MULTISOURCE_DATASET", tmp / "missing_ms.jsonl"
            ):
                # 1. Quick profile with --strict passes even when tracked P95 > 8ms and Session < 95%, and auto-archives
                rc1 = main(
                    [
                        "--profile", "quick",
                        "--bench-bin", str(bench_bin),
                        "--lexicon-bin", str(lexicon_bin),
                        "--scheme", str(scheme),
                        "--models-dir", str(models_dir),
                        "--streaming-dataset", str(heldout_ds),
                        "--fluency-dataset", str(fluency_ds),
                        "--sessions-dataset", str(sessions_ds),
                        "--formatting-dataset", str(formatting_ds),
                        "--archive-dir", str(archive_dir),
                        "--tag", "base",
                        "--strict",
                    ]
                )
                self.assertEqual(rc1, 0)
                md_files = list(archive_dir.glob("*_quick_base.md"))
                json_files = list(archive_dir.glob("*_quick_base.json"))
                self.assertEqual(len(md_files), 1)
                self.assertEqual(len(json_files), 1)
                md_text = md_files[0].read_text(encoding="utf-8")
                self.assertIn("Unified Evaluation Scorecard (`profile: quick`)", md_text)
                self.assertIn("## Hard Red-Line Gates", md_text)
                self.assertIn("## Tracked Health Targets", md_text)
                self.assertIn("BELOW TARGET", md_text)
                self.assertNotIn("Streaming Latency (Lexicon-Only)", md_text)

                # 2. Second run with --compare against first run renders Delta Comparison table
                out_md_cmp = tmp / "cmp.md"
                out_json_cmp = tmp / "cmp.json"
                rc2 = main(
                    [
                        "--profile", "quick",
                        "--bench-bin", str(bench_bin),
                        "--lexicon-bin", str(lexicon_bin),
                        "--scheme", str(scheme),
                        "--models-dir", str(models_dir),
                        "--streaming-dataset", str(heldout_ds),
                        "--fluency-dataset", str(fluency_ds),
                        "--sessions-dataset", str(sessions_ds),
                        "--formatting-dataset", str(formatting_ds),
                        "--no-archive",
                        "--output", str(out_md_cmp),
                        "--json-output", str(out_json_cmp),
                        "--compare", str(json_files[0]),
                    ]
                )
                self.assertEqual(rc2, 0)
                cmp_md = out_md_cmp.read_text(encoding="utf-8")
                self.assertIn("## Delta Comparison vs Baseline", cmp_md)
                self.assertIn("Dim 1 · `benchmark_heldout`", cmp_md)
                self.assertIn("Dim 2 · Heldout Streaming", cmp_md)

    def test_compare_helper_handles_external_cs_slices(self) -> None:
        base = {
            "external_cs": {
                "results": {
                    "lfang1_cs": {
                        "MixedInput (Full)": {
                            "total": 100,
                            "top1": 75,
                            "case_insensitive_top1": 78,
                            "cer": 0.05,
                            "p50_ms": 11.0,
                            "p95_ms": 17.0,
                        }
                    }
                }
            }
        }
        curr = {
            "external_cs": {
                "results": {
                    "lfang1_cs": {
                        "MixedInput (Full)": {
                            "total": 100,
                            "top1": 77,
                            "case_insensitive_top1": 80,
                            "cer": 0.04,
                            "p50_ms": 7.5,
                            "p95_ms": 11.2,
                        }
                    }
                }
            }
        }
        comp = build_comparison(base, curr, baseline_label="prev.json")
        md = "\n".join(render_comparison_markdown(comp))
        self.assertIn("Dim 9 · `lfang1_cs`", md)
        self.assertIn("+2.0 pp", md)
        self.assertIn("-5.80 ms", md)

    def test_session_split_gates_fingerprint_and_case_regression_diff(self) -> None:
        from mixed_ml.eval_suite import (
            StaticSystemMetrics,
            collect_fingerprint,
        )

        # 1. Effective learning gate uses decomposed session metrics when available
        streaming_ok = {
            "total_cases": 10,
            "total_keystrokes": 100,
            "preedit_fidelity": 1.0,
            "preedit_fidelity_hits": 100,
            "candidate_monotonicity": 1.0,
            "monotonic_hits": 100,
            "keystroke_p50_us": 6800.0,
            "keystroke_p95_us": 7800.0,
            "keystroke_p99_us": 9200.0,
        }
        sessions_split = {
            "total": 60,
            "passed": 41,
            "pass_rate": 41 / 60,
            "learning_scenarios_total": 60,
            "learning_scenarios_passed": 58,
            "learning_pass_rate": 58 / 60,
            "effective_learning_scenarios_total": 50,
            "effective_learning_scenarios_passed": 48,
            "effective_learning_pass_rate": 48 / 50,
            "already_correct_only_scenarios": 10,
        }
        formatting_ok = {"passed": 282, "total": 282, "pass_rate": 1.0}
        heldout_ok = StaticSystemMetrics(
            system="MixedInput (Full)",
            dataset="benchmark_heldout",
            total=128,
            top1=80,
            top5=108,
            cn_target_total=40,
            cn_hijack_fp=0,
            p50_ms=7.0,
            p95_ms=9.0,
        )
        hard, tracked = evaluate_gates(heldout_ok, streaming_ok, sessions_split, formatting_ok)
        self.assertTrue(all(g.passed for g in hard))
        sess_target = [g for g in tracked if g.name == "Session Learning / Forgetting"][0]
        self.assertTrue(sess_target.passed)
        self.assertIn("Effective 96.0% (48/50)", sess_target.actual)
        self.assertIn("already-correct=10", sess_target.actual)

        # 2. Fingerprint hashes files & directories deterministically
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            lex = tmp / "lexicon.bin"
            lex.write_bytes(b"MXLEX01dummy")
            scheme = tmp / "xiaohe.json"
            scheme.write_text("{}", encoding="utf-8")
            models_dir = tmp / "models" / "neural"
            (models_dir / "decoder.mlmodelc").mkdir(parents=True)
            (models_dir / "decoder.mlmodelc" / "model.mil").write_text("mil", encoding="utf-8")
            (models_dir / "calibrator.json").write_text("{}", encoding="utf-8")
            ds = tmp / "heldout.jsonl"
            ds.write_text('{"id":"1"}\n', encoding="utf-8")

            fp = collect_fingerprint(
                repo_root=BENCH_ROOT,
                profile="quick",
                lexicon_bin_path=lex,
                scheme_path=scheme,
                models_dir=models_dir,
                hotwords_path=None,
                noise_path=None,
                datasets=[("benchmark_heldout", ds, 1)],
                config={"stream_limit": 210, "strict_assets": True, "sealed_clean_env": True},
                engine_diagnostics={"engine_kind": "neural", "rescorer_buckets": ["f_48_32(48:32)"]},
            )
            self.assertIn("lexicon_bin", fp["assets"])
            self.assertIn("neural/decoder.mlmodelc", fp["assets"])
            self.assertIn("neural/calibrator.json", fp["assets"])
            self.assertEqual(len(fp["assets"]["lexicon_bin"]["sha256"]), 64)
            self.assertEqual(fp["datasets"]["benchmark_heldout"]["cases"], 1)

        # 3. Case-level regression diff + asset drift warning in build_comparison
        base_payload = {
            "fingerprint": {
                "git_commit": "aaaa1111bbbb",
                "assets": {"neural/calibrator.json": {"sha256": "1111111111111111"}},
                "config": {"stream_limit": 63},
            },
            "static": {
                "benchmark_heldout": {
                    "MixedInput (Full)": {
                        "total": 2,
                        "top1": 1,
                        "case_insensitive_top1": 1,
                        "cer": 0.1,
                        "p50_ms": 7.0,
                        "p95_ms": 9.0,
                    }
                }
            },
            "case_outcomes": {
                "benchmark_heldout": {
                    "c1": {"expected": "你好", "predicted": "你好", "exact": True, "ci_exact": True},
                    "c2": {"expected": "PyTorch", "predicted": "pytorch", "exact": False, "ci_exact": True},
                }
            },
        }
        curr_payload = {
            "fingerprint": {
                "git_commit": "cccc2222dddd",
                "assets": {"neural/calibrator.json": {"sha256": "2222222222222222"}},
                "config": {"stream_limit": 210},
            },
            "static": {
                "benchmark_heldout": {
                    "MixedInput (Full)": {
                        "total": 2,
                        "top1": 1,
                        "case_insensitive_top1": 1,
                        "cer": 0.1,
                        "p50_ms": 7.1,
                        "p95_ms": 9.2,
                    }
                }
            },
            "case_outcomes": {
                "benchmark_heldout": {
                    "c1": {"expected": "你好", "predicted": "泥好", "exact": False, "ci_exact": False},
                    "c2": {"expected": "PyTorch", "predicted": "PyTorch", "exact": True, "ci_exact": True},
                }
            },
        }
        comp2 = build_comparison(base_payload, curr_payload, baseline_label="base.json")
        md2 = "\n".join(render_comparison_markdown(comp2))
        self.assertIn("Environment / Asset Changes Detected", md2)
        self.assertIn("stream_limit", md2)
        self.assertIn("+1** improved", md2)
        self.assertIn("-1** regressed", md2)
        self.assertIn("`c1`", md2)


if __name__ == "__main__":
    unittest.main()
