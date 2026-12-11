"""Unit tests for eval_suite CLI contract, neural-active latency gate detection, and scorecard rendering."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mixed_ml.eval_suite import (
    BENCH_ROOT,
    DEFAULT_BENCH_BIN,
    DEFAULT_MODELS_DIR,
    StaticSystemMetrics,
    build_scorecard_markdown,
    evaluate_gates,
    main,
    parse_args,
    run_mixed_bench,
)


class TestEvalSuiteContract(unittest.TestCase):
    def test_exported_constants_and_cli_flags(self) -> None:
        self.assertTrue(BENCH_ROOT.exists())
        self.assertEqual(DEFAULT_BENCH_BIN.name, "mixed-bench")
        self.assertEqual(DEFAULT_MODELS_DIR.parts[-2:], ("models", "neural"))

        args = parse_args(["--bench-only", "--no-neural", "--models-dir", "/tmp/m"])
        self.assertTrue(args.bench_only)
        self.assertTrue(args.no_neural)
        self.assertEqual(args.models_dir, Path("/tmp/m"))

        for removed in (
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
                parse_args([removed] if removed.startswith("--no-") or removed == "--v2-only" else [removed, "/tmp/x"])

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

    def test_cli_neural_active_controls_lexicon_latency_gate_and_dynamic_dim_count(self) -> None:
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

            heldout_ds = tmp / "heldout.jsonl"
            heldout_ds.write_text('{"id":"1","raw_code":"nihk","expected":"你好"}\n', encoding="utf-8")
            fluency_ds = tmp / "missing_fluency.jsonl"
            sessions_ds = tmp / "missing_sessions.jsonl"
            formatting_ds = tmp / "missing_formatting.jsonl"
            sealed_ds = tmp / "sealed.jsonl"
            sealed_ds.write_text('{"id":"s1","domain":"code","raw_code":"nihk","expected":"你好"}\n', encoding="utf-8")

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
                            {"id": "1", "predicted": "你好", "top_candidates": ["你好"], "exact": True, "latency_ms": 0.5}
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
                            "candidate_monotonicity": 1.0,
                            "monotonic_hits": 4,
                            "keystroke_p50_us": 500.0,
                            "keystroke_p95_us": 1200.0,
                            "keystroke_p99_us": 1500.0,
                        }
                    else:
                        payload = {
                            "total": 1,
                            "top1": 1,
                            "top5": 1,
                            "case_insensitive_top1": 1,
                            "cer": 0.0,
                            "cn_target_total": 1,
                            "cn_hijack_fp": 0,
                            "p50_ms": 0.5,
                            "p95_ms": 0.8,
                        }
                    sum_p.write_text(json.dumps(payload), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            out_md_neural = tmp / "scorecard_neural.md"
            out_json_neural = tmp / "scorecard_neural.json"
            out_md_stat = tmp / "scorecard_stat.md"
            out_json_stat = tmp / "scorecard_stat.json"

            with mock.patch("mixed_ml.eval_suite.runners.subprocess.run", side_effect=fake_subproc), mock.patch(
                "mixed_ml.eval_suite.models.DEFAULT_STATIC_DATASETS", [("benchmark_heldout", heldout_ds)]
            ), mock.patch(
                "mixed_ml.eval_suite.models.DEFAULT_WILD_DATASET", tmp / "missing_wild.jsonl"
            ):
                rc1 = main(
                    [
                        "--bench-bin", str(bench_bin),
                        "--lexicon-bin", str(lexicon_bin),
                        "--scheme", str(scheme),
                        "--models-dir", str(models_dir),
                        "--streaming-dataset", str(heldout_ds),
                        "--fluency-dataset", str(fluency_ds),
                        "--sessions-dataset", str(sessions_ds),
                        "--formatting-dataset", str(formatting_ds),
                        "--include-sealed",
                        "--sealed-dataset", str(sealed_ds),
                        "--bench-only",
                        "--skip-wild",
                        "--output", str(out_md_neural),
                        "--json-output", str(out_json_neural),
                    ]
                )
                self.assertEqual(rc1, 0)
                md_neural = out_md_neural.read_text(encoding="utf-8")
                json_neural = json.loads(out_json_neural.read_text(encoding="utf-8"))
                self.assertTrue(json_neural["neural_enabled"])
                self.assertIn("# MixedInput — 6-Dimension Hard-Standard Scorecard", md_neural)
                self.assertIn("- Neural Engine: `enabled`", md_neural)
                self.assertNotIn("Streaming Latency (Lexicon-Only)", md_neural)
                self.assertNotIn("MixedInput V2", md_neural)

                rc2 = main(
                    [
                        "--bench-bin", str(bench_bin),
                        "--lexicon-bin", str(lexicon_bin),
                        "--scheme", str(scheme),
                        "--models-dir", str(models_dir),
                        "--no-neural",
                        "--streaming-dataset", str(heldout_ds),
                        "--fluency-dataset", str(fluency_ds),
                        "--sessions-dataset", str(sessions_ds),
                        "--formatting-dataset", str(formatting_ds),
                        "--bench-only",
                        "--skip-wild",
                        "--output", str(out_md_stat),
                        "--json-output", str(out_json_stat),
                    ]
                )
                self.assertEqual(rc2, 0)
                md_stat = out_md_stat.read_text(encoding="utf-8")
                json_stat = json.loads(out_json_stat.read_text(encoding="utf-8"))
                self.assertFalse(json_stat["neural_enabled"])
                self.assertIn("# MixedInput — 5-Dimension Hard-Standard Scorecard", md_stat)
                self.assertIn("- Neural Engine: `disabled`", md_stat)
                self.assertIn("Streaming Latency (Lexicon-Only)", md_stat)


if __name__ == "__main__":
    unittest.main()
