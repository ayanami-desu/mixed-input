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
    DEFAULT_CN_HIJACK_DATASET,
    DEFAULT_EXTERNAL_CACHE_DIR,
    DEFAULT_MODELS_DIR,
    PROFILES,
    build_comparison,
    clopper_pearson_upper,
    evaluate_gates,
    evaluate_regression_gates,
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

        hard_gates, tracked, runtime_gates = evaluate_gates(
            heldout_ok, streaming_slow, sessions_partial, formatting_ok, enforce_lexicon_latency_gate=False
        )
        self.assertEqual(len(hard_gates), 4)
        self.assertTrue(all(g.passed for g in hard_gates))
        self.assertEqual(len(tracked), 1)
        self.assertTrue(all(not g.passed for g in tracked))
        self.assertEqual(len(runtime_gates), 1)
        self.assertEqual(runtime_gates[0].name, "Per-Keystroke Latency P95")
        self.assertFalse(runtime_gates[0].passed)

        hard_lex, tracked_lex, runtime_lex = evaluate_gates(
            heldout_ok, streaming_slow, sessions_partial, formatting_ok, enforce_lexicon_latency_gate=True
        )
        self.assertEqual(len(hard_lex), 4)
        self.assertTrue(all(g.passed for g in hard_lex))
        self.assertEqual(len(tracked_lex), 1)
        self.assertEqual(len(runtime_lex), 2)
        self.assertIn("Streaming Latency (Lexicon-Only)", {g.name for g in runtime_lex})
        self.assertFalse(all(g.passed for g in runtime_lex))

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
            heldout_ds.write_text('{"id":"1","raw_code":"nihc","expected":"你好"}\n', encoding="utf-8")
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
        hard, tracked, runtime = evaluate_gates(heldout_ok, streaming_ok, sessions_split, formatting_ok)
        self.assertTrue(all(g.passed for g in hard))
        self.assertTrue(all(g.passed for g in runtime))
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
            (models_dir / "decoder_vocab.json").write_text("{}", encoding="utf-8")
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
            self.assertIn("neural/decoder_vocab.json", fp["assets"])
            self.assertEqual(len(fp["assets"]["lexicon_bin"]["sha256"]), 64)
            self.assertEqual(fp["datasets"]["benchmark_heldout"]["cases"], 1)

        # 3. Case-level regression diff + asset drift warning in build_comparison
        base_payload = {
            "fingerprint": {
                "git_commit": "aaaa1111bbbb",
                "assets": {"neural/decoder_vocab.json": {"sha256": "1111111111111111"}},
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
                "assets": {"neural/decoder_vocab.json": {"sha256": "2222222222222222"}},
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

    def test_cn_hijack_guard_dataset_integrity(self) -> None:
        from mixed_ml.shuangpin import load_xiaohe

        self.assertTrue(DEFAULT_CN_HIJACK_DATASET.exists())
        scheme = load_xiaohe()
        lines = [l for l in DEFAULT_CN_HIJACK_DATASET.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertGreaterEqual(len(lines), 300)

        rows = [json.loads(l) for l in lines]
        ids = set()
        dedup_keys = set()
        categories = set()

        lex_path = Path.home() / "Library" / "Application Support" / "MixedInput" / "lexicon.bin"
        reader = None
        if lex_path.exists():
            from mixed_ml.lexicon_binary import LexiconBinaryReader

            reader = LexiconBinaryReader(lex_path)

        for idx, row in enumerate(rows, start=1):
            for req in ("id", "category", "raw_code", "expected"):
                self.assertIn(req, row, f"Missing {req} in row {idx}")
                self.assertTrue(row[req], f"Empty {req} in row {idx}")
            self.assertIsInstance(row.get("context", ""), str)

            cid = str(row["id"])
            self.assertNotIn(cid, ids, f"Duplicate id {cid}")
            ids.add(cid)

            raw_code = str(row["raw_code"])
            expected = str(row["expected"])
            self.assertTrue(raw_code.isascii() and raw_code.isalpha() and raw_code.islower(), f"Bad raw_code {raw_code}")
            self.assertFalse(any(c.isascii() and c.isalpha() for c in expected), f"ASCII letter in pure-CN expected {expected}")
            self.assertTrue(all("\u4e00" <= c <= "\u9fff" for c in expected), f"Non-Hanzi in {expected}")
            self.assertEqual(len(raw_code), 2 * len(expected), f"Length mismatch in {cid}: {raw_code} vs {expected}")

            syls = scheme.decode_full_stream(raw_code)
            self.assertIsNotNone(syls, f"Invalid Xiaohe stream {raw_code} in {cid}")
            self.assertEqual(len(syls), len(expected))

            if reader is not None:
                for pos, ch in enumerate(expected):
                    pair = raw_code[2 * pos : 2 * pos + 2]
                    hits = {e.text for e in reader.lookup_chinese(pair, limit=300)}
                    self.assertIn(ch, hits, f"Hanzi {ch} not in lexicon.bin under {pair} ({cid})")

            dkey = (row.get("context", ""), raw_code, expected, row.get("app_prior", ""))
            self.assertNotIn(dkey, dedup_keys, f"Duplicate case key {dkey}")
            dedup_keys.add(dkey)
            categories.add(str(row["category"]))

        self.assertGreaterEqual(len(categories), 6)

    def test_clopper_pearson_and_3tier_regression_gates(self) -> None:
        ucb40 = clopper_pearson_upper(0, 40)
        ucb320 = clopper_pearson_upper(0, 320)
        ucb320_1 = clopper_pearson_upper(1, 320)
        self.assertIsNotNone(ucb40)
        self.assertIsNotNone(ucb320)
        self.assertIsNotNone(ucb320_1)
        self.assertAlmostEqual(ucb40 * 100.0, 7.216, places=2)
        self.assertLess(ucb320 * 100.0, 1.0)
        self.assertGreater(ucb320_1, ucb320)

        base = {
            "static": {
                "benchmark_heldout": {
                    "MixedInput (Full)": {
                        "total": 100,
                        "top1": 80,
                        "case_insensitive_top1": 85,
                        "cer": 0.05,
                        "cn_target_total": 50,
                        "cn_hijack_fp": 0,
                        "p50_ms": 6.0,
                        "p95_ms": 8.0,
                        "first_page_success_rate": 0.92,
                        "reachable_at_2": 0.86,
                        "reachable_at_3": 0.89,
                        "mean_extra_actions": 0.40,
                        "catastrophic_error_rate": 0.03,
                    }
                }
            },
            "streaming": {
                "MixedInput (Full)": {
                    "prefix_stability": 0.80,
                    "harmful_flicker_rate": 0.05,
                    "distance_weighted_flicker": 0.07,
                    "error_to_correct": 12,
                    "keystroke_p50_us": 6000.0,
                    "keystroke_p95_us": 8000.0,
                    "keystroke_p99_us": 10000.0,
                }
            },
            "session": {
                "total": 60,
                "passed": 45,
                "pass_rate": 0.75,
                "post_mutation_real_failures": 0,
                "effective_learning_pass_rate": 1.0,
            },
        }
        regressed = {
            "static": {
                "benchmark_heldout": {
                    "MixedInput (Full)": {
                        "total": 100,
                        "top1": 78,  # -2.0 pp (> 0.5pp drop)
                        "case_insensitive_top1": 83,
                        "cer": 0.055,  # +0.5 pp (> 0.2pp rise)
                        "cn_target_total": 50,
                        "cn_hijack_fp": 1,  # new CN-Hijack FP
                        "p50_ms": 6.5,
                        "p95_ms": 9.5,  # +18.75% (> 10% rise)
                        "first_page_success_rate": 0.90,
                        "reachable_at_2": 0.84,
                        "reachable_at_3": 0.87,
                        "mean_extra_actions": 0.45,
                        "catastrophic_error_rate": 0.04,
                    }
                }
            },
            "streaming": {
                "MixedInput (Full)": {
                    "prefix_stability": 0.78,
                    "harmful_flicker_rate": 0.07,
                    "distance_weighted_flicker": 0.11,
                    "error_to_correct": 10,
                    "keystroke_p50_us": 6200.0,
                    "keystroke_p95_us": 9200.0,  # +15%
                    "keystroke_p99_us": 11000.0,
                }
            },
            "session": {
                "total": 60,
                "passed": 44,
                "pass_rate": 44 / 60,
                "post_mutation_real_failures": 1,
                "effective_learning_pass_rate": 0.96,
            },
        }

        acc_gates, rt_gates = evaluate_regression_gates(base, regressed)
        self.assertEqual(len(acc_gates), 4)
        self.assertEqual(len(rt_gates), 1)
        self.assertTrue(all(not g.passed for g in acc_gates))
        self.assertTrue(all(not g.passed for g in rt_gates))
        comp = build_comparison(base, regressed, baseline_label="base.json")
        self.assertTrue(comp["accuracy_review_required"])
        self.assertTrue(comp["runtime_review_required"])
        md = "\n".join(render_comparison_markdown(comp))
        self.assertIn("ACCURACY REVIEW REQUIRED", md)
        self.assertIn("RUNTIME NOTICE", md)
        self.assertIn("Tier-2 Accuracy Regression Gates", md)
        self.assertIn("Tier-3 Runtime Performance Notices", md)
        self.assertIn("User Action-Cost Delta", md)
        self.assertIn("4-Class Prefix Stability Delta", md)

    def test_dev_profile_wires_cn_hijack_guard_and_hotwords_audit(self) -> None:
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
            heldout_ds.write_text('{"id":"h1","raw_code":"nihc","expected":"你好","hotwords":["Bun"]}\n', encoding="utf-8")
            cn_guard_ds = tmp / "cn_guard.jsonl"
            cn_guard_ds.write_text(
                "\n".join(
                    json.dumps({"id": f"g{i}", "category": "two_syllable_collision", "context": "这是", "raw_code": "code", "expected": "错的"}, ensure_ascii=False)
                    for i in range(300)
                ) + "\n",
                encoding="utf-8",
            )
            sessions_ds = tmp / "sessions.jsonl"
            sessions_ds.write_text('{"id":"s1","steps":[]}\n', encoding="utf-8")
            formatting_ds = tmp / "formatting.jsonl"
            formatting_ds.write_text('{"id":"f1","expected":"a"}\n', encoding="utf-8")

            def fake_subproc(cmd, **_kwargs):
                if "--help" in cmd:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout="Usage: mixed-bench --mode --lexicon-bin --scheme --dataset --models-dir --output --summary-json --sealed --no-fuzzy",
                        stderr="",
                    )
                ds_arg = Path(cmd[cmd.index("--dataset") + 1]) if "--dataset" in cmd else None
                if "--output" in cmd:
                    out_p = Path(cmd[cmd.index("--output") + 1])
                    if ds_arg == cn_guard_ds:
                        out_p.write_text(
                            "\n".join(
                                json.dumps({"id": f"g{i}", "predicted": "错的", "top_candidates": ["错的"], "exact": True, "latency_ms": 5.0}, ensure_ascii=False)
                                for i in range(300)
                            ) + "\n",
                            encoding="utf-8",
                        )
                    else:
                        out_p.write_text(
                            json.dumps({"id": "h1", "predicted": "你好", "top_candidates": ["你好"], "exact": True, "latency_ms": 6.0}, ensure_ascii=False) + "\n",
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
                            "prefix_stability": 1.0,
                            "stability_total": 2,
                            "correct_to_correct": 2,
                            "error_to_correct": 0,
                            "correct_to_error": 0,
                            "error_to_other_error": 0,
                            "error_to_same_error": 0,
                            "harmful_flicker_rate": 0.0,
                            "distance_weighted_flicker": 0.0,
                            "candidate_monotonicity": 1.0,
                            "monotonic_hits": 4,
                            "keystroke_p50_us": 6000.0,
                            "keystroke_p95_us": 7500.0,
                            "keystroke_p99_us": 9000.0,
                        }
                    elif mode == "session":
                        payload = {"total": 60, "passed": 58, "pass_rate": 58 / 60, "categories": {}}
                    elif mode == "formatting":
                        payload = {"total": 240, "passed": 240, "pass_rate": 1.0, "categories": {}}
                    elif ds_arg == cn_guard_ds:
                        payload = {
                            "total": 300,
                            "top1": 300,
                            "top5": 300,
                            "case_insensitive_top1": 300,
                            "first_page_hits": 300,
                            "first_page_success_rate": 1.0,
                            "reachable_at_1": 1.0,
                            "reachable_at_2": 1.0,
                            "reachable_at_3": 1.0,
                            "mean_extra_actions": 0.0,
                            "catastrophic_errors": 0,
                            "catastrophic_error_rate": 0.0,
                            "cer": 0.0,
                            "cn_target_total": 300,
                            "cn_hijack_fp": 0,
                            "p50_ms": 5.0,
                            "p95_ms": 7.0,
                        }
                    else:
                        payload = {
                            "total": 1,
                            "top1": 1,
                            "top5": 1,
                            "case_insensitive_top1": 1,
                            "first_page_hits": 1,
                            "first_page_success_rate": 1.0,
                            "reachable_at_1": 1.0,
                            "reachable_at_2": 1.0,
                            "reachable_at_3": 1.0,
                            "mean_extra_actions": 0.0,
                            "catastrophic_errors": 0,
                            "catastrophic_error_rate": 0.0,
                            "cer": 0.0,
                            "cn_target_total": 1,
                            "cn_hijack_fp": 0,
                            "p50_ms": 6.0,
                            "p95_ms": 7.5,
                        }
                    sum_p.write_text(json.dumps(payload), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            out_md = tmp / "dev.md"
            out_json = tmp / "dev.json"
            with mock.patch("mixed_ml.eval_suite.runners.subprocess.run", side_effect=fake_subproc), mock.patch(
                "mixed_ml.eval_suite.models.DEFAULT_STATIC_DATASETS", [("benchmark_heldout", heldout_ds)]
            ), mock.patch(
                "mixed_ml.eval_suite.models.DEFAULT_WILD_DATASET", tmp / "missing_wild.jsonl"
            ), mock.patch(
                "mixed_ml.eval_suite.models.DEFAULT_MULTISOURCE_DATASET", tmp / "missing_ms.jsonl"
            ):
                rc = main([
                    "--profile", "dev",
                    "--bench-bin", str(bench_bin),
                    "--lexicon-bin", str(lexicon_bin),
                    "--scheme", str(scheme),
                    "--models-dir", str(models_dir),
                    "--streaming-dataset", str(heldout_ds),
                    "--fluency-dataset", str(tmp / "missing_fl.jsonl"),
                    "--cn-hijack-dataset", str(cn_guard_ds),
                    "--sessions-dataset", str(sessions_ds),
                    "--formatting-dataset", str(formatting_ds),
                    "--no-archive",
                    "--output", str(out_md),
                    "--json-output", str(out_json),
                    "--strict",
                ])
            self.assertEqual(rc, 0)
            md_text = out_md.read_text(encoding="utf-8")
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("CN-Hijack FPR (guard)", md_text)
            self.assertIn("Real User Action-Cost Metrics", md_text)
            self.assertIn("4-Class Prefix Stability", md_text)
            self.assertIn("Hotwords audit (metadata vs runtime)", md_text)
            self.assertIn("benchmark_heldout=1", md_text)
            self.assertEqual(payload["fingerprint"]["hotwords_audit"]["per_case_hotwords_cases_total"], 1)
            self.assertFalse(payload["fingerprint"]["hotwords_audit"]["per_case_hotwords_applied"])
            self.assertIn("benchmark_cn_hijack_guard", payload["static"])

    def test_trace_dropoff_and_interaction_benchmark_wiring(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            bench_bin = tmp / "mixed-bench"
            bench_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            lexicon_bin = tmp / "lexicon.bin"
            lexicon_bin.write_bytes(b"MXLEX01")
            scheme = tmp / "xiaohe.json"
            scheme.write_text("{}", encoding="utf-8")
            models_dir = tmp / "neural"
            models_dir.mkdir()
            (models_dir / "decoder.mlmodelc").mkdir()

            heldout_ds = tmp / "heldout.jsonl"
            heldout_ds.write_text(
                json.dumps({"id": "h1", "category": "short_code_disambig_en", "context": "", "raw_code": "goxp", "expected": "Go 写"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            sessions_ds = tmp / "sessions.jsonl"
            sessions_ds.write_text(json.dumps({"id": "s1", "category": "one_shot_correction", "steps": []}) + "\n", encoding="utf-8")
            formatting_ds = tmp / "formatting.jsonl"
            formatting_ds.write_text(json.dumps({"id": "f1", "category": "pangu_spacing", "text": "a", "expected": "a"}) + "\n", encoding="utf-8")

            seen_modes = []
            seen_trace_flags = []

            def fake_subproc(cmd, **_kwargs):
                if cmd and cmd[0] == "pgrep":
                    return subprocess.CompletedProcess(cmd, 0, stdout="4242\n", stderr="")
                if cmd and cmd[0] == "ps":
                    return subprocess.CompletedProcess(cmd, 0, stdout="  512000\n", stderr="")
                if "--help" in cmd:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout="--mode --lexicon-bin --scheme --dataset --models-dir --output --summary-json --trace-json --gap-ms --stream-limit --strict-assets",
                        stderr="",
                    )
                mode = cmd[cmd.index("--mode") + 1]
                seen_modes.append(mode)
                out_p = Path(cmd[cmd.index("--output") + 1]) if "--output" in cmd else None
                sum_p = Path(cmd[cmd.index("--summary-json") + 1]) if "--summary-json" in cmd else None
                trace_p = Path(cmd[cmd.index("--trace-json") + 1]) if "--trace-json" in cmd else None
                if trace_p is not None:
                    seen_trace_flags.append((mode, str(trace_p)))
                    trace_p.write_text(
                        json.dumps({
                            "total_cases": 1,
                            "outcome_counts": {"dropped_at_merge_budget": 1},
                            "stage_recall_exact": {"rawBeam": 1, "sanitized": 1, "mergedPool": 1, "rescored": 0, "final": 0},
                            "stage_recall_ci": {"rawBeam": 1, "sanitized": 1, "mergedPool": 1, "rescored": 0, "final": 0},
                            "in_rescorer_budget_exact": 0,
                            "in_rescorer_budget_ci": 0,
                            "error_cases": [{"id": "h1", "category": "short_code_disambig_en", "analysis": {"outcome": "dropped_at_merge_budget"}}],
                        }),
                        encoding="utf-8",
                    )
                if mode == "static" and out_p and sum_p:
                    out_p.write_text(json.dumps({"id": "h1", "predicted": "过写", "exact": False, "case_insensitive_exact": False, "cer_edits": 1, "top_candidates": ["过写"], "latency_ms": 5.0}) + "\n", encoding="utf-8")
                    sum_p.write_text(json.dumps({"total": 1, "top1": 0, "top5": 0, "p50_ms": 5.0, "p95_ms": 6.0}), encoding="utf-8")
                elif mode == "streaming" and sum_p:
                    sum_p.write_text(json.dumps({"total_cases": 1, "total_keystrokes": 4, "preedit_fidelity": 1.0, "preedit_fidelity_hits": 4, "prefix_stability": 1.0, "even_to_odd_stability": 1.0, "candidate_monotonicity": 1.0, "monotonic_hits": 4, "keystroke_p50_us": 6000.0, "keystroke_p95_us": 7000.0, "keystroke_p99_us": 8000.0}), encoding="utf-8")
                elif mode == "interaction" and sum_p:
                    self.assertIn("--gap-ms", cmd)
                    self.assertEqual(cmd[cmd.index("--gap-ms") + 1], "40")
                    sum_p.write_text(
                        json.dumps({
                            "mode": "interaction",
                            "total_cases": 1,
                            "total_keystrokes": 4,
                            "candidate_limit": 210,
                            "gap_ms": 40,
                            "cold_handshake_ms": 12.3,
                            "first_keystroke_ms": 8.4,
                            "echo_p50_ms": 0.42,
                            "echo_p95_ms": 0.85,
                            "echo_max_ms": 1.12,
                            "candidate_paint_p50_ms": 6.8,
                            "candidate_paint_p95_ms": 9.1,
                            "candidate_paint_max_ms": 11.2,
                            "candidates_pending_pct": 75.0,
                            "barrier_wait_count": 2,
                            "barrier_wait_p95_ms": 4.2,
                            "xpc_ipc_codec_p50_us": 180.0,
                            "xpc_ipc_codec_p95_us": 290.0,
                            "xpc_ipc_codec_max_us": 410.0,
                            "engine_decode_p50_ms": 6.2,
                            "engine_decode_p95_ms": 8.5,
                            "engine_decode_p99_ms": 9.9,
                            "active_stage1_ane_p50_us": 2400.0,
                            "active_stage1_ane_p95_us": 3100.0,
                            "active_rescorer_p50_us": 3900.0,
                            "active_rescorer_p95_us": 5100.0,
                            "rescorer_skipped_pct": 12.5,
                            "rescorer_bucket_hits": {"f_48_32": 3, "f_64_40": 1},
                            "over_1_frame_count": 0,
                            "over_1_frame_pct": 0.0,
                            "over_2_frames_count": 0,
                            "over_2_frames_pct": 0.0,
                            "avg_response_candidates": 42.0,
                            "avg_response_json_bytes": 6200.0,
                            "max_response_json_bytes": 12000,
                            "backspace_keystrokes": 3,
                            "backspace_e2e_p50_ms": 0.35,
                            "backspace_e2e_p95_ms": 0.60,
                            "backspace_cache_hit_pct": 100.0,
                            "burst_p50_ms": 0.55,
                            "burst_p95_ms": 1.25,
                            "burst_lock_wait_p95_us": 45.0,
                            "length_buckets": [{"bucket": "3-4", "count": 4, "p50_ms": 0.42, "p95_ms": 0.85, "max_ms": 1.12, "over_1_frame": 0}],
                        }),
                        encoding="utf-8",
                    )
                elif mode == "session" and sum_p:
                    sum_p.write_text(json.dumps({"total": 1, "passed": 1, "pass_rate": 1.0, "post_mutation_passed": 1, "effective_learning_pass_rate": 1.0}), encoding="utf-8")
                elif mode == "formatting" and sum_p:
                    sum_p.write_text(json.dumps({"total": 1, "passed": 1, "pass_rate": 1.0, "categories": {}}), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            out_md = tmp / "quick.md"
            out_json = tmp / "quick.json"
            with mock.patch("mixed_ml.eval_suite.runners.subprocess.run", side_effect=fake_subproc), mock.patch(
                "mixed_ml.eval_suite.models.DEFAULT_STATIC_DATASETS", [("benchmark_heldout", heldout_ds)]
            ):
                rc = main([
                    "--profile", "quick",
                    "--bench-bin", str(bench_bin),
                    "--lexicon-bin", str(lexicon_bin),
                    "--scheme", str(scheme),
                    "--models-dir", str(models_dir),
                    "--streaming-dataset", str(heldout_ds),
                    "--fluency-dataset", str(tmp / "missing_fl.jsonl"),
                    "--sessions-dataset", str(sessions_ds),
                    "--formatting-dataset", str(formatting_ds),
                    "--with-interaction",
                    "--interaction-gap-ms", "40",
                    "--no-archive",
                    "--output", str(out_md),
                    "--json-output", str(out_json),
                ])
            self.assertEqual(rc, 0)
            self.assertIn("interaction", seen_modes)
            self.assertEqual(len(seen_trace_flags), 1)
            md_text = out_md.read_text(encoding="utf-8")
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("Candidate Lifecycle & Stage Drop-Off Attribution (`benchmark_heldout`)", md_text)
            self.assertIn("dropped_at_merge_budget", md_text)
            self.assertIn("Real Mach XPC Interaction Benchmark", md_text)
            self.assertIn("Backspace Prefix-Cache Probe", md_text)
            self.assertIn("| Engine RSS (MB) | 500.00 MB |", md_text)
            self.assertIn("benchmark_heldout", payload["trace_summaries"])
            self.assertEqual(payload["interaction"]["gap_ms"], 40)
            self.assertEqual(payload["interaction"]["engine_rss_mb"], 500.0)

    def test_capture_engine_rss_mb(self) -> None:
        from mixed_ml.eval_suite.runners import capture_engine_rss_mb

        # 1. Exact pgrep -x match with multiple PIDs picks max RSS in MB
        def fake_exact(cmd, **_kwargs):
            if cmd == ["pgrep", "-x", "MixedInputEngine"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="111\n222\n", stderr="")
            if cmd == ["ps", "-o", "rss=", "-p", "111"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="  204800\n", stderr="")
            if cmd == ["ps", "-o", "rss=", "-p", "222"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="  491520\n", stderr="")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with mock.patch("mixed_ml.eval_suite.runners.subprocess.run", side_effect=fake_exact):
            self.assertEqual(capture_engine_rss_mb(), 480.0)

        # 2. Fallback to pgrep -f when pgrep -x finds no process
        def fake_fallback(cmd, **_kwargs):
            if cmd == ["pgrep", "-x", "MixedInputEngine"]:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
            if cmd == ["pgrep", "-f", "MixedInputEngine"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="9999\n", stderr="")
            if cmd == ["ps", "-o", "rss=", "-p", "9999"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="  524288\n", stderr="")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with mock.patch("mixed_ml.eval_suite.runners.subprocess.run", side_effect=fake_fallback):
            self.assertEqual(capture_engine_rss_mb(), 512.0)

        # 3. No live process running -> gracefully returns None
        def fake_none(cmd, **_kwargs):
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

        with mock.patch("mixed_ml.eval_suite.runners.subprocess.run", side_effect=fake_none):
            self.assertIsNone(capture_engine_rss_mb())

        # 4. OSError when pgrep unavailable -> gracefully returns None
        with mock.patch("mixed_ml.eval_suite.runners.subprocess.run", side_effect=OSError("no pgrep")):
            self.assertIsNone(capture_engine_rss_mb())

    def test_tier3_engine_rss_and_cold_start_regression_gates(self) -> None:
        from mixed_ml.eval_suite import build_scorecard_markdown

        # 1. PASS case: both within +10.0% budget (and exact boundary passes)
        base = {"interaction": {"engine_rss_mb": 500.0, "first_keystroke_ms": 20.0}}
        curr_pass = {"interaction": {"engine_rss_mb": 545.0, "first_keystroke_ms": 21.8}}
        acc_pass, rt_pass = evaluate_regression_gates(base, curr_pass)
        self.assertEqual(acc_pass, [])
        gates_pass = {g.name: g for g in rt_pass}
        self.assertIn("Tier-3: Engine RSS Memory Regression", gates_pass)
        self.assertIn("Tier-3: Cold-Start First-Keystroke Regression", gates_pass)
        self.assertTrue(gates_pass["Tier-3: Engine RSS Memory Regression"].passed)
        self.assertEqual(gates_pass["Tier-3: Engine RSS Memory Regression"].level, "tier3_perf")
        self.assertTrue(gates_pass["Tier-3: Cold-Start First-Keystroke Regression"].passed)
        self.assertEqual(gates_pass["Tier-3: Cold-Start First-Keystroke Regression"].level, "tier3_perf")

        comp_pass = build_comparison(base, curr_pass, baseline_label="base.json")
        self.assertFalse(comp_pass["accuracy_review_required"])
        self.assertFalse(comp_pass["runtime_review_required"])
        md_pass = "\n".join(render_comparison_markdown(comp_pass))
        self.assertIn("| Tier-3: Engine RSS Memory Regression | `rise <= +10.0%` | 500.00->545.00 MB (+9.0%) | **PASS** |", md_pass)
        self.assertIn(
            "| Tier-3: Cold-Start First-Keystroke Regression | `rise <= max(+10.0%, +1.0 ms)` | 20.00->21.80 ms (+1.80 ms, +9.0%) | **PASS** |",
            md_pass,
        )

        curr_boundary = {"interaction": {"engine_rss_mb": 550.0, "first_keystroke_ms": 22.0}}
        _, rt_boundary = evaluate_regression_gates(base, curr_boundary)
        gates_boundary = {g.name: g for g in rt_boundary}
        self.assertTrue(gates_boundary["Tier-3: Engine RSS Memory Regression"].passed)
        self.assertTrue(gates_boundary["Tier-3: Cold-Start First-Keystroke Regression"].passed)

        # 2. Cold-start noise floor (+1.0 ms): 5.0 -> 5.8 ms (+16%, +0.8 ms) PASSES; 5.0 -> 6.5 ms (+30%, +1.5 ms) FAILS
        base_fast = {"interaction": {"engine_rss_mb": 400.0, "first_keystroke_ms": 5.0}}
        curr_jitter = {"interaction": {"engine_rss_mb": 400.0, "first_keystroke_ms": 5.8}}
        _, rt_jitter = evaluate_regression_gates(base_fast, curr_jitter)
        gates_jitter = {g.name: g for g in rt_jitter}
        self.assertTrue(gates_jitter["Tier-3: Cold-Start First-Keystroke Regression"].passed)

        curr_small_regress = {"interaction": {"engine_rss_mb": 400.0, "first_keystroke_ms": 6.5}}
        _, rt_small_regress = evaluate_regression_gates(base_fast, curr_small_regress)
        gates_small_regress = {g.name: g for g in rt_small_regress}
        self.assertFalse(gates_small_regress["Tier-3: Cold-Start First-Keystroke Regression"].passed)
        self.assertIn("REGRESSION:", gates_small_regress["Tier-3: Cold-Start First-Keystroke Regression"].actual)

        # 3. FAIL case: both RSS (+12%) and Cold-Start (+15%) regress -> runtime_review_required only (NOT accuracy)
        curr_fail = {"interaction": {"engine_rss_mb": 560.0, "first_keystroke_ms": 23.0}}
        _, rt_fail = evaluate_regression_gates(base, curr_fail)
        gates_fail = {g.name: g for g in rt_fail}
        self.assertFalse(gates_fail["Tier-3: Engine RSS Memory Regression"].passed)
        self.assertIn("REGRESSION: 500.00->560.00 MB (+12.0%)", gates_fail["Tier-3: Engine RSS Memory Regression"].actual)
        self.assertFalse(gates_fail["Tier-3: Cold-Start First-Keystroke Regression"].passed)
        self.assertIn("REGRESSION: 20.00->23.00 ms (+3.00 ms, +15.0%)", gates_fail["Tier-3: Cold-Start First-Keystroke Regression"].actual)

        comp_fail = build_comparison(base, curr_fail, baseline_label="base.json")
        self.assertFalse(comp_fail["accuracy_review_required"])
        self.assertTrue(comp_fail["runtime_review_required"])
        md_fail = build_scorecard_markdown(
            hard_gates=[],
            tracked_targets=[],
            system_order=["MixedInput (Full)"],
            static_results={},
            skipped_baselines={},
            streaming_results={},
            fluency_no_fuzzy=None,
            fluency_full=None,
            all_no_fuzzy=None,
            all_full=None,
            all_cases=[],
            session_summary=None,
            formatting_summary=None,
            noise_mode="filtered",
            comparison=comp_fail,
            interaction_summary={
                "total_cases": 1,
                "total_keystrokes": 4,
                "cold_handshake_ms": 10.0,
                "first_keystroke_ms": 23.0,
                "engine_rss_mb": 560.0,
            },
        )
        self.assertIn("| Engine RSS (MB) | 560.00 MB |", md_fail)
        self.assertIn("| Tier-3: Engine RSS Memory Regression | `rise <= +10.0%` |", md_fail)
        self.assertIn("| Tier-3: Cold-Start First-Keystroke Regression | `rise <= max(+10.0%, +1.0 ms)` |", md_fail)
        self.assertIn("**RUNTIME NOTICE**", md_fail)
        self.assertNotIn("ACCURACY REVIEW REQUIRED", md_fail)

        # 4. Missing / None / non-positive interaction metrics gracefully omit gates & Engine RSS row
        base_missing = {"interaction": {"engine_rss_mb": None, "first_keystroke_ms": 0.0}}
        self.assertEqual(evaluate_regression_gates(base_missing, curr_fail), ([], []))
        self.assertEqual(evaluate_regression_gates({}, curr_fail), ([], []))

        md_no_rss = build_scorecard_markdown(
            hard_gates=[],
            tracked_targets=[],
            system_order=["MixedInput (Full)"],
            static_results={},
            skipped_baselines={},
            streaming_results={},
            fluency_no_fuzzy=None,
            fluency_full=None,
            all_no_fuzzy=None,
            all_full=None,
            all_cases=[],
            session_summary=None,
            formatting_summary=None,
            noise_mode="filtered",
            interaction_summary={
                "total_cases": 1,
                "total_keystrokes": 4,
                "cold_handshake_ms": 10.0,
                "first_keystroke_ms": 8.0,
                "engine_rss_mb": None,
            },
        )
        self.assertIn("Real Mach XPC Interaction Benchmark", md_no_rss)
        self.assertNotIn("Engine RSS (MB)", md_no_rss)

    def test_local_replay_archives_aggregate_only_without_plaintext_case_outcomes(self) -> None:
        sentinel_expected = "绝密私人句子_SENTINEL_EXPECTED_9182"
        sentinel_predicted = "绝密私人预测_SENTINEL_PREDICTED_9182"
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
            heldout_ds.write_text('{"id":"h1","raw_code":"nihc","expected":"你好"}\n', encoding="utf-8")
            replay_ds = tmp / "personal_replay.jsonl"
            replay_ds.write_text(
                json.dumps({"id": "p1", "raw_code": "nihc", "expected": sentinel_expected}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            sessions_ds = tmp / "sessions.jsonl"
            sessions_ds.write_text('{"id":"s1","steps":[]}\n', encoding="utf-8")
            formatting_ds = tmp / "formatting.jsonl"
            formatting_ds.write_text('{"id":"f1","expected":"a"}\n', encoding="utf-8")

            def fake_subproc(cmd, **_kwargs):
                if "--help" in cmd:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout="--mode --lexicon-bin --scheme --dataset --models-dir --output --summary-json --no-fuzzy",
                        stderr="",
                    )
                ds_arg = Path(cmd[cmd.index("--dataset") + 1]) if "--dataset" in cmd else None
                if "--output" in cmd:
                    out_p = Path(cmd[cmd.index("--output") + 1])
                    if ds_arg == replay_ds:
                        out_p.write_text(
                            json.dumps(
                                {
                                    "id": "p1",
                                    "predicted": sentinel_predicted,
                                    "top_candidates": [sentinel_predicted],
                                    "exact": False,
                                    "latency_ms": 5.0,
                                },
                                ensure_ascii=False,
                            ) + "\n",
                            encoding="utf-8",
                        )
                    else:
                        out_p.write_text(
                            json.dumps({"id": "h1", "predicted": "你好", "top_candidates": ["你好"], "exact": True, "latency_ms": 5.0}, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                if "--summary-json" in cmd:
                    sum_p = Path(cmd[cmd.index("--summary-json") + 1])
                    mode = cmd[cmd.index("--mode") + 1]
                    if mode == "streaming":
                        payload = {"total_cases": 1, "total_keystrokes": 4, "preedit_fidelity": 1.0, "prefix_stability": 1.0, "candidate_monotonicity": 1.0, "keystroke_p50_us": 5000.0, "keystroke_p95_us": 6000.0, "keystroke_p99_us": 7000.0}
                    elif mode == "session":
                        payload = {"total": 1, "passed": 1, "pass_rate": 1.0, "categories": {}}
                    elif mode == "formatting":
                        payload = {"total": 1, "passed": 1, "pass_rate": 1.0, "categories": {}}
                    else:
                        payload = {"total": 1, "top1": 1 if ds_arg != replay_ds else 0, "top5": 1, "p50_ms": 5.0, "p95_ms": 6.0}
                    sum_p.write_text(json.dumps(payload), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            out_md = tmp / "out.md"
            out_json = tmp / "out.json"
            with mock.patch("mixed_ml.eval_suite.runners.subprocess.run", side_effect=fake_subproc), mock.patch(
                "mixed_ml.eval_suite.models.DEFAULT_STATIC_DATASETS", [("benchmark_heldout", heldout_ds)]
            ):
                rc = main([
                    "--profile", "quick",
                    "--bench-bin", str(bench_bin),
                    "--lexicon-bin", str(lexicon_bin),
                    "--scheme", str(scheme),
                    "--models-dir", str(models_dir),
                    "--streaming-dataset", str(heldout_ds),
                    "--fluency-dataset", str(tmp / "missing_fl.jsonl"),
                    "--sessions-dataset", str(sessions_ds),
                    "--formatting-dataset", str(formatting_ds),
                    "--local-replay", str(replay_ds),
                    "--no-archive",
                    "--output", str(out_md),
                    "--json-output", str(out_json),
                ])
            self.assertEqual(rc, 0)
            json_raw = out_json.read_text(encoding="utf-8")
            md_raw = out_md.read_text(encoding="utf-8")
            payload = json.loads(json_raw)
            self.assertIn("local_personal_replay (cold-start)", payload["static"])
            self.assertNotIn("local_personal_replay (cold-start)", payload.get("case_outcomes") or {})
            self.assertNotIn(sentinel_expected, json_raw)
            self.assertNotIn(sentinel_predicted, json_raw)
            self.assertNotIn(sentinel_expected, md_raw)
            self.assertNotIn(sentinel_predicted, md_raw)

    def test_no_neural_strict_passes_when_lexicon_latency_slow_and_strict_runtime_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bench_bin = tmp / "mixed-bench"
            bench_bin.write_text("", encoding="utf-8")
            lexicon_bin = tmp / "lexicon.bin"
            lexicon_bin.write_text("", encoding="utf-8")
            scheme = tmp / "xiaohe.json"
            scheme.write_text("{}", encoding="utf-8")
            heldout_ds = tmp / "heldout.jsonl"
            heldout_ds.write_text('{"id":"1","raw_code":"nihc","expected":"你好"}\n', encoding="utf-8")
            sessions_ds = tmp / "sessions.jsonl"
            sessions_ds.write_text('{"id":"s1","steps":[]}\n', encoding="utf-8")
            formatting_ds = tmp / "formatting.jsonl"
            formatting_ds.write_text('{"id":"f1","expected":"a"}\n', encoding="utf-8")

            def fake_subproc(cmd, **_kwargs):
                if "--help" in cmd:
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="--mode --lexicon-bin --scheme --dataset --output --summary-json", stderr=""
                    )
                if "--output" in cmd:
                    Path(cmd[cmd.index("--output") + 1]).write_text(
                        json.dumps({"id": "1", "predicted": "你好", "top_candidates": ["你好"], "exact": True, "latency_ms": 1.0}) + "\n",
                        encoding="utf-8",
                    )
                if "--summary-json" in cmd:
                    sum_p = Path(cmd[cmd.index("--summary-json") + 1])
                    mode = cmd[cmd.index("--mode") + 1]
                    if mode == "streaming":
                        # Exceeds lexicon-only 0.25 ms P95 budget (0.50 ms), but all accuracy gates pass
                        payload = {
                            "total_cases": 1,
                            "total_keystrokes": 4,
                            "preedit_fidelity": 1.0,
                            "preedit_fidelity_hits": 4,
                            "prefix_stability": 1.0,
                            "candidate_monotonicity": 1.0,
                            "monotonic_hits": 4,
                            "keystroke_p50_us": 200.0,
                            "keystroke_p95_us": 500.0,
                            "keystroke_p99_us": 800.0,
                        }
                    elif mode == "session":
                        payload = {"total": 10, "passed": 10, "pass_rate": 1.0, "categories": {}}
                    elif mode == "formatting":
                        payload = {"total": 10, "passed": 10, "pass_rate": 1.0, "categories": {}}
                    else:
                        payload = {"total": 1, "top1": 1, "top5": 1, "cn_target_total": 1, "cn_hijack_fp": 0, "p50_ms": 0.2, "p95_ms": 0.5}
                    sum_p.write_text(json.dumps(payload), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            base_argv = [
                "--profile", "quick",
                "--no-neural",
                "--bench-bin", str(bench_bin),
                "--lexicon-bin", str(lexicon_bin),
                "--scheme", str(scheme),
                "--streaming-dataset", str(heldout_ds),
                "--fluency-dataset", str(tmp / "missing_fl.jsonl"),
                "--sessions-dataset", str(sessions_ds),
                "--formatting-dataset", str(formatting_ds),
                "--no-archive",
            ]
            out_md = tmp / "lex.md"
            out_json = tmp / "lex.json"
            with mock.patch("mixed_ml.eval_suite.runners.subprocess.run", side_effect=fake_subproc), mock.patch(
                "mixed_ml.eval_suite.models.DEFAULT_STATIC_DATASETS", [("benchmark_heldout", heldout_ds)]
            ):
                rc_strict = main([*base_argv, "--strict", "--output", str(out_md), "--json-output", str(out_json)])
                rc_strict_rt = main([*base_argv, "--strict-runtime", "--output", str(tmp / "lex2.md"), "--json-output", str(tmp / "lex2.json")])

            self.assertEqual(rc_strict, 0)
            self.assertEqual(rc_strict_rt, 1)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            hard_names = {g["name"] for g in payload["hard_gates"]}
            rt_names = {g["name"] for g in payload["runtime_gates"]}
            self.assertNotIn("Streaming Latency (Lexicon-Only)", hard_names)
            self.assertIn("Streaming Latency (Lexicon-Only)", rt_names)
            self.assertIn("Per-Keystroke Latency P95", rt_names)
            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("## Runtime Appendix (Non-Blocking for Accuracy)", md_text)
            self.assertLess(md_text.index("## Runtime Appendix"), md_text.index("Streaming Latency (Lexicon-Only)"))

    def test_comparison_splits_accuracy_vs_runtime_flags_banners_tables_and_legacy_archive(self) -> None:
        base = {
            "static": {
                "benchmark_heldout": {
                    "MixedInput (Full)": {
                        "total": 100,
                        "top1": 80,
                        "case_insensitive_top1": 85,
                        "cer": 0.05,
                        "cn_target_total": 50,
                        "cn_hijack_fp": 0,
                        "p50_ms": 6.0,
                        "p95_ms": 8.0,
                    }
                }
            },
            "interaction": {"engine_rss_mb": 400.0, "first_keystroke_ms": 10.0},
        }
        runtime_only_regress = {
            "static": {
                "benchmark_heldout": {
                    "MixedInput (Full)": {
                        "total": 100,
                        "top1": 80,
                        "case_insensitive_top1": 85,
                        "cer": 0.05,
                        "cn_target_total": 50,
                        "cn_hijack_fp": 0,
                        "p50_ms": 7.5,
                        "p95_ms": 11.0,  # +37.5% latency regression
                    }
                }
            },
            "interaction": {"engine_rss_mb": 460.0, "first_keystroke_ms": 15.0},
        }

        comp_rt = build_comparison(base, runtime_only_regress, baseline_label="old_archive.json")
        self.assertFalse(comp_rt["accuracy_review_required"])
        self.assertTrue(comp_rt["runtime_review_required"])
        md_rt = "\n".join(render_comparison_markdown(comp_rt))
        self.assertNotIn("ACCURACY REVIEW REQUIRED", md_rt)
        self.assertIn("RUNTIME NOTICE", md_rt)
        self.assertIn("| Slice | Top-1 / Pass / Stability | CI-Top1 | CER |", md_rt)
        self.assertNotIn("| Slice | Top-1 / Pass / Stability | CI-Top1 | CER | P50 | P95 |", md_rt)
        self.assertIn("### Runtime Latency Delta", md_rt)
        self.assertIn("| Slice | P50 | P95 |", md_rt)

        # Older archived comparison dict lacking split keys still renders cleanly
        legacy_comp = {
            "baseline": "legacy.json",
            "rows": [
                {
                    "metric": "Dim 1 · `benchmark_heldout`",
                    "top1": (80.0, 79.0),
                    "ci_top1": (85.0, 84.0),
                    "cer": (0.05, 0.06),
                    "p50_ms": (6.0, 6.2),
                    "p95_ms": (8.0, 9.5),
                }
            ],
            "regression_checks": [
                {"name": "Tier-2: Dev Top-1 Regression", "rule": "delta >= -0.50 pp", "actual": "REGRESSION", "passed": False, "level": "tier2_quality"},
                {"name": "Tier-3: P95 Latency Regression", "rule": "rise <= +10.0%", "actual": "REGRESSION", "passed": False, "level": "tier3_perf"},
            ],
            "review_required": True,
        }
        legacy_md = "\n".join(render_comparison_markdown(legacy_comp))
        self.assertIn("ACCURACY REVIEW REQUIRED", legacy_md)
        self.assertIn("RUNTIME NOTICE", legacy_md)
        self.assertIn("### Runtime Latency Delta", legacy_md)

    def test_scorecard_runtime_appendix_separation_and_no_latency_in_accuracy_tables(self) -> None:
        from mixed_ml.eval_suite import StaticSystemMetrics, build_scorecard_markdown
        from mixed_ml.eval_suite.models import GateResult

        static_m = StaticSystemMetrics(
            system="MixedInput (Full)",
            dataset="benchmark_heldout",
            total=10,
            top1=9,
            top5=10,
            cn_target_total=5,
            cn_hijack_fp=0,
            p50_ms=4.2,
            p95_ms=6.5,
            case_insensitive_top1=9,
            cer=0.02,
        )
        streaming_m = {
            "total_cases": 10,
            "total_keystrokes": 40,
            "preedit_fidelity": 1.0,
            "prefix_stability": 0.9,
            "even_to_odd_stability": 0.9,
            "candidate_monotonicity": 1.0,
            "keystroke_p50_us": 5000.0,
            "keystroke_p95_us": 7000.0,
            "keystroke_p99_us": 8000.0,
            "neural_stage_timings": {
                "stage1_ane_p50_us": 2000.0,
                "stage1_ane_p95_us": 2800.0,
                "stage1_beam_p50_us": 500.0,
                "stage1_beam_p95_us": 700.0,
                "fallback_wait_p50_us": 100.0,
                "sanitize_merge_p50_us": 120.0,
                "rescorer_p50_us": 2100.0,
                "rescorer_p95_us": 3000.0,
                "post_rank_p50_us": 80.0,
                "post_rank_p95_us": 120.0,
                "prefix_p50_us": 90.0,
                "prefix_p95_us": 140.0,
            },
        }
        md = build_scorecard_markdown(
            hard_gates=[GateResult("Preedit Fidelity", "== 100.0%", "100.00%", True, level="hard")],
            tracked_targets=[GateResult("Session Learning / Forgetting", ">= 95.0%", "96.0%", True, level="tracked")],
            runtime_gates=[GateResult("Per-Keystroke Latency P95", "<= 8.00 ms", "P95=7.00 ms", True, level="tracked")],
            system_order=["MixedInput (Full)"],
            static_results={"benchmark_heldout": {"MixedInput (Full)": static_m}},
            skipped_baselines={},
            streaming_results={"MixedInput (Full)": streaming_m},
            fluency_no_fuzzy=None,
            fluency_full=static_m,
            all_no_fuzzy=None,
            all_full=None,
            all_cases=[],
            session_summary=None,
            formatting_summary=None,
            noise_mode="filtered",
            sealed_ood_summary={
                "dataset": "benchmark_sealed_ood",
                "overall": {"MixedInput (Full)": {"total": 10, "top1": 8, "case_insensitive_top1": 8, "top5": 9, "cer": 0.04, "cn_target_total": 4, "cn_hijack_fp": 0, "p50_ms": 5.0, "p95_ms": 7.0}},
            },
            paragraph_summary={
                "total_paragraphs": 2,
                "total_sentences": 6,
                "first_sentence_total": 2,
                "first_sentence_real_top1": 2,
                "followup_sentence_total": 4,
                "followup_sentence_real_top1": 3,
                "followup_sentence_oracle_top1": 4,
                "real_top1": 5,
                "real_ci_top1": 5,
                "real_top5": 6,
                "real_cer": 0.02,
                "oracle_top1": 6,
                "oracle_ci_top1": 6,
                "oracle_top5": 6,
                "oracle_cer": 0.0,
                "p50_ms": 5.5,
                "p95_ms": 8.0,
            },
            external_cs_summary={
                "conversion_stats": [{"name": "lfang1_cs", "source_rows": 10, "converted": 10}],
                "variants": ["MixedInput (Full)"],
                "results": {
                    "lfang1_cs": {
                        "MixedInput (Full)": {"total": 10, "top1": 8, "case_insensitive_top1": 8, "top5": 9, "cer": 0.03, "cn_target_total": 0, "cn_hijack_fp": 0, "p50_ms": 6.0, "p95_ms": 9.0}
                    }
                },
            },
            interaction_summary={"total_cases": 1, "total_keystrokes": 4, "cold_handshake_ms": 10.0, "first_keystroke_ms": 8.0},
        )

        appendix_idx = md.index("## Runtime Appendix (Non-Blocking for Accuracy)")
        accuracy_part = md[:appendix_idx]
        runtime_part = md[appendix_idx:]

        self.assertNotIn("P50 / P95", accuracy_part)
        self.assertNotIn("KS P50 / P95 / P99", accuracy_part)
        self.assertNotIn("Real Mach XPC Interaction Benchmark", accuracy_part)
        self.assertNotIn("Neural Stage Latency Breakdown", accuracy_part)
        self.assertIn("Real Mach XPC Interaction Benchmark", runtime_part)
        self.assertIn("Neural Stage Latency Breakdown", runtime_part)
        self.assertIn("Per-Keystroke Latency P95", runtime_part)
        self.assertIn("Decode & Streaming Latency Summary", runtime_part)

    def test_instrumented_static_runs_excluded_from_tier3_latency_gates(self) -> None:
        from mixed_ml.eval_suite.models import compute_static_from_predictions

        cases = [{"id": "c1", "category": "cat", "expected": "你好"}]
        preds = {"c1": {"id": "c1", "predicted": "你好", "top_candidates": ["你好"], "exact": True, "latency_ms": 42.0}}
        traced_m = compute_static_from_predictions(
            "MixedInput (Full)",
            "benchmark_heldout",
            cases,
            preds,
            summary_json={"total": 1, "top1": 1, "top5": 1, "instrumentation_active": True},
        )
        self.assertTrue(traced_m.instrumentation_active)
        self.assertIsNone(traced_m.p50_ms)
        self.assertIsNone(traced_m.p95_ms)

        # Even if a traced summary also carries a contaminated numeric p95_ms, Tier-3 skips it
        base = {
            "static": {
                "benchmark_heldout": {
                    "MixedInput (Full)": {"total": 10, "top1": 9, "cer": 0.02, "p50_ms": 5.0, "p95_ms": 8.0}
                }
            }
        }
        curr_traced = {
            "static": {
                "benchmark_heldout": {
                    "MixedInput (Full)": {
                        "total": 10,
                        "top1": 9,
                        "cer": 0.02,
                        "instrumentation_active": True,
                        "p50_ms": 25.0,
                        "p95_ms": 45.0,
                    }
                }
            }
        }
        acc_gates, rt_gates = evaluate_regression_gates(base, curr_traced)
        self.assertTrue(all(g.passed for g in acc_gates))
        self.assertEqual(rt_gates, [])
        comp = build_comparison(base, curr_traced, baseline_label="base.json")
        self.assertFalse(comp["accuracy_review_required"])
        self.assertFalse(comp["runtime_review_required"])
        self.assertEqual(comp["runtime_rows"], [])


if __name__ == "__main__":
    unittest.main()
