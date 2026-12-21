import json
import sys
import tempfile
import unittest
from pathlib import Path

from mixed_ml.eval.report import (
    build_report_payload,
    compare_reports,
    evaluate_gates,
    render_markdown,
    summarize_rows,
)
from mixed_ml.eval.runner import (
    RunnerConfig,
    _validate_runner_paths,
    append_asset_args,
    build_bench_command,
    build_streaming_bench_command,
    check_aa_determinism,
    prepare_fluency_slice_jsonl,
    prepare_streaming_slice_jsonl,
    run_subprocess_cmd,
    split_jsonl_shards,
)


def _row(
    doc_id: str,
    *,
    clause_index: int = 0,
    slice_name: str = "wild",
    expected: str = "测试句子",
    target_chars: int = 4,
    extra_actions: int = 0,
    outcome: str = "one_shot_top1",
    cn_target: bool = True,
    cn_hijack_fp: bool = False,
    normalization_fixes: int = 0,
    decodes: int = 1,
    decode_ms: float = 10.0,
    top1: str = "测试句子",
):
    return {
        "doc_id": doc_id,
        "clause_index": clause_index,
        "slice": slice_name,
        "category": "pure_chinese",
        "expected": expected,
        "target_chars": target_chars,
        "extra_actions": extra_actions,
        "outcome": outcome,
        "cn_target": cn_target,
        "cn_hijack_fp": cn_hijack_fp,
        "normalization_fixes": normalization_fixes,
        "initial_top1_exact": top1 == expected,
        "initial_first_page": [top1],
        "decodes": decodes,
        "decode_ms": decode_ms,
    }


def _fp(dataset_sha: str, workers: int = 2):
    return {
        "profile": "dev",
        "git_commit": "abcdef1234567890",
        "git_dirty": False,
        "environment": {"hardware_model": "Mac", "macos_version": "26.0", "python_version": "3.13"},
        "config": {"neural_enabled": True, "noise_mode": "filtered", "strict_assets": True, "workers": workers, "sealed": False},
        "assets_sha256": {"lexicon_bin": "111122223333", "models_manifest": "aaaabbbbcccc"},
        "dataset": {"path": "dev.jsonl", "sha256": dataset_sha},
        "diagnostics": None,
    }


class RunnerHelpersTests(unittest.TestCase):
    def test_split_jsonl_shards_preserves_order_and_balances_clauses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "docs.jsonl"
            docs = [
                {"doc_id": "p1", "clauses": [{"expected": "a"}, {"expected": "b"}, {"expected": "c"}, {"expected": "d"}]},
                {"doc_id": "s1", "clauses": [{"expected": "e"}]},
                {"doc_id": "s2", "clauses": [{"expected": "f"}]},
                {"doc_id": "s3", "clauses": [{"expected": "g"}]},
                {"doc_id": "s4", "clauses": [{"expected": "h"}]},
            ]
            ds.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")
            shards = split_jsonl_shards(ds, workers=2, work_dir=root)
            self.assertEqual(len(shards), 2)
            merged_ids = [json.loads(line)["doc_id"] for p in shards for line in p.read_text().splitlines()]
            self.assertEqual(merged_ids, [d["doc_id"] for d in docs])
            # Shard 0 should hold the 4-clause paragraph; shard 1 holds the 4 single-clause docs.
            shard0_clauses = sum(len(json.loads(l)["clauses"]) for l in shards[0].read_text().splitlines())
            shard1_clauses = sum(len(json.loads(l)["clauses"]) for l in shards[1].read_text().splitlines())
            self.assertEqual((shard0_clauses, shard1_clauses), (4, 4))

    def test_check_aa_determinism_ignores_only_decode_ms(self):
        a = [_row("d1", decode_ms=9.1), _row("d2", decode_ms=12.4)]
        b = [_row("d1", decode_ms=15.8), _row("d2", decode_ms=8.0)]
        self.assertTrue(check_aa_determinism(a, b)["identical"])

        c = [_row("d1", decode_ms=9.1), _row("d2", decode_ms=8.0, top1="差异候选")]
        res = check_aa_determinism(a, c)
        self.assertFalse(res["identical"])
        self.assertEqual(res["mismatched_clauses"], 1)
        self.assertEqual(res["examples"][0]["diff_keys"], ["initial_first_page", "initial_top1_exact"])

    def test_build_bench_command_respects_flags(self):
        cfg = RunnerConfig(
            bench_bin=Path("/bin/bench"),
            lexicon_bin=Path("/tmp/lex.bin"),
            scheme=Path("/tmp/xiaohe.json"),
            models_dir=None,
            hotwords=None,
            workspace_noise=None,
            strict_assets=True,
            sealed=True,
        )
        cmd = build_bench_command(cfg, Path("/tmp/ds.jsonl"), Path("/tmp/out.jsonl"), Path("/tmp/sum.json"))
        self.assertIn("--mode", cmd)
        self.assertIn("replay", cmd)
        self.assertIn("--sealed", cmd)
        self.assertNotIn("--models-dir", cmd)
        self.assertNotIn("--strict-assets", cmd)

    def test_append_asset_args_and_validate_runner_paths_and_subprocess_cmd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hw = root / "hotwords.yaml"
            noise = root / "noise.txt"
            models = root / "models"
            hw.write_text("foo\n", encoding="utf-8")
            noise.write_text("bar\n", encoding="utf-8")
            models.mkdir()

            cmd = append_asset_args(
                ["bench"],
                models_dir=models,
                hotwords=hw,
                workspace_noise=noise,
                noise_mode="naive",
                strict_assets=True,
                sealed=False,
            )
            self.assertEqual(
                cmd,
                [
                    "bench",
                    "--models-dir", str(models),
                    "--hotwords", str(hw),
                    "--workspace-noise", str(noise),
                    "--noise-mode", "naive",
                    "--strict-assets",
                ],
            )

            bench = root / "mixed-bench"
            lex = root / "lexicon.bin"
            scheme = root / "xiaohe.json"
            ds = root / "ds.jsonl"
            for p in (bench, lex, scheme, ds):
                p.write_text("x", encoding="utf-8")

            cfg = RunnerConfig(bench_bin=bench, lexicon_bin=lex, scheme=scheme, models_dir=models)
            _validate_runner_paths(ds, cfg)

            bad_cfg = RunnerConfig(bench_bin=bench, lexicon_bin=lex, scheme=scheme, models_dir=root / "missing_models")
            with self.assertRaises(FileNotFoundError) as ctx:
                _validate_runner_paths(ds, bad_cfg)
            self.assertIn("models_dir not found", str(ctx.exception))

        rc, out, err = run_subprocess_cmd([sys.executable, "-c", "import sys; print('ok'); print('warn', file=sys.stderr)"], timeout=5.0)
        self.assertEqual(rc, 0)
        self.assertEqual(out.strip(), "ok")
        self.assertEqual(err.strip(), "warn")

    def test_build_streaming_bench_command_and_slice_prep(self):
        cfg = RunnerConfig(
            bench_bin=Path("/bin/bench"),
            lexicon_bin=Path("/tmp/lex.bin"),
            scheme=Path("/tmp/xiaohe.json"),
            models_dir=None,
            hotwords=None,
            workspace_noise=None,
        )
        cmd = build_streaming_bench_command(cfg, Path("/tmp/s.jsonl"), Path("/tmp/out.jsonl"), Path("/tmp/sum.json"))
        self.assertIn("--mode", cmd)
        self.assertIn("streaming", cmd)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs_path = root / "dev.jsonl"
            docs = [
                {
                    "doc_id": "p1",
                    "app_prior": "balanced",
                    "preceding_context": "开头",
                    "setup": {"topic_history": ["Swift"]},
                    "clauses": [
                        {"expected": "第一句", "raw_code": "diyiju", "category": "paragraph"},
                        {"expected": "第二句", "raw_code": "dierju", "category": "paragraph"},
                    ],
                },
                {
                    "doc_id": "s1",
                    "app_prior": "englishHeavy",
                    "preceding_context": "",
                    "setup": {},
                    "clauses": [{"expected": "第三句", "raw_code": "disaju", "category": "mixed"}],
                },
            ]
            docs_path.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs) + "\n", encoding="utf-8")

            out_stream = root / "stream.jsonl"
            count = prepare_streaming_slice_jsonl(docs_path, out_stream, max_clauses=2)
            self.assertEqual(count, 2)
            items = [json.loads(l) for l in out_stream.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(items[0]["id"], "p1#0")
            self.assertEqual(items[0]["context"], "开头")
            self.assertEqual(items[0]["topic_history"], ["Swift"])
            self.assertEqual(items[1]["id"], "p1#1")
            self.assertEqual(items[1]["context"], "开头第一句")

            fluency_src = root / "fluency.jsonl"
            fluency_rows = [
                {"id": f"c{i}", "category": "cat_a" if i < 3 else "cat_b", "context": "ctx", "raw_code": "ceui", "expected": f"测试{i}"}
                for i in range(6)
            ]
            fluency_src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in fluency_rows) + "\n", encoding="utf-8")
            out_fluency = root / "fluency_slice.jsonl"
            f_count = prepare_fluency_slice_jsonl(fluency_src, out_fluency, max_clauses=4, seed=42)
            self.assertEqual(f_count, 4)
            sampled = [json.loads(l) for l in out_fluency.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(all(d["slice"] == "fluency" for d in sampled))
            cats = {d["clauses"][0]["category"] for d in sampled}
            self.assertEqual(cats, {"cat_a", "cat_b"})


class ReportAndCompareTests(unittest.TestCase):
    def test_summarize_and_dev_guardrail_pass(self):
        rows = [_row(f"d{i}", slice_name="cn_guard" if i < 200 else "wild") for i in range(400)]
        summary = summarize_rows(rows)
        self.assertEqual(summary["documents"], 400)
        self.assertEqual(summary["ea_per_100c"], 0.0)
        self.assertEqual(summary["cn_hijack_fp"], 0)
        self.assertLess(summary["cn_hijack_ucb95"], 0.01)
        self.assertEqual(set(summary["slices"].keys()), {"cn_guard", "wild"})

        report = build_report_payload(profile="dev", rows=rows, wall_seconds=12.3, fingerprint=_fp("sha_a"), policy={"page_size": 7})
        self.assertTrue(report["passed"])
        md = render_markdown(report)
        self.assertIn("MixedInput Evaluation (`dev`) — **PASS**", md)
        self.assertIn("Diagnostic Slices (not gated)", md)

    def test_compare_refuses_mismatched_dataset_hash(self):
        rows = [_row(f"d{i}") for i in range(20)]
        base = build_report_payload(profile="dev", rows=rows, wall_seconds=1.0, fingerprint=_fp("sha_old"), policy={})
        cur = build_report_payload(profile="dev", rows=rows, wall_seconds=1.0, fingerprint=_fp("sha_new"), policy={})
        with self.assertRaises(ValueError):
            compare_reports(base, cur, n_resamples=100)

    def test_compare_detects_improvement_and_regression_and_renders_movers(self):
        base_rows = [_row(f"d{i}", extra_actions=2, outcome="prefix_steps") for i in range(400)]
        better_rows = [_row(f"d{i}", extra_actions=0, outcome="one_shot_top1") for i in range(400)]
        worse_rows = [_row(f"d{i}", extra_actions=6, outcome="unreachable") for i in range(400)]

        base = build_report_payload(profile="dev", rows=base_rows, wall_seconds=1.0, fingerprint=_fp("sha_same"), policy={})
        better = build_report_payload(profile="dev", rows=better_rows, wall_seconds=1.0, fingerprint=_fp("sha_same"), policy={})
        worse = build_report_payload(profile="dev", rows=worse_rows, wall_seconds=1.0, fingerprint=_fp("sha_same"), policy={})

        cmp_better = compare_reports(base, better, n_resamples=300)
        self.assertEqual(cmp_better["ea_per_100c"]["verdict"], "improved")
        self.assertEqual(cmp_better["improved_clauses"], 400)
        rep_better = build_report_payload(
            profile="dev", rows=better_rows, wall_seconds=1.0, fingerprint=_fp("sha_same"), policy={}, comparison=cmp_better
        )
        self.assertTrue(rep_better["passed"])
        md = render_markdown(rep_better)
        self.assertIn("Top Clause Movers", md)
        self.assertIn("**improved**", md)

        cmp_worse = compare_reports(base, worse, n_resamples=300)
        self.assertEqual(cmp_worse["ea_per_100c"]["verdict"], "regressed")
        self.assertEqual(cmp_worse["unreachable_pp"]["verdict"], "regressed")
        rep_worse = build_report_payload(
            profile="dev", rows=worse_rows, wall_seconds=1.0, fingerprint=_fp("sha_same"), policy={}, comparison=cmp_worse
        )
        self.assertFalse(rep_worse["passed"])

    def test_profile_test_gates_aa_and_smoke_collapse(self):
        rows = [_row(f"d{i}", extra_actions=4) for i in range(50)]
        rep_ok = build_report_payload(
            profile="test",
            rows=rows,
            wall_seconds=10.0,
            fingerprint=_fp("sha_smoke", workers=1),
            policy={},
            aa_check={"identical": True, "total_clauses": 50, "mismatched_clauses": 0, "examples": []},
            smoke_baseline_ea=100.0,
        )
        self.assertTrue(rep_ok["passed"])

        rep_bad = build_report_payload(
            profile="test",
            rows=rows,
            wall_seconds=10.0,
            fingerprint=_fp("sha_smoke", workers=1),
            policy={},
            aa_check={"identical": True, "total_clauses": 50, "mismatched_clauses": 0, "examples": []},
            smoke_baseline_ea=50.0,  # 100.0 > 1.5 * 50.0 -> collapse
        )
        self.assertFalse(rep_bad["passed"])

    def test_diagnostic_slices_rendering_and_backwards_compat(self):
        rows = [_row(f"d{i}") for i in range(10)]
        # Backwards compatible when diagnostic_slices is omitted.
        rep_plain = build_report_payload(profile="dev", rows=rows, wall_seconds=1.0, fingerprint=_fp("sha_d"), policy={})
        self.assertIsNone(rep_plain["diagnostics_slices"])
        md_plain = render_markdown(rep_plain)
        self.assertNotIn("## Diagnostics (not gated)", md_plain)

        diag = {
            "streaming": {
                "name": "streaming",
                "gated": False,
                "skipped": False,
                "workers": 1,
                "wall_seconds": 12.5,
                "total_cases": 200,
                "total_keystrokes": 1800,
                "flicker_rate": 0.042,
                "harmful_flicker_rate": 0.011,
                "prefix_stability": 0.958,
                "even_to_odd_stability": 0.941,
                "candidate_monotonicity": 1.0,
                "keystroke_p50_ms": 9.12,
                "keystroke_p95_ms": 14.34,
                "keystroke_p99_ms": 18.56,
            },
            "fluency": {
                "name": "fluency",
                "gated": False,
                "skipped": False,
                "workers": 1,
                "wall_seconds": 8.2,
                "clauses": 200,
                "ea_per_100c": 22.5,
                "one_shot_top1_rate": 0.72,
                "first_page_rate": 0.85,
                "unreachable_rate": 0.03,
                "cn_targets": 120,
                "cn_hijack_fp": 0,
                "categories": {
                    "fuzzy_shuangpin_transpose": {
                        "clauses": 28,
                        "ea_per_100c": 24.0,
                        "one_shot_top1_rate": 0.70,
                        "unreachable_rate": 0.04,
                    }
                },
            },
        }
        rep_diag = build_report_payload(
            profile="dev", rows=rows, wall_seconds=21.7, fingerprint=_fp("sha_d"), policy={}, diagnostic_slices=diag
        )
        self.assertEqual(rep_diag["diagnostics_slices"], diag)
        md_diag = render_markdown(rep_diag)
        self.assertIn("## Diagnostics (not gated)", md_diag)
        self.assertIn("4.20%", md_diag)
        self.assertIn("9.120", md_diag)
        self.assertIn("14.340", md_diag)
        self.assertIn("fuzzy_shuangpin_transpose", md_diag)

        # Skipped diagnostics render cleanly without failing gates.
        rep_skip = build_report_payload(
            profile="dev",
            rows=rows,
            wall_seconds=1.0,
            fingerprint=_fp("sha_d"),
            policy={},
            diagnostic_slices={
                "streaming": {"name": "streaming", "gated": False, "skipped": True, "reason": "no clauses"},
                "fluency": {"name": "fluency", "gated": False, "skipped": True, "reason": "missing file"},
            },
        )
        md_skip = render_markdown(rep_skip)
        self.assertIn("skipped (no clauses)", md_skip)
        self.assertIn("skipped (missing file)", md_skip)

    def test_evaluate_gates_require_baseline_for_dev_and_test(self):
        dev_rows = [_row(f"d{i}") for i in range(400)]
        dev_summary = summarize_rows(dev_rows)
        checks_dev, passed_dev = evaluate_gates(
            "dev",
            dev_summary,
            comparison=None,
            require_baseline=True,
            baseline_hint="ml/artifacts/eval/dev_baseline.json",
        )
        self.assertFalse(passed_dev)
        failed_dev = [c for c in checks_dev if not c["passed"]]
        self.assertEqual([c["name"] for c in failed_dev], ["Baseline Required"])
        self.assertIn("--pin-baseline --no-compare", failed_dev[0]["actual"])

        test_rows = [_row(f"d{i}", extra_actions=2) for i in range(50)]
        test_summary = summarize_rows(test_rows)
        aa_ok = {"identical": True, "total_clauses": 50, "mismatched_clauses": 0, "examples": []}
        checks_test, passed_test = evaluate_gates(
            "test",
            test_summary,
            aa_check=aa_ok,
            smoke_baseline_ea=None,
            require_baseline=True,
        )
        self.assertFalse(passed_test)
        failed_test = [c for c in checks_test if not c["passed"]]
        self.assertEqual([c["name"] for c in failed_test], ["Baseline Required"])

        # When valid baseline is provided, require_baseline=True passes normally.
        checks_test_ok, passed_test_ok = evaluate_gates(
            "test",
            test_summary,
            aa_check=aa_ok,
            smoke_baseline_ea=50.0,
            require_baseline=True,
        )
        self.assertTrue(passed_test_ok)
        self.assertNotIn("Baseline Required", [c["name"] for c in checks_test_ok])


if __name__ == "__main__":
    unittest.main()
