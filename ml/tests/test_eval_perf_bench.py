import json
import tempfile
import unittest
from pathlib import Path

from mixed_ml.eval.perf_bench import (
    PreconditionResult,
    build_interaction_command,
    check_perf_preconditions,
    compare_perf_runs,
    prepare_interaction_dataset,
    render_perf_markdown,
    run_perf_bench,
    summarize_distribution,
)


def _fake_pmset(batt_out: str, therm_out: str, batt_rc: int = 0, therm_rc: int = 0):
    def _runner(cmd):
        if cmd == ["pmset", "-g", "batt"]:
            return batt_rc, batt_out, ""
        if cmd == ["pmset", "-g", "therm"]:
            return therm_rc, therm_out, ""
        raise AssertionError(f"Unexpected command: {cmd}")

    return _runner


def _sample_summary(
    *,
    p50: float,
    p95: float,
    over_1_pct: float = 2.0,
    first_key: float = 18.0,
    handshake: float = 45.0,
    rss_mb: float | None = None,
):
    data = {
        "mode": "interaction",
        "total_cases": 10,
        "total_keystrokes": 100,
        "candidate_paint_p50_ms": p50,
        "candidate_paint_p95_ms": p95,
        "candidate_paint_max_ms": p95 + 5.0,
        "over_1_frame_count": int(over_1_pct),
        "over_1_frame_pct": over_1_pct,
        "first_keystroke_ms": first_key,
        "cold_handshake_ms": handshake,
        "echo_p50_ms": 1.2,
        "echo_p95_ms": 2.4,
        "engine_decode_p50_ms": 7.6,
        "engine_decode_p95_ms": 11.2,
        "engine_diagnostics": {"engine_kind": "neural"},
    }
    if rss_mb is not None:
        data["engine_rss_mb"] = rss_mb
    return data


class PreconditionsTests(unittest.TestCase):
    def test_all_preconditions_pass(self):
        runner = _fake_pmset(
            "Now drawing from 'AC Power'\n -InternalBattery-0\t100%; charged; 0:00 remaining\n",
            "Note: No thermal warning level has been recorded\nNote: No performance warning level has been recorded\n",
        )
        res = check_perf_preconditions(
            run_cmd=runner,
            get_loadavg=lambda: (1.5, 1.4, 1.2),
            cpu_count=lambda: 10,
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.reasons, [])
        self.assertEqual([c.name for c in res.checks], ["ac_power", "thermal", "system_load"])

    def test_battery_power_fails(self):
        runner = _fake_pmset(
            "Now drawing from 'Battery Power'\n -InternalBattery-0\t80%; discharging\n",
            "CPU_Speed_Limit = 100\n",
        )
        res = check_perf_preconditions(run_cmd=runner, get_loadavg=lambda: (1.0, 1.0, 1.0), cpu_count=lambda: 8)
        self.assertFalse(res.ok)
        self.assertTrue(any("AC power" in r for r in res.reasons))

    def test_thermal_throttling_and_high_load_fail(self):
        runner = _fake_pmset(
            "Now drawing from 'AC Power'\n",
            "CPU_Speed_Limit = 80\nThermal warning level = Heavy\n",
        )
        res = check_perf_preconditions(run_cmd=runner, get_loadavg=lambda: (7.5, 5.0, 4.0), cpu_count=lambda: 8)
        self.assertFalse(res.ok)
        self.assertEqual(len(res.reasons), 2)
        self.assertTrue(any("CPU_Speed_Limit=80" in r for r in res.reasons))
        self.assertTrue(any("System load" in r for r in res.reasons))

    def test_cpu_speed_limit_100_passes_and_min_threshold_respected(self):
        runner = _fake_pmset(
            "Now drawing from 'AC Power'\n",
            "CPU_Speed_Limit = 100\nCPU_Scheduler_Limit = 100\n",
        )
        res = check_perf_preconditions(run_cmd=runner, get_loadavg=lambda: (1.9, 1.0, 1.0), cpu_count=lambda: 2)
        self.assertTrue(res.ok)


class PerfBenchExecutionTests(unittest.TestCase):
    def _touch_assets(self, root: Path):
        bench = root / "mixed-bench"
        lex = root / "lexicon.bin"
        scheme = root / "xiaohe.json"
        ds = root / "docs.jsonl"
        bench.write_text("#!/bin/sh\n", encoding="utf-8")
        lex.write_bytes(b"MXLEX01")
        scheme.write_text("{}", encoding="utf-8")
        ds.write_text(
            json.dumps(
                {
                    "doc_id": "d1",
                    "domain": "tech",
                    "source": "gh",
                    "app_prior": "code",
                    "preceding_context": "开始",
                    "clauses": [
                        {"expected": "写代码", "raw_code": "xpdm", "segments": ["写", "代码"], "accept": []},
                        {"expected": "跑测试", "raw_code": "pccu", "segments": ["跑", "测试"], "accept": []},
                    ],
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return bench, lex, scheme, ds

    def test_prepare_interaction_dataset_flattens_docs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, _, ds = self._touch_assets(root)
            out = root / "flat.jsonl"
            res = prepare_interaction_dataset(ds, out)
            self.assertEqual(res, out)
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["id"], "d1#0")
            self.assertEqual(rows[0]["context"], "开始")
            self.assertEqual(rows[1]["context"], "写代码")

    def test_refuses_to_run_when_preconditions_fail_unless_forced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench, lex, scheme, ds = self._touch_assets(root)
            bad = PreconditionResult(ok=False, checks=[], reasons=["on battery"])
            with self.assertRaises(RuntimeError) as ctx:
                run_perf_bench(bench, ds, lex, scheme, check_preconditions_fn=lambda: bad)
            self.assertIn("on battery", str(ctx.exception))

            idx = 0

            def _fake_exec(cmd):
                nonlocal idx
                sum_path = Path(cmd[cmd.index("--summary-json") + 1])
                sum_path.write_text(json.dumps(_sample_summary(p50=8.0 + idx * 0.1, p95=14.0)), encoding="utf-8")
                idx += 1
                return 0, "", "", 412.5

            res = run_perf_bench(
                bench, ds, lex, scheme, runs=3, force=True, run_cmd=_fake_exec, check_preconditions_fn=lambda: bad
            )
            self.assertTrue(res["forced"])
            self.assertEqual(res["runs_completed"], 3)
            self.assertEqual(res["distributions"]["engine_rss_mb"]["median"], 412.5)

    def test_five_run_median_iqr_and_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench, lex, scheme, ds = self._touch_assets(root)
            ok = PreconditionResult(ok=True, checks=[], reasons=[])

            def _make_exec(p50_vals, p95_vals, rss_vals):
                call = 0

                def _exec(cmd):
                    nonlocal call
                    self.assertIn("--mode", cmd)
                    self.assertEqual(cmd[cmd.index("--mode") + 1], "interaction")
                    sum_path = Path(cmd[cmd.index("--summary-json") + 1])
                    sum_path.write_text(
                        json.dumps(_sample_summary(p50=p50_vals[call], p95=p95_vals[call], over_1_pct=2.0)),
                        encoding="utf-8",
                    )
                    rss = rss_vals[call]
                    call += 1
                    return 0, "", "", rss

                return _exec

            baseline = run_perf_bench(
                bench,
                ds,
                lex,
                scheme,
                runs=5,
                run_cmd=_make_exec([10.0, 10.2, 10.4, 10.6, 10.8], [16.0, 16.5, 17.0, 17.2, 17.5], [400, 401, 402, 403, 404]),
                check_preconditions_fn=lambda: ok,
            )
            faster = run_perf_bench(
                bench,
                ds,
                lex,
                scheme,
                runs=5,
                run_cmd=_make_exec([8.0, 8.1, 8.2, 8.3, 8.4], [16.2, 16.4, 16.8, 17.0, 17.4], [401, 402, 403, 404, 405]),
                check_preconditions_fn=lambda: ok,
            )
            self.assertEqual(baseline["distributions"]["candidate_paint_p50_ms"]["median"], 10.4)
            self.assertEqual(baseline["distributions"]["candidate_paint_p50_ms"]["iqr"], 0.4)
            self.assertEqual(baseline["distributions"]["candidate_paint_p50_ms"]["min"], 10.0)
            self.assertEqual(baseline["distributions"]["candidate_paint_p50_ms"]["max"], 10.8)

            cmp_res = compare_perf_runs(faster, baseline)
            self.assertEqual(cmp_res["metrics"]["candidate_paint_p50_ms"]["status"], "improved")
            self.assertEqual(cmp_res["metrics"]["candidate_paint_p95_ms"]["status"], "within_noise")
            self.assertFalse(cmp_res["any_regressed"])

            slower = run_perf_bench(
                bench,
                ds,
                lex,
                scheme,
                runs=5,
                run_cmd=_make_exec([12.0, 12.1, 12.2, 12.3, 12.4], [16.0, 16.5, 17.0, 17.2, 17.5], [400, 401, 402, 403, 404]),
                check_preconditions_fn=lambda: ok,
            )
            cmp_slow = compare_perf_runs(slower, baseline)
            self.assertEqual(cmp_slow["metrics"]["candidate_paint_p50_ms"]["status"], "regressed")
            self.assertTrue(cmp_slow["any_regressed"])

            md = render_perf_markdown(faster, cmp_res)
            self.assertIn("Candidate Paint P50", md)
            self.assertIn("Engine Peak RSS", md)

    def test_summarize_distribution_edge_cases(self):
        self.assertEqual(summarize_distribution([])["count"], 0)
        one = summarize_distribution([9.5])
        self.assertEqual((one["median"], one["iqr"], one["min"], one["max"]), (9.5, 0.0, 9.5, 9.5))

    def test_build_interaction_command_omits_missing_optional_files(self):
        cmd = build_interaction_command(
            bench_bin=Path("/bin/bench"),
            dataset_path=Path("/tmp/ds.jsonl"),
            lexicon_bin=Path("/tmp/lex.bin"),
            scheme=Path("/tmp/s.json"),
            summary_json=Path("/tmp/out.json"),
            models_dir=None,
            hotwords=Path("/nonexistent/hotwords.yaml"),
            strict_assets=True,
        )
        self.assertNotIn("--models-dir", cmd)
        self.assertNotIn("--hotwords", cmd)
        self.assertNotIn("--strict-assets", cmd)


if __name__ == "__main__":
    unittest.main()
