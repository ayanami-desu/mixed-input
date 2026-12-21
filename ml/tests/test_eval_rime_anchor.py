import json
import tempfile
import unittest
from pathlib import Path

from mixed_ml.eval.milestone import render_milestone_markdown, run_milestone
from mixed_ml.eval.rime_anchor import (
    build_rime_command,
    load_rime_anchor_json,
    normalize_rime_summary,
    prepare_rime_dataset,
    replay_clause_conservative,
    run_rime_anchor_eval,
)
from mixed_ml.eval.runner import ReplayRunResult, RunnerConfig


class ConservativeReplayReferenceTests(unittest.TestCase):
    def test_one_shot_top1_and_first_page_costs(self):
        r1 = replay_clause_conservative("你好世界", "nihcuijp", lambda _: ["你好世界", "拟好"])
        self.assertEqual(r1["outcome"], "one_shot_top1")
        self.assertEqual(r1["extra_actions"], 0)

        r2 = replay_clause_conservative("你好世界", "nihcuijp", lambda _: ["拟好", "你好世界"])
        self.assertEqual(r2["outcome"], "one_shot_first_page")
        self.assertEqual(r2["extra_actions"], 1)  # digit pick = 2 vs ideal 1

    def test_paged_prefix_loose_and_unreachable(self):
        # Found on page 1 (index 8 -> page=1, idx_in_page=1 => +1 flip +2 pick = +2 extra)
        rp = replay_clause_conservative("测试句子", "ceuijuzi", lambda _: ["x"] * 8 + ["测试句子"])
        self.assertEqual(rp["outcome"], "paged")
        self.assertEqual(rp["extra_actions"], 2)

        # Prefix step across 2 decodes
        def _prefix_dec(rem):
            if rem == "ceuijuzi":
                return ["测试"]
            if rem == "juzi":
                return ["句子"]
            return []

        rpre = replay_clause_conservative("测试句子", "ceuijuzi", _prefix_dec)
        self.assertEqual(rpre["outcome"], "prefix_steps")
        self.assertEqual(rpre["steps"], 2)
        self.assertEqual(rpre["extra_actions"], 1)  # 8 + 1 + 1 = 10 vs ideal 9

        # Loose case/space match costs +1 fix-up
        rl = replay_clause_conservative("用 Swift", "ysswift", lambda _: ["用swift"])
        self.assertEqual(rl["outcome"], "one_shot_top1")
        self.assertEqual(rl["normalization_fixes"], 1)
        self.assertEqual(rl["extra_actions"], 1)

        # Unreachable penalty = 2 * rem + 1
        ru = replay_clause_conservative("测试", "ceui", lambda _: ["完全不同"])
        self.assertEqual(ru["outcome"], "unreachable")
        self.assertEqual(ru["extra_actions"], 2 * 4)  # (4 + 9) - 5 = 8


class RimeAnchorAdapterTests(unittest.TestCase):
    def _write_doc(self, path: Path):
        doc = {
            "doc_id": "d1",
            "domain": "tech",
            "clauses": [
                {"expected": "你好世界", "raw_code": "nihcuijp", "segments": ["你好", "世界"], "accept": []},
                {"expected": "测试代码", "raw_code": "ceuidm", "segments": ["测试", "代码"], "accept": []},
            ],
        }
        path.write_text(json.dumps(doc, ensure_ascii=False) + "\n", encoding="utf-8")

    def test_prepare_rime_dataset_flattens_docs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "docs.jsonl"
            out = root / "flat.jsonl"
            self._write_doc(src)
            ds_path, n = prepare_rime_dataset(src, out)
            self.assertEqual(ds_path, out)
            self.assertEqual(n, 2)
            rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["id"] for r in rows], ["d1#0", "d1#1"])

    def test_missing_binary_returns_unavailable_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "docs.jsonl"
            self._write_doc(ds)
            res = run_rime_anchor_eval(ds, rime_bin=root / "nonexistent_rime_eval")
            self.assertFalse(res["available"])
            self.assertIn("not executable", res["error"])

    def test_run_rime_anchor_eval_and_milestone_markdown_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "docs.jsonl"
            self._write_doc(ds)
            captured = []

            def _fake_exec(cmd):
                captured.append(cmd)
                self.assertIn("--mode", cmd)
                self.assertEqual(cmd[cmd.index("--mode") + 1], "replay")
                sum_path = Path(cmd[cmd.index("--summary-json") + 1])
                sum_path.write_text(
                    json.dumps(
                        {
                            "mode": "replay",
                            "schema": "double_pinyin_flypy",
                            "total_cases": 2,
                            "target_chars": 8,
                            "extra_actions": 2,
                            "ea_per_100c": 25.0,
                            "one_shot_top1_rate": 0.5,
                            "first_page_rate": 0.5,
                            "unreachable_rate": 0.0,
                            "cn_target_cases": 2,
                            "cn_hijack_fp": 0,
                            "cn_hijack_fpr": 0.0,
                            "outcome_counts": {
                                "one_shot_top1": 1,
                                "one_shot_first_page": 0,
                                "prefix_steps": 1,
                                "paged": 0,
                                "unreachable": 0,
                            },
                            "p50_ms": 0.4,
                            "p95_ms": 1.1,
                            "p99_ms": 1.5,
                            "policy_page_size": 7,
                            "policy_max_pages": 3,
                        }
                    ),
                    encoding="utf-8",
                )
                return 0, "", ""

            anchor = run_rime_anchor_eval(
                ds,
                rime_bin=root / "rime_eval",
                candidate_ea_per_100c=10.0,
                run_cmd=_fake_exec,
            )
            self.assertEqual(len(captured), 1)
            self.assertTrue(anchor["available"])
            self.assertEqual(anchor["ea_per_100c"], 25.0)
            self.assertEqual(anchor["delta_ea_vs_rime"], -15.0)
            self.assertEqual(anchor["relative_cost_ratio"], 0.4)

            # Plug directly into milestone.run_milestone + render_milestone_markdown
            rows = [
                {
                    "doc_id": "d1",
                    "clause_index": 0,
                    "slice": "tech",
                    "category": "pure_chinese",
                    "expected": "你好世界",
                    "target_chars": 4,
                    "extra_actions": 0,
                    "outcome": "one_shot_top1",
                    "cn_target": True,
                    "cn_hijack_fp": False,
                    "normalization_fixes": 0,
                    "initial_top1_exact": True,
                    "initial_first_page": ["你好世界"],
                    "decodes": 1,
                    "decode_ms": 8.0,
                }
            ]
            fp = lambda cfg, path, *, profile, diagnostics=None: {
                "profile": profile,
                "git_commit": "abc123",
                "git_dirty": False,
                "environment": {},
                "config": {"workers": 1, "sealed": True},
                "assets_sha256": {},
                "dataset": {"path": str(path), "sha256": "same"},
                "diagnostics": diagnostics,
            }
            cfg = RunnerConfig(bench_bin=root / "b", lexicon_bin=root / "l", scheme=root / "s", models_dir=None)
            payload = run_milestone(
                holdout_path=ds,
                candidate_config=cfg,
                baseline_config=cfg,
                bootstrap_resamples=100,
                rime_summary=anchor,
                replay_fn=lambda p, c: ReplayRunResult(rows, 1.0, 1, None, {}),
                fingerprint_fn=fp,
            )
            md = render_milestone_markdown(payload)
            self.assertIn("External Anchor (Rime)", md)
            self.assertIn("Rime EA/100c: `25.0`", md)
            self.assertIn("MixedInput − Rime = `-25.00`", md)
            self.assertIn("Top-1: `0.5`", md)
            self.assertIn("Unreachable: `0.0`", md)

    def test_load_rime_anchor_json_and_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "legacy_rime.json"
            p.write_text(json.dumps({"mode": "single", "top1_accuracy": 0.44, "total_cases": 100}), encoding="utf-8")
            res = load_rime_anchor_json(p)
            self.assertTrue(res["available"])
            self.assertEqual(res["one_shot_top1_rate"], 0.44)
            self.assertIsNone(res["ea_per_100c"])

            missing = load_rime_anchor_json(root / "missing.json")
            self.assertFalse(missing["available"])

    def test_build_rime_command_includes_dirs_and_policy(self):
        cmd = build_rime_command(
            rime_bin=Path("/bin/rime_eval"),
            dataset_path=Path("/tmp/ds.jsonl"),
            out_jsonl=Path("/tmp/out.jsonl"),
            summary_json=Path("/tmp/sum.json"),
            shared_dir=Path("/tmp/shared"),
            user_dir=Path("/tmp/user"),
            page_size=7,
            max_pages=3,
        )
        self.assertIn("--shared", cmd)
        self.assertIn("--user", cmd)
        self.assertIn("--page-size", cmd)
        self.assertIn("--max-pages", cmd)


if __name__ == "__main__":
    unittest.main()
