#!/usr/bin/env python3
"""Unit tests for external code-switching benchmark adapter (Dim 9, no external raw data required)."""

from __future__ import annotations

import csv
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Optional
from unittest import mock

from mixed_ml.external_cs_eval import (
    CHIENG_PINNED_COMMIT,
    CHIENG_REL_JSON,
    LFANG_PINNED_COMMIT,
    convert_chieng_mix,
    convert_lfang1_corpus,
    detokenize_stanford_zh_en,
    evaluate_external_cs,
    inspect_git_repo,
    resolve_repo_dir,
    run_mixed_bench_static,
)


class _DummyEncoder:
    """Minimal deterministic 2-letter-per-CJK + lowercase-EN encoder for unit tests."""

    def encode_clause(self, clause: str) -> Optional[str]:
        parts = []
        for ch in clause:
            if ch == " ":
                continue
            if "\u4e00" <= ch <= "\u9fff":
                parts.append("aa")
            elif ch.isascii() and ch.isalpha():
                parts.append(ch.lower())
            else:
                return None
        raw = "".join(parts)
        return raw if len(raw) >= 4 else None


class ExternalCSEvalTests(unittest.TestCase):
    def test_detokenize_stanford_zh_en(self) -> None:
        raw = "rich neighborhood ， 非常 安全 （ 这里 属于 富人 区 ） ， 图片 请 右键 在 新 tab 打开 。"
        got = detokenize_stanford_zh_en(raw)
        self.assertEqual(got, "rich neighborhood，非常安全（这里属于富人区），图片请右键在新 tab 打开。")

        raw2 = "另外 ， 我 的 时间 很 flexible ， 入住 时间 可 洽谈 。"
        self.assertEqual(detokenize_stanford_zh_en(raw2), "另外，我的时间很 flexible，入住时间可洽谈。")

    def test_convert_chieng_mix_in_vocab_oov_and_cn_control(self) -> None:
        fixture = [
            {
                "id": 1,
                "topic": "Model Training",
                "prefix": "讨论初始化",
                "sentence_A": "我们在初始化权重时使用了 zero，效果很稳定。",
                "sentence_B": "我们在初始化权重时使用了零值，效果很稳定。",
                "target_term": "zero",
                "primary_analysis_included": True,
            },
            {
                "id": 2,
                "topic": "Model Training",
                "prefix": "讨论优化",
                "sentence_A": "这里引入了 Frobnitz，性能提升明显。",
                "sentence_B": "这里引入了新算法，性能提升明显。",
                "target_term": "Frobnitz",
                "primary_analysis_included": False,
            },
            {
                "id": 3,
                "topic": "Model Training",
                "prefix": "",
                "sentence_A": "采用 deep learning 框架进行训练。",
                "sentence_B": "采用深度学习框架进行训练。",
                "target_term": "deep learning",
                "primary_analysis_included": True,
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "chieng.json"
            p.write_text(json.dumps(fixture, ensure_ascii=False), encoding="utf-8")
            m_cases, m_stats, cn_cases, cn_stats = convert_chieng_mix(
                p, _DummyEncoder(), en_known={"zero"}, split="all", include_cn_control=True
            )

        self.assertEqual(m_stats.source_rows, 3)
        self.assertEqual(m_stats.converted, 2)
        self.assertEqual(m_stats.oov_en_cases, 1)
        self.assertEqual(m_stats.skipped_adjacent_en, 1)
        self.assertEqual(m_cases[0]["category"], "strict_in_vocab")
        self.assertEqual(m_cases[0]["context"], "讨论初始化")
        self.assertNotIn("preceding_text", m_cases[0])
        self.assertEqual(m_cases[0]["hotwords"], [])
        self.assertEqual(m_cases[1]["category"], "extended_oov")
        self.assertEqual(cn_stats.converted, 3)
        self.assertEqual(len(cn_cases), 3)

    def test_convert_lfang1_cs_and_non_cs(self) -> None:
        rows = [
            {
                "sent_type": "code-switch",
                "university": "CMU",
                "sent_id": "10",
                "original_sentence": "另外 ， 我 的 时间 很 flexible ， 价格 可 洽谈 。",
                "translation": "另外 ， 我 的 时间 很 灵活 ， 价格 可 洽谈 。",
                "first_cs_word_form": "flexible",
            },
            {
                "sent_type": "code-switch",
                "university": "PSU",
                "sent_id": "11",
                "original_sentence": "图片 请 右键 在 新 tab 打开 。",
                "translation": "图片 请 右键 在 新 标签页 打开 。",
                "first_cs_word_form": "tab",
            },
            {
                "sent_type": "code-switch",
                "university": "PIT",
                "sent_id": "12",
                "original_sentence": "附近 有 queen size 床 出售 。",
                "translation": "附近 有 大号 床 出售 。",
                "first_cs_word_form": "queen",
            },
            {
                "sent_type": "non-code-switch",
                "university": "CMU",
                "sent_id": "20",
                "original_sentence": " ",
                "translation": "房子 的 照片 在 附件 中 ， 环境 很 好 很 安静 。",
                "first_cs_word_form": "",
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lfang.csv"
            with p.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

            cs_cases, cs_stats, non_cases, non_stats = convert_lfang1_corpus(
                p, _DummyEncoder(), en_known={"tab"}, include_non_cs=True
            )

        self.assertEqual(cs_stats.source_rows, 3)
        self.assertEqual(cs_stats.converted, 2)
        self.assertEqual(cs_stats.oov_en_cases, 1)
        self.assertEqual(cs_stats.skipped_adjacent_en, 1)
        self.assertEqual(cs_cases[0]["category"], "cs_oov")
        self.assertEqual(cs_cases[0]["context"], "另外")
        self.assertNotIn("preceding_text", cs_cases[0])
        self.assertEqual(cs_cases[1]["category"], "cs_short_en_in_vocab")
        self.assertEqual(non_stats.converted, 1)
        self.assertEqual(non_cases[0]["expected"], "房子的照片在附件中")

    def test_run_mixed_bench_static_passes_models_dir_only_when_requested(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            summary_path = tmp / "sum.json"
            summary_path.write_text('{"total": 1}', encoding="utf-8")
            lexicon_bin = tmp / "lexicon.bin"
            (tmp / "models" / "neural").mkdir(parents=True)

            recorded_cmds = []

            def fake_run(cmd, **_kwargs):
                recorded_cmds.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("mixed_ml.external_cs_eval.subprocess.run", side_effect=fake_run):
                run_mixed_bench_static(
                    binary=tmp / "mixed-bench",
                    dataset_path=tmp / "ds.jsonl",
                    summary_json_path=summary_path,
                    lexicon_bin=lexicon_bin,
                    scheme_path=tmp / "xiaohe.json",
                    models_dir=None,
                )
                run_mixed_bench_static(
                    binary=tmp / "mixed-bench",
                    dataset_path=tmp / "ds.jsonl",
                    summary_json_path=summary_path,
                    lexicon_bin=lexicon_bin,
                    scheme_path=tmp / "xiaohe.json",
                    models_dir=tmp / "models" / "neural",
                )

            self.assertNotIn("--models-dir", recorded_cmds[0])
            self.assertNotIn("--g15-dir", recorded_cmds[0])
            self.assertIn("--models-dir", recorded_cmds[1])
            idx = recorded_cmds[1].index("--models-dir")
            self.assertEqual(recorded_cmds[1][idx + 1], str(tmp / "models" / "neural"))

    def test_evaluate_external_cs_reports_skipped_when_cache_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res = evaluate_external_cs(
                bench_bin=tmp / "mixed-bench",
                lexicon_bin=tmp / "lexicon.bin",
                scheme_path=tmp / "xiaohe.json",
                models_dir=None,
                work_dir=tmp / "work",
                cache_dir=tmp / "empty_cache",
                fetch=False,
            )
            self.assertIn("skipped_reason", res)
            self.assertIn("--fetch-external", res["skipped_reason"])
            self.assertEqual(res.get("external_repos"), {})

    def test_pinned_commit_constants_are_40_hex_shas(self) -> None:
        for sha in (CHIENG_PINNED_COMMIT, LFANG_PINNED_COMMIT):
            self.assertEqual(len(sha), 40)
            int(sha, 16)

    def test_run_mixed_bench_static_forwards_strict_assets_hotwords_and_noise(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            summary_path = tmp / "sum.json"
            summary_path.write_text('{"total": 1}', encoding="utf-8")
            hotwords = tmp / "hotwords.yaml"
            hotwords.write_text("words: [Bun]\n", encoding="utf-8")
            noise = tmp / "noise.txt"
            noise.write_text("NoiseWord\n", encoding="utf-8")

            recorded_cmds = []

            def fake_run(cmd, **_kwargs):
                recorded_cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("mixed_ml.external_cs_eval.subprocess.run", side_effect=fake_run):
                run_mixed_bench_static(
                    binary=tmp / "mixed-bench",
                    dataset_path=tmp / "ds.jsonl",
                    summary_json_path=summary_path,
                    lexicon_bin=tmp / "lexicon.bin",
                    scheme_path=tmp / "xiaohe.json",
                    models_dir=tmp / "models" / "neural",
                    strict_assets=True,
                    hotwords_path=hotwords,
                    noise_path=noise,
                    noise_mode="naive",
                )

            cmd = recorded_cmds[0]
            self.assertIn("--strict-assets", cmd)
            self.assertIn("--hotwords", cmd)
            self.assertEqual(cmd[cmd.index("--hotwords") + 1], str(hotwords))
            self.assertIn("--workspace-noise", cmd)
            self.assertEqual(cmd[cmd.index("--workspace-noise") + 1], str(noise))
            self.assertIn("--noise-mode", cmd)
            self.assertEqual(cmd[cmd.index("--noise-mode") + 1], "naive")

    def test_resolve_repo_dir_pinned_clone_and_cached_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            origin = tmp / "origin_repo"
            origin.mkdir()
            data_file = origin / CHIENG_REL_JSON
            data_file.parent.mkdir(parents=True)
            data_file.write_text("[]", encoding="utf-8")

            git_env = {
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
                "PATH": "/usr/bin:/bin:/usr/local/bin",
            }
            subprocess.run(["git", "init", str(origin)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["git", "-C", str(origin), "add", "."], check=True, env=git_env)
            subprocess.run(["git", "-C", str(origin), "commit", "-m", "v1"], check=True, env=git_env, stdout=subprocess.DEVNULL)
            commit1 = subprocess.check_output(["git", "-C", str(origin), "rev-parse", "HEAD"], text=True).strip()

            data_file.write_text('[{"id": 1}]', encoding="utf-8")
            subprocess.run(["git", "-C", str(origin), "add", "."], check=True, env=git_env)
            subprocess.run(["git", "-C", str(origin), "commit", "-m", "v2"], check=True, env=git_env, stdout=subprocess.DEVNULL)
            commit2 = subprocess.check_output(["git", "-C", str(origin), "rev-parse", "HEAD"], text=True).strip()
            self.assertNotEqual(commit1, commit2)

            # 1. Clone checks out pinned commit1 (not HEAD commit2)
            cache_dir = tmp / "cache"
            cloned = resolve_repo_dir(
                explicit_dir=None,
                cache_dir=cache_dir,
                repo_name="ChiEngMixBench",
                repo_url=str(origin),
                expected_rel_file=CHIENG_REL_JSON,
                allow_fetch=True,
                pinned_commit=commit1,
            )
            meta1 = inspect_git_repo(cloned, pinned_commit=commit1)
            self.assertEqual(meta1["commit"], commit1)
            self.assertTrue(meta1["verified"])
            self.assertFalse(meta1["dirty"])
            self.assertEqual(meta1["status"], "verified")

            # 2. Cached clone at mismatched commit fails fast unless allow_unpinned_external=True
            with self.assertRaises(RuntimeError):
                resolve_repo_dir(
                    explicit_dir=origin,
                    cache_dir=cache_dir,
                    repo_name="ChiEngMixBench",
                    repo_url=str(origin),
                    expected_rel_file=CHIENG_REL_JSON,
                    allow_fetch=False,
                    pinned_commit=commit1,
                    allow_unpinned_external=False,
                )
            resolved_override = resolve_repo_dir(
                explicit_dir=origin,
                cache_dir=cache_dir,
                repo_name="ChiEngMixBench",
                repo_url=str(origin),
                expected_rel_file=CHIENG_REL_JSON,
                allow_fetch=False,
                pinned_commit=commit1,
                allow_unpinned_external=True,
            )
            meta_mismatch = inspect_git_repo(resolved_override, pinned_commit=commit1)
            self.assertEqual(meta_mismatch["commit"], commit2)
            self.assertFalse(meta_mismatch["verified"])
            self.assertEqual(meta_mismatch["status"], "commit_mismatch")

            # 3. Cached dir without .git fails fast unless allow_unpinned_external=True
            nogit_dir = tmp / "nogit_repo"
            (nogit_dir / CHIENG_REL_JSON).parent.mkdir(parents=True)
            (nogit_dir / CHIENG_REL_JSON).write_text("[]", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                resolve_repo_dir(
                    explicit_dir=nogit_dir,
                    cache_dir=cache_dir,
                    repo_name="ChiEngMixBench",
                    repo_url=str(origin),
                    expected_rel_file=CHIENG_REL_JSON,
                    allow_fetch=False,
                    pinned_commit=commit1,
                    allow_unpinned_external=False,
                )
            resolved_nogit = resolve_repo_dir(
                explicit_dir=nogit_dir,
                cache_dir=cache_dir,
                repo_name="ChiEngMixBench",
                repo_url=str(origin),
                expected_rel_file=CHIENG_REL_JSON,
                allow_fetch=False,
                pinned_commit=commit1,
                allow_unpinned_external=True,
            )
            meta_nogit = inspect_git_repo(resolved_nogit, pinned_commit=commit1)
            self.assertIsNone(meta_nogit["commit"])
            self.assertFalse(meta_nogit["verified"])
            self.assertEqual(meta_nogit["status"], "unverified_no_git")

    def test_evaluate_external_cs_returns_repo_shas_dirty_status_and_forwards_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            repo_dir = tmp / "ChiEngMixBench"
            data_file = repo_dir / CHIENG_REL_JSON
            data_file.parent.mkdir(parents=True)
            fixture = [
                {
                    "id": 1,
                    "prefix": "",
                    "sentence_A": "我们在初始化权重时使用了 zero，效果很稳定。",
                    "sentence_B": "我们在初始化权重时使用了零值，效果很稳定。",
                    "target_term": "zero",
                    "primary_analysis_included": True,
                }
            ]
            data_file.write_text(json.dumps(fixture, ensure_ascii=False), encoding="utf-8")
            git_env = {
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
                "PATH": "/usr/bin:/bin:/usr/local/bin",
            }
            subprocess.run(["git", "init", str(repo_dir)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, env=git_env)
            subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "init"], check=True, env=git_env, stdout=subprocess.DEVNULL)
            sha = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
            # Make working tree dirty
            (repo_dir / "untracked.txt").write_text("dirty", encoding="utf-8")

            hotwords = tmp / "hotwords.yaml"
            hotwords.write_text("words: [zero]\n", encoding="utf-8")
            noise = tmp / "noise.txt"
            noise.write_text("Noise\n", encoding="utf-8")
            models_dir = tmp / "models" / "neural"
            models_dir.mkdir(parents=True)

            recorded_bench_cmds = []
            real_run = subprocess.run

            def selective_run(cmd, **kwargs):
                if cmd and str(cmd[0]).endswith("mixed-bench"):
                    recorded_bench_cmds.append(list(cmd))
                    sum_p = Path(cmd[cmd.index("--summary-json") + 1])
                    sum_p.write_text('{"total": 1, "top1": 1, "top5": 1, "cer": 0.0, "p50_ms": 5.0, "p95_ms": 6.0}', encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                return real_run(cmd, **kwargs)

            with mock.patch("mixed_ml.external_cs_eval.CHIENG_PINNED_COMMIT", sha), mock.patch(
                "mixed_ml.external_cs_eval.build_encoder", return_value=_DummyEncoder()
            ), mock.patch(
                "mixed_ml.external_cs_eval.load_canonical_english_map", return_value={"zero": "zero"}
            ), mock.patch(
                "mixed_ml.external_cs_eval.subprocess.run", side_effect=selective_run
            ):
                res = evaluate_external_cs(
                    bench_bin=tmp / "mixed-bench",
                    lexicon_bin=tmp / "lexicon.bin",
                    scheme_path=tmp / "xiaohe.json",
                    models_dir=models_dir,
                    work_dir=tmp / "work",
                    chieng_dir=repo_dir,
                    datasets="chieng",
                    include_cn_control=False,
                    strict_assets=True,
                    hotwords_path=hotwords,
                    noise_path=noise,
                    noise_mode="filtered",
                )

            self.assertIn("external_repos", res)
            self.assertEqual(res["external_repos"]["ChiEngMixBench"]["commit"], sha)
            self.assertTrue(res["external_repos"]["ChiEngMixBench"]["dirty"])
            self.assertEqual(res["external_repos"]["ChiEngMixBench"]["status"], "dirty")
            self.assertEqual(len(recorded_bench_cmds), 1)
            cmd = recorded_bench_cmds[0]
            self.assertIn("--strict-assets", cmd)
            self.assertIn("--hotwords", cmd)
            self.assertIn("--workspace-noise", cmd)


if __name__ == "__main__":
    unittest.main()
