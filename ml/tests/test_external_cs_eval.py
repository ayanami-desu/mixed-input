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
    convert_chieng_mix,
    convert_lfang1_corpus,
    detokenize_stanford_zh_en,
    evaluate_external_cs,
    run_mixed_bench_replay,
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

    def test_run_mixed_bench_replay_passes_models_dir_only_when_requested(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            summary_path = tmp / "sum.json"
            summary_path.write_text('{"clauses": 1}', encoding="utf-8")
            lexicon_bin = tmp / "lexicon.bin"
            (tmp / "models" / "neural").mkdir(parents=True)

            recorded_cmds = []

            def fake_run(cmd, **_kwargs):
                recorded_cmds.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("mixed_ml.external_cs_eval.subprocess.run", side_effect=fake_run):
                run_mixed_bench_replay(
                    binary=tmp / "mixed-bench",
                    dataset_path=tmp / "ds.jsonl",
                    summary_json_path=summary_path,
                    lexicon_bin=lexicon_bin,
                    scheme_path=tmp / "xiaohe.json",
                    models_dir=None,
                )
                run_mixed_bench_replay(
                    binary=tmp / "mixed-bench",
                    dataset_path=tmp / "ds.jsonl",
                    summary_json_path=summary_path,
                    lexicon_bin=lexicon_bin,
                    scheme_path=tmp / "xiaohe.json",
                    models_dir=tmp / "models" / "neural",
                )

            self.assertEqual(recorded_cmds[0][recorded_cmds[0].index("--mode") + 1], "replay")
            self.assertNotIn("--models-dir", recorded_cmds[0])
            self.assertNotIn("--g15-dir", recorded_cmds[0])
            self.assertIn("--models-dir", recorded_cmds[1])
            idx = recorded_cmds[1].index("--models-dir")
            self.assertEqual(recorded_cmds[1][idx + 1], str(tmp / "models" / "neural"))

    def test_run_mixed_bench_replay_converts_flat_jsonl_with_external_cs_labels(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            flat_ds = tmp / "chieng.jsonl"
            flat_ds.write_text(
                json.dumps({"expected": "你好", "raw_code": "nihc", "context": "前文"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            summary_path = tmp / "sum.json"
            summary_path.write_text('{"clauses": 1}', encoding="utf-8")

            recorded_cmds = []

            def fake_run(cmd, **_kwargs):
                recorded_cmds.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("mixed_ml.external_cs_eval.subprocess.run", side_effect=fake_run):
                run_mixed_bench_replay(
                    binary=tmp / "mixed-bench",
                    dataset_path=flat_ds,
                    summary_json_path=summary_path,
                    lexicon_bin=tmp / "lexicon.bin",
                    scheme_path=tmp / "xiaohe.json",
                    models_dir=None,
                )

            ds_arg = Path(recorded_cmds[0][recorded_cmds[0].index("--dataset") + 1])
            self.assertEqual(ds_arg, tmp / "chieng.replay_docs.jsonl")
            docs = [json.loads(ln) for ln in ds_arg.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0]["doc_id"], "ext_00001")
            self.assertEqual(docs[0]["slice"], "external_cs")
            self.assertEqual(docs[0]["domain"], "external_cs")
            self.assertEqual(docs[0]["source"], "external_cs")
            self.assertEqual(docs[0]["preceding_context"], "前文")
            self.assertEqual(docs[0]["clauses"][0]["category"], "external_cs")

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


if __name__ == "__main__":
    unittest.main()
