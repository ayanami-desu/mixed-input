from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from mixed_ml.build_paragraphs import clean_and_encode_clause_v2
from mixed_ml.build_sealed_ood import (
    V2_MIXED_CATEGORIES,
    extract_ood_clauses_v2,
    select_for_domain,
)
from mixed_ml.build_wild_blind import (
    KEYSTREAM_CONVENTION_CONTIGUOUS,
    classify_blind_clause_v2,
    compute_clause_slice_tags,
    encode_clause_spaced_en,
    extract_clauses_v2,
    stratify_select_v2,
    validate_clause_v2,
)
from mixed_ml.eval.corpus_audit import audit_dataset
from mixed_ml.eval.dataset import V2_POOL_SOURCES
from mixed_ml.eval.report import (
    STRATIFIED_SLICE_ORDER,
    build_report_payload,
    compare_reports,
    render_markdown,
    stratify_clause_rows,
    summarize_rows,
)
from mixed_ml.eval.runner import (
    DEFAULT_DEV_DATASET,
    DEFAULT_V2_DEV_DATASET,
    DEFAULT_V2_SMOKE_DATASET,
    RunnerConfig,
    collect_fingerprint,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _StubXiaoheEncoder:
    """Minimal deterministic Xiaohe-like encoder for lexicon-decoupling tests."""

    def __init__(self, en_known: Optional[Set[str]] = None) -> None:
        self.en_known: Set[str] = set(en_known or ())

    def encode_clause(self, text: str) -> Optional[str]:
        out: List[str] = []
        for ch in text:
            if "\u4e00" <= ch <= "\u9fff":
                # Deterministic 2-letter lowercase code per CJK char
                code = ord(ch) - 0x4E00
                c1 = chr(ord("a") + (code % 26))
                c2 = chr(ord("a") + ((code // 26) % 26))
                out.append(c1 + c2)
            elif ch.isascii() and ch.isalpha():
                out.append(ch.lower())
            elif ch == " ":
                continue
            else:
                return None
        joined = "".join(out)
        return joined if len(joined) >= 4 else None


class TestV2ZeroCouplingInvariance(unittest.TestCase):
    """Prove v2 extraction, classification, and selection are 100% invariant to en_known."""

    SAMPLE_BLOBS = [
        (
            "我们今天用DeepSeek和OpenClaw来测试一下deep learning的模型推理效果，"
            "这个pull request里的the best practice确实很有启发，"
            "然后我在Kubernetes上部署了ChatGPT和Claude的MCP服务，"
            "顺便检查一下C语言和R语言在超长标识符Supercalifragilistic上的表现，"
            "最后回归一下纯中文的日常输入体验和流畅度。"
        ),
        (
            "开源社区最近讨论open source的governance和license问题比较多，"
            "大家用GitHub Actions跑CI的时候经常遇到timeout和rate limit，"
            "不过换成Rust和TypeScript之后整体构建速度提升非常明显。"
        ),
    ]

    def test_extract_classify_select_invariant_to_en_known(self) -> None:
        enc_populated = _StubXiaoheEncoder(
            en_known={"deepseek", "python", "rust", "typescript", "github", "actions", "timeout", "ci"}
        )
        enc_empty = _StubXiaoheEncoder(en_known=set())

        def run_pipeline(enc: _StubXiaoheEncoder) -> List[Dict[str, Any]]:
            rows: List[Dict[str, Any]] = []
            for blob in self.SAMPLE_BLOBS:
                for ctx, clause in extract_clauses_v2(blob, max_len=64):
                    raw_code = enc.encode_clause(clause)
                    if not raw_code:
                        continue
                    cat = classify_blind_clause_v2(clause, raw_code)
                    tags = compute_clause_slice_tags(clause, en_known=None)
                    row: Dict[str, Any] = {
                        "source": "github",
                        "category": cat,
                        "context": ctx,
                        "raw_code": raw_code,
                        "expected": clause,
                        **tags,
                    }
                    if tags["has_adjacent_en"]:
                        row["raw_code_spaced_en"] = encode_clause_spaced_en(enc, clause)
                    rows.append(row)
            return stratify_select_v2({"github": rows}, target_total=len(rows), seed=42)

        res_populated = run_pipeline(enc_populated)
        res_empty = run_pipeline(enc_empty)

        self.assertGreater(len(res_populated), 0)
        self.assertEqual(res_populated, res_empty)
        # Ensure build-time rows do not bake in lexicon-dependent has_oov_en
        for r in res_populated:
            self.assertNotIn("has_oov_en", r)
            self.assertEqual(r["keystream_convention"], KEYSTREAM_CONVENTION_CONTIGUOUS)

    def test_ood_and_paragraph_v2_invariant_to_en_known(self) -> None:
        enc_populated = _StubXiaoheEncoder(en_known={"kubernetes", "deep", "learning"})
        enc_empty = _StubXiaoheEncoder(en_known=set())
        blob = "我们在Kubernetes集群上用deep learning框架训练新模型，同时测试the best方案的效果。"

        ood_a = extract_ood_clauses_v2(blob)
        ood_b = extract_ood_clauses_v2(blob)
        self.assertEqual(ood_a, ood_b)
        self.assertGreater(len(ood_a), 0)

        para_a = clean_and_encode_clause_v2(
            "我们在Kubernetes集群上用deep learning框架训练新模型",
            enc_populated,
            set(),
        )
        para_b = clean_and_encode_clause_v2(
            "我们在Kubernetes集群上用deep learning框架训练新模型",
            enc_empty,
            set(),
        )
        self.assertIsNotNone(para_a)
        self.assertEqual(para_a, para_b)
        self.assertIn("raw_code_spaced_en", para_a)

        # Verify select_for_domain with prioritize_v2_slices is deterministic
        cand_rows = [
            {
                "source": "github_2025",
                "category": "mixed_adjacent_en",
                "raw_code": "abcdefghij1234",
                "expected": f"测试deep learning方案{i}",
                "has_adjacent_en": True,
                "has_over3_en": False,
                "has_en_stopword": False,
            }
            for i in range(6)
        ]
        sel_a = select_for_domain(
            "tech_2025_2026",
            {"github_2025": list(cand_rows)},
            target_n=4,
            mixed_ratio=1.0,
            rng=random.Random(7),
            mixed_categories=V2_MIXED_CATEGORIES,
            prioritize_v2_slices=True,
        )
        sel_b = select_for_domain(
            "tech_2025_2026",
            {"github_2025": list(cand_rows)},
            target_n=4,
            mixed_ratio=1.0,
            rng=random.Random(7),
            mixed_categories=V2_MIXED_CATEGORIES,
            prioritize_v2_slices=True,
        )
        self.assertEqual(sel_a, sel_b)


class TestV2ValidationRules(unittest.TestCase):
    """Verify v2 keeps OOV, stopwords, >3 EN, 1-char, long tokens, and original casing while blocking noise."""

    def test_preserves_oov_stopwords_multiword_and_casing(self) -> None:
        # OOV proper nouns & original casing preserved (with normalized CJK-ASCII boundary spacing)
        s, _ = validate_clause_v2("我们用OpenClaw和DeepSeek跑评测")
        self.assertEqual(s, "我们用 OpenClaw 和 DeepSeek 跑评测")

        # Stopwords allowed when CJK floor met
        s, _ = validate_clause_v2("这个方案是the best choice之一")
        self.assertEqual(s, "这个方案是 the best choice 之一")

        # >3 EN words (5 words) allowed
        s, _ = validate_clause_v2("我们测试Python和Rust以及Go和Java还有Swift的性能表现")
        self.assertIsNotNone(s)
        tags = compute_clause_slice_tags(s or "", en_known={"python", "rust"})
        self.assertTrue(tags["has_over3_en"])
        self.assertTrue(tags["has_oov_en"])

        # 1-char EN token allowed
        s, _ = validate_clause_v2("我今天学习C语言和R语言的基础语法")
        self.assertEqual(s, "我今天学习C语言和R语言的基础语法")

        # >18 char (<=32 char) identifier allowed
        s, _ = validate_clause_v2("项目里使用了Internationalization工具库")
        self.assertEqual(s, "项目里使用了 Internationalization 工具库")

    def test_rejects_noise_and_mostly_english(self) -> None:
        # URL / path / email / pure-EN / >32-char token rejected
        for bad in (
            "请访问https://example.com查看文档",
            "配置文件在/usr/local/bin/app下面",
            "联系邮箱test@example.com反馈问题",
            "this is mostly english with 只两个",
            "这里有一个超长乱码abcdefghijklmnopqrstuvwxyzabcdefg测试",
        ):
            s, _ = validate_clause_v2(bad)
            self.assertIsNone(s, f"Expected rejection for: {bad}")

    def test_spaced_en_encoding(self) -> None:
        enc = _StubXiaoheEncoder()
        clause = "我们在研究deep learning模型"
        raw = enc.encode_clause(clause)
        spaced = encode_clause_spaced_en(enc, clause)
        self.assertIsNotNone(raw)
        self.assertIsNotNone(spaced)
        self.assertNotIn(" ", raw or "")
        self.assertIn("deep learning", spaced or "")


class TestCorpusAuditAndV2Datasets(unittest.TestCase):
    """Verify corpus_audit metrics and generated v2 benchmark artifacts (sealed-safe)."""

    def test_audit_dataset_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ref_path = tmp_path / "ref.jsonl"
            target_path = tmp_path / "v2.jsonl"

            ref_path.write_text(
                json.dumps({"raw_code": "refcode1", "expected": "这是一个参考句子"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            rows = [
                {"raw_code": "aaaabbbb", "expected": "纯中文测试句子"},
                {"raw_code": "aaabbbcc", "expected": "我用 deepseek 研究 deep learning"},
                {"raw_code": "aaabbbcd", "expected": "这个是 the best 方案"},
                {"raw_code": "aaabbbce", "expected": "测试 A 和 B 以及 C 和 D 四个选项"},
            ]
            target_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
            report = audit_dataset(
                target_path,
                en_known={"deep", "learning", "the", "best", "a", "b", "c", "d"},
                en_canonical={"deepseek": "DeepSeek"},
                reference_paths=[ref_path],
            )
            self.assertEqual(report["total_clauses"], 4)
            self.assertEqual(report["mixed_clauses"], 3)
            self.assertEqual(report["pure_cn_clauses"], 1)
            self.assertEqual(report["oov_en_clauses"], 1)
            self.assertEqual(report["stopword_en_clauses"], 1)
            self.assertEqual(report["over3_en_clauses"], 1)
            self.assertEqual(report["adjacent_en_clauses"], 2)
            self.assertEqual(report["single_char_en_clauses"], 1)
            self.assertEqual(report["noncanonical_casing_preserved_clauses"], 1)
            self.assertEqual(report["overlap_norm_expected"], 0)
            self.assertEqual(report["overlap_norm_raw"], 0)

    def test_generated_v2_benchmarks_zero_overlap_and_coverage(self) -> None:
        v2_files = [
            REPO_ROOT / "ml" / "data" / "benchmark_wild_blind_v2.jsonl",
            REPO_ROOT / "ml" / "data" / "benchmark_sealed_ood_v2.jsonl",
            REPO_ROOT / "ml" / "data" / "benchmark_paragraphs_v2.jsonl",
        ]
        ref_files = [
            REPO_ROOT / "ml" / "data" / "real_multisource_train.jsonl",
            REPO_ROOT / "ml" / "data" / "benchmark_wild_blind.jsonl",
            REPO_ROOT / "ml" / "data" / "benchmark_sealed_ood.jsonl",
            REPO_ROOT / "ml" / "data" / "benchmark_paragraphs.jsonl",
        ]
        for path in v2_files:
            self.assertTrue(path.exists(), f"Missing v2 benchmark: {path}")
            report = audit_dataset(path, en_known=None, en_canonical=None, reference_paths=ref_files)
            self.assertGreater(report["total_clauses"], 0)
            self.assertGreater(report["stopword_en_clauses"], 0, f"No stopwords in {path.name}")
            self.assertGreater(report["over3_en_clauses"], 0, f"No >3 EN in {path.name}")
            self.assertGreater(report["adjacent_en_clauses"], 0, f"No adjacent EN in {path.name}")
            self.assertEqual(report["overlap_norm_expected"], 0, f"Leakage in {path.name}")

        # Verify v2 eval track manifests & datasets exist
        manifest_path = REPO_ROOT / "ml" / "data" / "eval" / "v2" / "manifest.json"
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest.get("track"), "v2")
        self.assertTrue(DEFAULT_V2_DEV_DATASET.exists())
        self.assertTrue(DEFAULT_V2_SMOKE_DATASET.exists())
        self.assertNotEqual(DEFAULT_DEV_DATASET, DEFAULT_V2_DEV_DATASET)
        self.assertGreaterEqual(len(V2_POOL_SOURCES), 6)


class TestStratifiedReportingAndV1Compat(unittest.TestCase):
    """Verify post-hoc OOV/multiword/stopword stratification, deltas, and v1 baseline compatibility."""

    def _make_sample_rows(self) -> List[Dict[str, Any]]:
        return [
            {
                "doc_id": "d1",
                "clause_index": 0,
                "slice": "wild",
                "category": "pure_chinese",
                "expected": "纯中文测试",
                "target_chars": 5,
                "extra_actions": 0,
                "outcome": "one_shot_top1",
                "cn_target": True,
                "cn_hijack_fp": False,
                "normalization_fixes": 0,
                "initial_top1_exact": True,
                "elapsed_ms": 1.2,
            },
            {
                "doc_id": "d2",
                "clause_index": 0,
                "slice": "wild",
                "category": "mixed_single_en",
                "expected": "我们用 Python 写脚本",
                "target_chars": 12,
                "extra_actions": 0,
                "outcome": "one_shot_top1",
                "cn_target": False,
                "cn_hijack_fp": False,
                "normalization_fixes": 0,
                "initial_top1_exact": True,
                "elapsed_ms": 1.5,
            },
            {
                "doc_id": "d3",
                "clause_index": 0,
                "slice": "ood",
                "category": "mixed_adjacent_en",
                "expected": "我用 OpenClaw 跑 deep learning 测试",
                "target_chars": 26,
                "extra_actions": 3,
                "outcome": "unreachable",
                "cn_target": False,
                "cn_hijack_fp": False,
                "normalization_fixes": 0,
                "initial_top1_exact": False,
                "elapsed_ms": 2.0,
            },
            {
                "doc_id": "d4",
                "clause_index": 0,
                "slice": "ood",
                "category": "mixed_over3_en",
                "expected": "这是 the best 的 Python 和 Rust 和 Go 方案",
                "target_chars": 28,
                "extra_actions": 1,
                "outcome": "one_shot_first_page",
                "cn_target": False,
                "cn_hijack_fp": False,
                "normalization_fixes": 0,
                "initial_top1_exact": False,
                "elapsed_ms": 1.8,
            },
        ]

    def test_stratify_clause_rows_and_deltas_and_markdown(self) -> None:
        rows = self._make_sample_rows()
        en_known = {"python", "deep", "learning", "the", "best", "rust", "go"}

        slices = stratify_clause_rows(rows, en_known=en_known)
        self.assertTrue(set(slices.keys()).issubset(set(STRATIFIED_SLICE_ORDER)))
        self.assertEqual(slices["pure_cn"]["clauses"], 1)
        self.assertEqual(slices["en_in_vocab"]["clauses"], 2)  # d2 + d4
        self.assertEqual(slices["en_oov"]["clauses"], 1)  # d3 (OpenClaw)
        self.assertEqual(slices["en_multiword_adjacent"]["clauses"], 2)  # d3 + d4
        self.assertEqual(slices["en_with_stopword"]["clauses"], 1)  # d4 (the)
        self.assertEqual(slices["en_over3_words"]["clauses"], 1)  # d4 (5 EN words)
        self.assertEqual(slices["en_single_word"]["clauses"], 1)  # d2

        summary = summarize_rows(rows, en_known=en_known)
        self.assertIn("stratified_slices", summary)

        current_payload = build_report_payload(
            profile="dev",
            rows=rows,
            wall_seconds=0.1,
            fingerprint=collect_fingerprint(
                RunnerConfig(),
                DEFAULT_V2_DEV_DATASET,
                profile="dev",
                track="v2",
            ),
            policy={},
            en_known=en_known,
        )
        # Compare against a legacy v1 baseline without stratified_slices (lossless compatibility)
        legacy_baseline = json.loads(json.dumps(current_payload))
        legacy_baseline["summary"].pop("stratified_slices", None)
        cmp_legacy = compare_reports(legacy_baseline, current_payload, n_resamples=50)
        self.assertIsInstance(cmp_legacy["stratified_deltas"], dict)
        self.assertIn("pure_cn", cmp_legacy["stratified_deltas"])

        # Compare against a v2 baseline with stratified_slices
        cmp_v2 = compare_reports(current_payload, current_payload, n_resamples=50)
        self.assertIn("en_oov", cmp_v2["stratified_deltas"])
        self.assertEqual(cmp_v2["stratified_deltas"]["en_oov"]["delta_ea_per_100c"], 0.0)

        current_with_cmp = dict(current_payload, comparison=cmp_v2)
        md = render_markdown(current_with_cmp)
        self.assertIn("(`dev` / `v2`)", md)
        self.assertIn("## Stratified English Slices (OOV / Multiword / Stopwords, not gated)", md)
        self.assertIn("`en_oov`", md)
        self.assertIn("`en_multiword_adjacent`", md)
        self.assertIn("`en_with_stopword`", md)


if __name__ == "__main__":
    unittest.main()
