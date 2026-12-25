import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mixed_ml.collect_github_corpus import PhraseFirstXiaoheEncoder
from mixed_ml.corpus_fetch import (
    fetch_github_repo_blobs,
    fetch_github_repo_items,
    fetch_v2ex_items,
    fetch_v2ex_posts,
)
from mixed_ml.eval.dataset import REPO_ROOT, normalize_text
from mixed_ml.eval.holdout_builder import (
    DEFAULT_DOMAIN_QUOTAS,
    HoldoutQuotaError,
    NGramDedupIndex,
    build_fresh_holdout,
    char_ngrams,
    collect_github_fresh_candidates,
    collect_news_wiki_fresh_candidates,
    collect_non_it_fresh_candidates,
    collect_v2ex_fresh_candidates,
    effective_cutoff_date,
    jaccard_similarity,
    load_local_dated_candidates,
    main as holdout_cli_main,
    normalize_candidate_doc,
    record_holdout_access,
)


def _cand(doc_id, domain, source, dt, expected, raw_code, segments=None):
    return {
        "doc_id": doc_id,
        "domain": domain,
        "source": source,
        "date": dt,
        "app_prior": "code" if domain == "tech" else "balanced",
        "clauses": [
            {
                "expected": expected,
                "segments": segments or [expected],
                "raw_code": raw_code,
                "accept": [],
            }
        ],
    }


class DedupAndDateTests(unittest.TestCase):
    def test_effective_cutoff_takes_later_date(self):
        self.assertEqual(effective_cutoff_date("2026-11-01", "2026-12-05").isoformat(), "2026-12-05")
        self.assertEqual(effective_cutoff_date("2026-12-10", "2026-12-05").isoformat(), "2026-12-10")
        with self.assertRaises(ValueError):
            effective_cutoff_date("not-a-date", "2026-12-05")

    def test_ngram_dedup_catches_text_and_raw_code_near_duplicates(self):
        idx = NGramDedupIndex(text_ngram_n=3, code_ngram_n=4, text_threshold=0.60, code_threshold=0.65)
        idx.add("用 SwiftUI 写一个悬浮候选窗系统", "ysswiftuixpyigexrfuhzxrilxitg")

        # Exact text (case + whitespace normalized)
        self.assertEqual(
            idx.match_reason("用SwiftUI写一个悬浮候选窗系统", "zzzzzzzz"),
            "exact_text",
        )
        # Near-duplicate text (1 char change)
        self.assertEqual(
            idx.match_reason("用 SwiftUI 写一个悬浮候选窗界面", "abcdef"),
            "ngram_text",
        )
        # Distinct text, near-duplicate raw_code
        self.assertEqual(
            idx.match_reason("完全不同的测试目标句子内容", "ysswiftuixpyigexrfuhzxrilxita"),
            "ngram_raw_code",
        )
        # Truly fresh item
        self.assertIsNone(idx.match_reason("今天天气很适合去海边散步", "jmtmtqhfuihequhdbmsjbu"))

    def test_char_ngrams_and_jaccard(self):
        a = char_ngrams("ab", 4)
        self.assertEqual(a, frozenset({"ab"}))
        self.assertEqual(jaccard_similarity(frozenset({"a", "b"}), frozenset({"b", "c"})), 1.0 / 3.0)
        self.assertEqual(jaccard_similarity(frozenset(), frozenset({"a"})), 0.0)


class BuildFreshHoldoutTests(unittest.TestCase):
    def test_full_pipeline_date_dedup_quota_audit_and_sealed_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_pool = root / "train.jsonl"
            train_pool.write_text(
                json.dumps({"expected": "如何在 macOS 上编译 Swift 项目", "raw_code": "ruhzqimacossgbmymswiftxmmu"}, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )
            hotwords = root / "hotwords.txt"
            hotwords.write_text("# comment\nMixedInputFramework\n", encoding="utf-8")

            secret_sentence = "独一无二的保密新句子内容测试"
            candidates = [
                # Too old (on cutoff)
                _cand("old_1", "tech", "github_issue", "2026-12-05", "过期的技术讨论句子", "guqidajiutclzjuzi"),
                # Missing date
                _cand("nodate_1", "tech", "github_issue", "", "没有日期的技术讨论句子", "mzyzriqidajiutclzjuzi"),
                # Near-dup against train pool text
                _cand("dup_train", "tech", "github_issue", "2026-12-10", "如何在 macOS 上编译 Swift 工程", "aaaaaaaaaaaa"),
                # Near-dup against train pool raw_code
                _cand("dup_code", "tech", "github_issue", "2026-12-11", "完全不一样的文字描述", "ruhzqimacossgbmymswiftxmmu"),
                # Fresh tech candidates (from 2 sources)
                _cand("t1", "tech", "github_issue", "2026-12-12", secret_sentence, "duyiwuerdabcmixnjuzinwrsceui"),
                _cand("t2", "tech", "github_discussion", "2026-12-13", "异步消息队列需要处理重试逻辑", "yibuxnxiadlyexpyaoiuliiisui"),
                _cand("t3", "tech", "github_issue", "2026-12-14", "检查数据库连接池是否发生泄漏", "jmiauujukuliexiuihfafaufxp"),
                # Internal duplicate of t2
                _cand("t2_dup", "tech", "github_issue", "2026-12-15", "异步消息队列需要处理重试逻辑", "bbbbbbbbbbbb"),
                # Fresh community candidates
                _cand("c1", "community", "v2ex", "2026-12-12", "周末去公园露营真的非常放松", "vzmozqugsyrlyykvfdefwihfhss"),
                _cand("c2", "community", "zhihu", "2026-12-13", "这本书的第三章讲得特别清楚", "vebfuudediujvjhdetebpqkiu"),
                # Fresh news_wiki & non_it
                _cand("n1", "news_wiki", "wiki", "2026-12-14", "新发布的开源协议明确了署名义务", "xnfabudekcyrxpymmqleumyiyw"),
                _cand("o1", "non_it", "lifestyle", "2026-12-15", "烘焙面包时要注意发酵温度控制", "hgbwmmbcuuizyiufjcwfdukszi"),
            ]

            out_path = root / "holdout.jsonl"
            manifest_path = root / "manifest.json"
            access_log = root / "holdout_access.jsonl"
            audit_path = root / "audit_sample.jsonl"

            buf_out = io.StringIO()
            buf_err = io.StringIO()
            with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                manifest = build_fresh_holdout(
                    candidates,
                    out_path=out_path,
                    manifest_path=manifest_path,
                    access_log_path=access_log,
                    last_milestone_date="2026-11-20",
                    model_train_cutoff_date="2026-12-05",
                    domain_quotas={"tech": 2, "community": 2, "news_wiki": 1, "non_it": 1},
                    exclusion_jsonl_paths=[train_pool],
                    hotword_paths=[hotwords],
                    text_ngram_n=3,
                    code_ngram_n=4,
                    text_threshold=0.60,
                    code_threshold=0.65,
                    seed=123,
                    audit_sample_path=audit_path,
                    audit_sample_size=3,
                )

            # Sealed: never print sentence text anywhere
            self.assertEqual(buf_out.getvalue(), "")
            self.assertEqual(buf_err.getvalue(), "")
            self.assertNotIn(secret_sentence, json.dumps(manifest, ensure_ascii=False))
            self.assertNotIn(secret_sentence, access_log.read_text(encoding="utf-8"))

            self.assertEqual(manifest["cutoff"]["effective_cutoff_date"], "2026-12-05")
            self.assertEqual(manifest["clauses"], 6)
            self.assertEqual(manifest["clauses_by_domain"], {"community": 2, "news_wiki": 1, "non_it": 1, "tech": 2})
            self.assertEqual(manifest["date_range"], {"min": "2026-12-12", "max": "2026-12-15"})
            self.assertEqual(manifest["dedup"]["dropped_before_or_on_cutoff"], 1)
            self.assertEqual(manifest["dedup"]["dropped_missing_date"], 1)
            self.assertEqual(manifest["dedup"]["dropped_duplicates_total"], 3)

            # Verify output schema matches document contract
            written = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines()]
            for doc in written:
                for key in ("doc_id", "domain", "source", "date", "app_prior", "clauses"):
                    self.assertIn(key, doc)
                for cl in doc["clauses"]:
                    for key in ("expected", "segments", "raw_code", "accept"):
                        self.assertIn(key, cl)

            # Deterministic audit sample written
            audit_rows = [json.loads(ln) for ln in audit_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(audit_rows), 3)

            # Access log records both audit export and generation
            record_holdout_access(access_log, holdout_sha256=manifest["sha256"], purpose="unit_test")
            events = [json.loads(ln)["event"] for ln in access_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(events, ["audit_sample_exported", "holdout_generated", "holdout_accessed"])

    def test_collect_github_fresh_candidates_advances_since_past_cutoff(self):
        seen_since = []

        class _FakeEncoder:
            def encode_clause(self, clause):
                return "xpdmcxui" + str(len(clause))

        def _fake_fetch(repo, pages=2, since=None):
            seen_since.append(since)
            return ["今天修复了一个编译缓存问题。\n"]

        cands = collect_github_fresh_candidates(
            ["owner/repo"],
            _FakeEncoder(),
            since="2026-12-05",
            fetch_blobs_fn=_fake_fetch,
        )
        self.assertEqual(seen_since, ["2026-12-06"])
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0]["date"], "2026-12-06")

        # Chaining directly into build_fresh_holdout with the same cutoff keeps the fetched candidate.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = build_fresh_holdout(
                cands,
                out_path=root / "holdout.jsonl",
                manifest_path=root / "manifest.json",
                access_log_path=root / "holdout_access.jsonl",
                last_milestone_date="2026-12-05",
                model_train_cutoff_date="2026-12-05",
                domain_quotas={"tech": 1},
            )
            self.assertEqual(manifest["clauses"], 1)
            self.assertEqual(manifest["dedup"]["dropped_before_or_on_cutoff"], 0)
            self.assertEqual(manifest["date_range"], {"min": "2026-12-06", "max": "2026-12-06"})
            self.assertTrue(manifest["quota_satisfied"])

        # Explicit candidate_date overrides stamped date.
        cands_explicit = collect_github_fresh_candidates(
            ["owner/repo"],
            _FakeEncoder(),
            since="2026-12-05",
            candidate_date="2026-12-10",
            fetch_blobs_fn=_fake_fetch,
        )
        self.assertEqual(cands_explicit[0]["date"], "2026-12-10")


class YAMLHotwordsAndValidationTests(unittest.TestCase):
    def test_add_terms_file_parses_real_user_hotwords_yaml_cleanly(self):
        yaml_path = REPO_ROOT / "config" / "user_hotwords.example.yaml"
        self.assertTrue(yaml_path.is_file(), f"Missing {yaml_path}")
        idx = NGramDedupIndex()
        added = idx.add_terms_file(yaml_path)
        self.assertGreater(added, 15)

        for term in ("PyTorch", "pytorch", "torch", "Kubernetes", "TypeScript", "SwiftUI", "KV-Cache", "kvcache"):
            self.assertEqual(idx.match_reason(term, "zzzzzz"), "exact_text", f"Expected exact_text hit for {term}")

        for malformed in ("text:pytorch", "weight:220", 'aliases:["pytorch","torch"]', "hotwords:"):
            self.assertIsNone(idx.match_reason(malformed, "zzzzzz"), f"Malformed YAML key should not match: {malformed}")

    def test_add_terms_file_supports_block_aliases_plain_text_and_tsv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            block_yaml = root / "block.yaml"
            block_yaml.write_text(
                "hotwords:\n"
                "  - text: 'CoreML'  # framework\n"
                "    aliases:\n"
                "      - coreml\n"
                "      - 'apple-coreml'\n"
                "    weight: 210\n",
                encoding="utf-8",
            )
            tsv_file = root / "terms.tsv"
            tsv_file.write_text("# header\nFastWhisper\tfwsp\t180\n", encoding="utf-8")
            txt_file = root / "terms.txt"
            txt_file.write_text("- MixedInputEngine\nPlainTermOnly\n", encoding="utf-8")

            idx = NGramDedupIndex()
            idx.add_terms_file(block_yaml)
            idx.add_terms_file(tsv_file)
            idx.add_terms_file(txt_file)

            for term in ("CoreML", "apple-coreml", "FastWhisper", "MixedInputEngine", "PlainTermOnly"):
                self.assertEqual(idx.match_reason(term, "zzzzzz"), "exact_text")
            self.assertIsNone(idx.match_reason("weight:210", "zzzzzz"))
            self.assertIsNone(idx.match_reason("fwsp", "zzzzzz"))

    def test_normalize_candidate_doc_rejects_invalid_raw_code_and_segments(self):
        # Illegal raw_code containing Chinese / punctuation
        bad_code = _cand("bad1", "tech", "github_issue", "2026-12-12", "测试句子", "!!!123中文???")
        self.assertIsNone(normalize_candidate_doc(bad_code, 0))

        # Uppercase raw_code rejected
        upper_code = _cand("bad2", "tech", "github_issue", "2026-12-12", "测试句子", "CeUiJuZi")
        self.assertIsNone(normalize_candidate_doc(upper_code, 1))

        # Missing segments rejected in strict mode, allowed in non-strict mode
        no_seg = {
            "doc_id": "noseg",
            "domain": "tech",
            "source": "github_issue",
            "date": "2026-12-12",
            "expected": "用 SwiftUI 写代码",
            "raw_code": "ysswiftuixpdm",
            "segments": None,
        }
        self.assertIsNone(normalize_candidate_doc(no_seg, 2, require_segments=True))
        ok_nonstrict = normalize_candidate_doc(no_seg, 2, require_segments=False)
        self.assertIsNotNone(ok_nonstrict)
        self.assertIsNone(ok_nonstrict["clauses"][0]["segments"])

        # Misaligned segments rejected
        misaligned = _cand("bad3", "tech", "github_issue", "2026-12-12", "用 SwiftUI 写代码", "ysswiftuixpdm", ["用", "其他"])
        self.assertIsNone(normalize_candidate_doc(misaligned, 3, require_segments=True))

        # Valid raw_code and aligned segments accepted
        valid = _cand("ok1", "tech", "github_issue", "2026-12-12", "用 SwiftUI 写代码", "ysswiftuixpdm", ["用", "SwiftUI", "写", "代码"])
        norm = normalize_candidate_doc(valid, 4, require_segments=True)
        self.assertIsNotNone(norm)
        self.assertEqual(norm["clauses"][0]["segments"], ["用", "SwiftUI", "写", "代码"])

    def test_phrase_first_encoder_returns_aligned_segments(self):
        enc = object.__new__(PhraseFirstXiaoheEncoder)
        enc.phrase_to_code = {"悬浮": "xrfu", "候选窗": "hzxril", "代码": "dkma"}
        enc.char_to_code = {"用": "ys", "写": "xp", "看": "kj"}
        enc.mixed_to_code = {"B站": "bvj"}
        enc.en_known = {"swiftui"}
        enc.max_phrase_len = 6

        res = enc.encode_clause_with_segments("用 SwiftUI 写悬浮候选窗看B站")
        self.assertIsNotNone(res)
        raw_code, segments = res
        self.assertEqual(raw_code, "ysswiftuixpxrfuhzxrilkjbvj")
        self.assertEqual(segments, ["用", "SwiftUI", "写", "悬浮", "候选窗", "看", "B站"])
        self.assertEqual(normalize_text("".join(segments)), normalize_text("用 SwiftUI 写悬浮候选窗看B站"))
        self.assertEqual(enc.encode_clause("用 SwiftUI 写悬浮候选窗看B站"), raw_code)


class MultiSourceAdaptersAndQuotaTests(unittest.TestCase):
    class _SegEncoder:
        def encode_clause_with_segments(self, clause: str):
            parts = [ch for ch in clause if not ch.isspace()]
            code = "a" * max(8, min(20, len(parts) * 2))
            return code, parts

    def test_fetch_github_and_v2ex_items_preserve_real_timestamps(self):
        issues_payload = json.dumps([
            {"title": "修复缓存问题", "body": "今天解决了内存泄漏问题", "created_at": "2026-12-12T08:30:00Z", "pull_request": None},
            {"title": "PR ignored", "body": "忽略", "created_at": "2026-12-13T08:30:00Z", "pull_request": {"url": "x"}},
            {"title": "旧问题", "body": "太早了", "created_at": "2026-12-01T08:30:00Z", "pull_request": None},
        ])
        comments_payload = json.dumps([
            {"body": "补充一条日志信息", "created_at": "2026-12-14T10:00:00Z"},
        ])

        def _fake_run(cmd, capture_output=True, text=True):
            endpoint = cmd[2]
            if "/issues/comments" in endpoint:
                return SimpleNamespace(returncode=0, stdout=comments_payload, stderr="")
            return SimpleNamespace(returncode=0, stdout=issues_payload, stderr="")

        with patch("mixed_ml.corpus_fetch.subprocess.run", side_effect=_fake_run):
            gh_items = fetch_github_repo_items("owner/repo", pages=1, since="2026-12-06")
        self.assertEqual(len(gh_items), 2)
        self.assertEqual([i["date"] for i in gh_items], ["2026-12-12", "2026-12-14"])
        self.assertEqual([i["source"] for i in gh_items], ["github_issue", "github_comment"])

        # V2EX Unix timestamp -> UTC ISO date
        # 2026-12-13T00:00:00Z == 1797120000, 2026-12-15T12:00:00Z == 1797336000
        def _fake_http_get(url, user_agent="", timeout=12.0):
            if "topics/hot" in url:
                return [{"id": 101, "title": "周末去郊游", "content": "天气不错适合露营", "created": 1797120000, "replies": 10}]
            if "replies/show" in url:
                return [{"content": "推荐带轻便帐篷过去", "created": 1797336000}]
            return []

        with patch("mixed_ml.corpus_fetch.http_get_json", side_effect=_fake_http_get):
            v2ex_items, topic_count = fetch_v2ex_items(
                ["programmer"], user_agent="test", since="2026-12-06", node_sleep=0, reply_sleep=0
            )
        self.assertEqual(topic_count, 1)
        self.assertEqual([i["date"] for i in v2ex_items], ["2026-12-13", "2026-12-15"])
        self.assertEqual([i["source"] for i in v2ex_items], ["v2ex_topic", "v2ex_reply"])

    def test_four_domain_adapters_preserve_dates_and_non_empty_segments(self):
        enc = self._SegEncoder()

        gh_cands = collect_github_fresh_candidates(
            ["owner/repo"],
            enc,
            since="2026-12-05",
            fetch_items_fn=lambda repo, pages=2, since=None: [
                {"text": "优化了双拼候选排序缓存机制。", "date": "2026-12-11", "source": "github_issue"},
                {"text": "旧日期内容应当被时间窗过滤掉。", "date": "2026-12-05", "source": "github_issue"},
            ],
        )
        self.assertEqual(len(gh_cands), 1)
        self.assertEqual(gh_cands[0]["date"], "2026-12-11")
        self.assertTrue(gh_cands[0]["segments"])

        v2ex_cands = collect_v2ex_fresh_candidates(
            ["programmer"],
            enc,
            since="2026-12-05",
            fetch_items_fn=lambda nodes, since=None: [
                {"text": "大家平时在办公室用什么机械键盘。", "date": "2026-12-12", "source": "v2ex_topic"},
            ],
        )
        self.assertEqual(len(v2ex_cands), 1)
        self.assertEqual(v2ex_cands[0]["domain"], "community")
        self.assertEqual(v2ex_cands[0]["date"], "2026-12-12")
        self.assertTrue(v2ex_cands[0]["segments"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            news_jsonl = root / "news.jsonl"
            news_jsonl.write_text(
                json.dumps({"text": "国际空间站完成了新一轮轨道调整测试。", "date": "2026-12-14", "source": "news_local"}, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )
            non_it_jsonl = root / "non_it.jsonl"
            non_it_jsonl.write_text(
                json.dumps(
                    {
                        "expected": "周末在家尝试烘焙酸种全麦面包",
                        "raw_code": "vzmozdkjuihgbwsuvsqumkmmbc",
                        "segments": ["周末", "在家", "尝试", "烘焙", "酸种", "全麦", "面包"],
                        "date": "2026-12-15",
                        "source": "lifestyle_local",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            news_cands = collect_news_wiki_fresh_candidates(
                enc,
                since="2026-12-05",
                include_wikipedia=False,
                local_paths=[news_jsonl],
            )
            non_it_cands = collect_non_it_fresh_candidates(
                enc,
                since="2026-12-05",
                v2ex_nodes=(),
                local_paths=[non_it_jsonl],
            )
            self.assertEqual(len(news_cands), 1)
            self.assertEqual(news_cands[0]["domain"], "news_wiki")
            self.assertEqual(news_cands[0]["date"], "2026-12-14")
            self.assertTrue(news_cands[0]["segments"])

            self.assertEqual(len(non_it_cands), 1)
            self.assertEqual(non_it_cands[0]["domain"], "non_it")
            self.assertEqual(non_it_cands[0]["date"], "2026-12-15")
            self.assertEqual(non_it_cands[0]["segments"], ["周末", "在家", "尝试", "烘焙", "酸种", "全麦", "面包"])

    def test_quota_enforcement_fails_fast_without_writing_and_allows_explicit_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_path = root / "holdout.jsonl"
            manifest_path = root / "manifest.json"
            access_log = root / "holdout_access.jsonl"
            audit_path = root / "audit_sample.jsonl"

            tech_only = [
                _cand("t1", "tech", "github_issue", "2026-12-12", "异步任务调度器支持动态限流", "yiburfwudcduqiviiidstkxliu", ["异步", "任务", "调度器", "支持", "动态", "限流"]),
            ]

            with self.assertRaises(HoldoutQuotaError) as ctx:
                build_fresh_holdout(
                    tech_only,
                    out_path=out_path,
                    manifest_path=manifest_path,
                    access_log_path=access_log,
                    last_milestone_date="2026-11-20",
                    model_train_cutoff_date="2026-12-05",
                    domain_quotas=DEFAULT_DOMAIN_QUOTAS,
                    audit_sample_path=audit_path,
                )
            self.assertIn("community", ctx.exception.shortfalls)
            self.assertIn("news_wiki", ctx.exception.shortfalls)
            self.assertIn("non_it", ctx.exception.shortfalls)
            # Sealed fail-fast: no incomplete files written
            self.assertFalse(out_path.exists())
            self.assertFalse(manifest_path.exists())
            self.assertFalse(audit_path.exists())
            self.assertFalse(access_log.exists())

            # Explicit allow_partial_quotas=True succeeds and marks quota_satisfied=False
            manifest = build_fresh_holdout(
                tech_only,
                out_path=out_path,
                manifest_path=manifest_path,
                access_log_path=access_log,
                last_milestone_date="2026-11-20",
                model_train_cutoff_date="2026-12-05",
                domain_quotas=DEFAULT_DOMAIN_QUOTAS,
                allow_partial_quotas=True,
                audit_sample_path=audit_path,
            )
            self.assertFalse(manifest["quota_satisfied"])
            self.assertIn("community", manifest["quota_shortfalls"])
            self.assertTrue(out_path.is_file())
            self.assertTrue(manifest_path.is_file())

    def test_cli_offline_end_to_end_is_deterministic_and_sealed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret_tech = "绝密技术样例句子不能出现在任何日志"
            secret_comm = "绝密社区讨论句子不能出现在任何日志"
            secret_news = "绝密新闻百科句子不能出现在任何日志"
            secret_non_it = "绝密非技术生活句子不能出现在任何日志"

            def _write_domain(name: str, rows: list[dict]) -> Path:
                p = root / f"{name}.jsonl"
                p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
                return p

            tech_p = _write_domain(
                "tech",
                [
                    # Should be dropped by config/user_hotwords.example.yaml (PyTorch)
                    {"doc_id": "hw_drop", "date": "2026-12-12", "source": "gh", "expected": "PyTorch", "raw_code": "pytorch", "segments": ["PyTorch"]},
                    # Should be dropped as invalid raw_code
                    {"doc_id": "bad_code", "date": "2026-12-12", "source": "gh", "expected": "非法编码句子", "raw_code": "!!!123中文???", "segments": ["非法", "编码", "句子"]},
                    {"doc_id": "t_ok", "date": "2026-12-12", "source": "gh", "expected": secret_tech, "raw_code": "jtmijiuuyhlijuzibunfiux", "segments": ["绝密", "技术", "样例", "句子", "不能", "出现", "在", "任何", "日志"]},
                ],
            )
            comm_p = _write_domain(
                "community",
                [{"doc_id": "c_ok", "date": "2026-12-13", "source": "v2ex", "expected": secret_comm, "raw_code": "jtmivequtclzjuzibunfiux", "segments": ["绝密", "社区", "讨论", "句子", "不能", "出现", "在", "任何", "日志"]}],
            )
            news_p = _write_domain(
                "news_wiki",
                [{"doc_id": "n_ok", "date": "2026-12-14", "source": "wiki", "expected": secret_news, "raw_code": "jtmixnwfbkkejuzibunfiux", "segments": ["绝密", "新闻", "百科", "句子", "不能", "出现", "在", "任何", "日志"]}],
            )
            non_it_p = _write_domain(
                "non_it",
                [{"doc_id": "o_ok", "date": "2026-12-15", "source": "life", "expected": secret_non_it, "raw_code": "jtmifwjiuufhhojuzibunfiux", "segments": ["绝密", "非技术", "生活", "句子", "不能", "出现", "在", "任何", "日志"]}],
            )

            out1 = root / "run1" / "holdout.jsonl"
            out2 = root / "run2" / "holdout.jsonl"
            common_args = [
                "--offline",
                "--no-default-exclusions",
                "--last-milestone-date", "2026-11-20",
                "--model-train-cutoff-date", "2026-12-05",
                "--quota", "tech=1",
                "--quota", "community=1",
                "--quota", "news_wiki=1",
                "--quota", "non_it=1",
                "--extra-candidates", f"tech={tech_p}",
                "--extra-candidates", f"community={comm_p}",
                "--extra-candidates", f"news_wiki={news_p}",
                "--extra-candidates", f"non_it={non_it_p}",
                "--audit-sample-size", "2",
                "--seed", "42",
            ]

            buf_out, buf_err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                rc1 = holdout_cli_main(common_args + ["--out", str(out1)])
            self.assertEqual(rc1, 0, buf_err.getvalue())
            self.assertEqual(buf_err.getvalue(), "")

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc2 = holdout_cli_main(common_args + ["--out", str(out2)])
            self.assertEqual(rc2, 0)

            # Byte-identical deterministic output & audit sample
            self.assertEqual(out1.read_bytes(), out2.read_bytes())
            self.assertEqual((out1.parent / "audit_sample.jsonl").read_bytes(), (out2.parent / "audit_sample.jsonl").read_bytes())

            # Sealed: zero plaintext leakage in stdout, stderr, manifest, access log
            manifest_text = (out1.parent / "manifest.json").read_text(encoding="utf-8")
            access_text = (out1.parent / "holdout_access.jsonl").read_text(encoding="utf-8")
            for secret in (secret_tech, secret_comm, secret_news, secret_non_it):
                self.assertNotIn(secret, buf_out.getvalue())
                self.assertNotIn(secret, buf_err.getvalue())
                self.assertNotIn(secret, manifest_text)
                self.assertNotIn(secret, access_text)

            manifest = json.loads(manifest_text)
            self.assertTrue(manifest["quota_satisfied"])
            self.assertEqual(manifest["clauses"], 4)
            self.assertEqual(manifest["dedup"]["dropped_invalid"], 1)
            self.assertEqual(manifest["dedup"]["dropped_duplicates"].get("exact_text"), 1)
            self.assertGreater(manifest["dedup"]["hotword_terms_indexed"], 15)

            # Quota failure via CLI exits non-zero and leaks no text
            out_fail = root / "fail" / "holdout.jsonl"
            err_fail = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_fail):
                rc_fail = holdout_cli_main(
                    [
                        "--offline",
                        "--no-default-exclusions",
                        "--last-milestone-date", "2026-11-20",
                        "--model-train-cutoff-date", "2026-12-05",
                        "--extra-candidates", f"tech={tech_p}",
                        "--out", str(out_fail),
                    ]
                )
            self.assertEqual(rc_fail, 1)
            self.assertFalse(out_fail.exists())
            self.assertNotIn(secret_tech, err_fail.getvalue())
            self.assertIn("quota check failed", err_fail.getvalue())

    def test_fetch_github_repo_blobs_pagination_jq_and_early_stop(self):
        seen_cmds: list[list[str]] = []

        def _fake_run(cmd, capture_output=True, text=True):
            seen_cmds.append(list(cmd))
            endpoint = cmd[2]
            if "/issues?" in endpoint and endpoint.endswith("&page=1"):
                return SimpleNamespace(returncode=0, stdout="issue-p1\n", stderr="")
            if "/issues/comments?" in endpoint and endpoint.endswith("&page=1"):
                # Non-zero comments returncode should not stop page 2
                return SimpleNamespace(returncode=1, stdout="", stderr="transient")
            if "/issues?" in endpoint and endpoint.endswith("&page=2"):
                return SimpleNamespace(returncode=0, stdout="issue-p2\n", stderr="")
            if "/issues/comments?" in endpoint and endpoint.endswith("&page=2"):
                return SimpleNamespace(returncode=0, stdout="comment-p2\n", stderr="")
            if "/issues?" in endpoint and endpoint.endswith("&page=3"):
                # Non-zero issues returncode stops pagination immediately
                return SimpleNamespace(returncode=1, stdout="", stderr="stop")
            return SimpleNamespace(returncode=0, stdout="should-not-run\n", stderr="")

        with patch("mixed_ml.corpus_fetch.subprocess.run", side_effect=_fake_run):
            blobs = fetch_github_repo_blobs("owner/repo", pages=4, since="2026-12-06")

        self.assertEqual(blobs, ["issue-p1\n", "issue-p2\n", "comment-p2\n"])
        self.assertEqual(len(seen_cmds), 5)
        self.assertEqual(seen_cmds[0][3], "--jq")
        self.assertIn('>= "2026-12-06"', seen_cmds[0][4])
        self.assertEqual(seen_cmds[1][3], "--jq")
        self.assertIn('>= "2026-12-06"', seen_cmds[1][4])

        # Without `since`, `--jq` omits the created_at filter
        no_since_cmds: list[list[str]] = []

        def _fake_run_no_since(cmd, capture_output=True, text=True):
            no_since_cmds.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

        with patch("mixed_ml.corpus_fetch.subprocess.run", side_effect=_fake_run_no_since):
            blobs_no_since = fetch_github_repo_blobs("owner/repo", pages=1)
        self.assertEqual(blobs_no_since, ["ok\n", "ok\n"])
        self.assertNotIn("created_at", no_since_cmds[0][4])
        self.assertNotIn("created_at", no_since_cmds[1][4])

    def test_fetch_v2ex_posts_dedup_reply_selection_and_raw_format(self):
        seen_urls: list[str] = []

        def _fake_http_get(url, user_agent="", timeout=12.0):
            seen_urls.append(url)
            if "topics/hot" in url:
                return [
                    {"id": 1, "title": "热帖一", "content": "正文一", "replies": 10},
                    {"id": 2, "title": "仅标题", "content": "", "replies": 2},
                ]
            if "topics/latest" in url:
                return [
                    # Duplicate id=1 must be skipped
                    {"id": 1, "title": "重复热帖", "content": "应被跳过", "replies": 99},
                    {"id": 3, "title": "新帖三", "content": "正文三", "replies": 8},
                ]
            if "node_name=python" in url:
                return [
                    {"id": 4, "title": "节点帖四", "content": "正文四", "replies": 20},
                ]
            if "topic_id=1" in url:
                return [{"content": "回复一"}, {"content": ""}]
            if "topic_id=3" in url:
                return [{"content": "回复三"}]
            return []

        with patch("mixed_ml.corpus_fetch.http_get_json", side_effect=_fake_http_get):
            blobs, topic_count = fetch_v2ex_posts(
                ["python"],
                user_agent="test-agent",
                max_reply_topics=2,
                min_replies=6,
                node_sleep=0,
                reply_sleep=0,
            )

        self.assertEqual(topic_count, 4)
        # Preserves unstripped f"{title}\n{content}" format and no timestamp required
        self.assertEqual(
            blobs,
            ["热帖一\n正文一", "仅标题\n", "新帖三\n正文三", "节点帖四\n正文四", "回复一", "回复三"],
        )
        # max_reply_topics=2 caps replies to topic 1 and 3 (skips topic 2 < min_replies and topic 4 over cap)
        reply_urls = [u for u in seen_urls if "replies/show" in u]
        self.assertEqual(
            reply_urls,
            [
                "https://www.v2ex.com/api/replies/show.json?topic_id=1",
                "https://www.v2ex.com/api/replies/show.json?topic_id=3",
            ],
        )

    def test_hybrid_collectors_encoder_none_injected_fetch_and_local_order(self):
        enc = self._SegEncoder()

        # Invalid since date raises ValueError consistently across all collectors
        for fn in (collect_news_wiki_fresh_candidates, collect_non_it_fresh_candidates):
            with self.assertRaisesRegex(ValueError, "Invalid since date"):
                fn(enc, since="not-a-date", fetch_items_fn=lambda since=None: [])

        # encoder=None with non-empty online items raises exact domain-specific ValueError
        with self.assertRaisesRegex(ValueError, "encoder is required to convert online news_wiki items into candidates"):
            collect_news_wiki_fresh_candidates(
                None,
                since="2026-12-05",
                fetch_items_fn=lambda since=None: [
                    {"text": "中国空间站完成新一轮舱外实验任务。", "date": "2026-12-14", "source": "news_rss"}
                ],
            )
        with self.assertRaisesRegex(ValueError, "encoder is required to convert online non_it items into candidates"):
            collect_non_it_fresh_candidates(
                None,
                since="2026-12-05",
                fetch_items_fn=lambda since=None: [
                    {"text": "周末去郊外徒步拍了很多风景照片。", "date": "2026-12-14", "source": "non_it_rss"}
                ],
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            preencoded = root / "preencoded.jsonl"
            preencoded.write_text(
                json.dumps(
                    {
                        "expected": "周末在家尝试烘焙酸种全麦面包",
                        "raw_code": "vzmozdkjuihgbwsuvsqumkmmbc",
                        "segments": ["周末", "在家", "尝试", "烘焙", "酸种", "全麦", "面包"],
                        "date": "2026-12-15",
                        "source": "local_pre",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            # encoder=None without fetch_items_fn skips online fetchers and loads pre-encoded local rows
            with patch("mixed_ml.corpus_fetch.fetch_wikipedia_recent_items") as mock_wiki, patch(
                "mixed_ml.corpus_fetch.fetch_rss_feed_items"
            ) as mock_rss, patch("mixed_ml.corpus_fetch.fetch_v2ex_items") as mock_v2ex:
                news_local_only = collect_news_wiki_fresh_candidates(
                    None,
                    since="2026-12-05",
                    feed_urls=("https://example.com/feed.xml",),
                    include_wikipedia=True,
                    local_paths=[preencoded],
                )
                non_it_local_only = collect_non_it_fresh_candidates(
                    None,
                    since="2026-12-05",
                    feed_urls=("https://example.com/feed.xml",),
                    v2ex_nodes=("life",),
                    local_paths=[preencoded],
                )
            mock_wiki.assert_not_called()
            mock_rss.assert_not_called()
            mock_v2ex.assert_not_called()
            self.assertEqual(len(news_local_only), 1)
            self.assertEqual(news_local_only[0]["domain"], "news_wiki")
            self.assertEqual(len(non_it_local_only), 1)
            self.assertEqual(non_it_local_only[0]["domain"], "non_it")

            # Injected fetch_items_fn + local_paths: advances since by +1 day and preserves online-then-local order
            seen_since: list[str | None] = []

            def _fake_online(since=None):
                seen_since.append(since)
                return [
                    {"text": "国际空间站完成了新一轮轨道调整测试。", "date": "2026-12-14", "source": "online_src"},
                ]

            news_hybrid = collect_news_wiki_fresh_candidates(
                enc,
                since="2026-12-05",
                local_paths=[preencoded],
                fetch_items_fn=_fake_online,
            )
            non_it_hybrid = collect_non_it_fresh_candidates(
                enc,
                since="2026-12-05",
                local_paths=[preencoded],
                fetch_items_fn=_fake_online,
            )
            self.assertEqual(seen_since, ["2026-12-06", "2026-12-06"])
            self.assertEqual([c["source"] for c in news_hybrid], ["online_src", "local_pre"])
            self.assertEqual([c["source"] for c in non_it_hybrid], ["online_src", "local_pre"])


if __name__ == "__main__":
    unittest.main()
