import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from mixed_ml.eval.holdout_builder import (
    NGramDedupIndex,
    build_fresh_holdout,
    char_ngrams,
    collect_github_fresh_candidates,
    effective_cutoff_date,
    jaccard_similarity,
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
        self.assertIsInstance(cands[0]["segments"], list)
        self.assertGreater(len(cands[0]["segments"]), 0)
        self.assertIsInstance(cands[0]["accept"], list)

        # Chaining directly into build_fresh_holdout with the same cutoff keeps the fetched candidate.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout_path = root / "holdout.jsonl"
            manifest = build_fresh_holdout(
                cands,
                out_path=holdout_path,
                manifest_path=root / "manifest.json",
                access_log_path=root / "holdout_access.jsonl",
                last_milestone_date="2026-12-05",
                model_train_cutoff_date="2026-12-05",
                domain_quotas={"tech": 10},
            )
            self.assertEqual(manifest["clauses"], 1)
            self.assertEqual(manifest["dedup"]["dropped_before_or_on_cutoff"], 0)
            self.assertEqual(manifest["date_range"], {"min": "2026-12-06", "max": "2026-12-06"})
            written_docs = [json.loads(ln) for ln in holdout_path.read_text(encoding="utf-8").splitlines()]
            self.assertIsInstance(written_docs[0]["clauses"][0]["segments"], list)
            self.assertGreater(len(written_docs[0]["clauses"][0]["segments"]), 0)

        # Explicit candidate_date overrides stamped date.
        cands_explicit = collect_github_fresh_candidates(
            ["owner/repo"],
            _FakeEncoder(),
            since="2026-12-05",
            candidate_date="2026-12-10",
            fetch_blobs_fn=_fake_fetch,
        )
        self.assertEqual(cands_explicit[0]["date"], "2026-12-10")


if __name__ == "__main__":
    unittest.main()
