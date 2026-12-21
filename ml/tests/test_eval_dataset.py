import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from mixed_ml.eval.dataset import (
    _allocate,
    build_pool,
    clause_count,
    ensure_replay_docs_jsonl,
    largest_remainder_alloc,
    legacy_rows_to_documents,
    load_jsonl,
    normalize_text,
    stratified_select,
    write_jsonl,
    write_jsonl_records,
)


def _case(i, expected, code, category="pure_chinese", **extra):
    return {"id": f"c{i}", "category": category, "context": "", "raw_code": code, "expected": expected, **extra}


class NormalizeTextTests(unittest.TestCase):
    def test_casefold_nfkc_and_whitespace(self):
        self.assertEqual(normalize_text("UI 设计稿"), normalize_text("ui设计稿"))
        self.assertEqual(normalize_text("ＡＢＣ"), "abc")


class LegacyConversionTests(unittest.TestCase):
    def test_single_case_and_paragraph(self):
        singles = legacy_rows_to_documents(
            [_case(1, "知道", "vidc", context="我", topic_history=["a"], app_prior="code")], "benchmark_x.jsonl", "wild"
        )
        self.assertEqual(singles[0].doc_id, "benchmark_x:c1")
        self.assertEqual(singles[0].app_prior, "code")
        self.assertEqual(singles[0].setup, {"topic_history": ["a"]})
        para = legacy_rows_to_documents(
            [{"id": "p1", "domain": "wiki", "source": "s", "app_prior": "balanced",
              "sentences": [{"raw_code": "aa", "expected": "啊"}, {"raw_code": "bb", "expected": "吧"}]}],
            "benchmark_paragraphs.jsonl", "paragraph",
        )
        self.assertEqual(len(para[0].clauses), 2)
        self.assertEqual(para[0].stratum, ("paragraph", "wiki"))

    def test_duplicate_source_ids_are_disambiguated(self):
        docs = legacy_rows_to_documents(
            [_case(1, "第一句", "diyiju"), _case(1, "第二句", "dierju")],
            "benchmark_all.jsonl",
            "curated",
        )
        self.assertEqual([d.doc_id for d in docs], ["benchmark_all:c1", "benchmark_all:c1#2"])


class BuildPoolTests(unittest.TestCase):
    def test_priority_dedup_and_train_overlap(self):
        high = legacy_rows_to_documents([_case(1, "UI 设计稿", "uisjgk")], "high.jsonl", "curated")
        low = legacy_rows_to_documents(
            [_case(2, "ui设计稿", "uisjgk"), _case(3, "训练句", "xpliju"), _case(4, "新句子", "xnjuzi")], "low.jsonl", "wild"
        )
        pool, stats = build_pool([("high", high), ("low", low)], [{"expected": "训练句", "raw_code": "zzzz"}])
        self.assertEqual([d.doc_id for d in pool], ["high:c1", "low:c4"])
        self.assertEqual(stats.dropped_duplicate_docs, 1)
        self.assertEqual(stats.dropped_train_overlap_docs, 1)

    def test_paragraph_dropped_when_any_clause_duplicates(self):
        single = legacy_rows_to_documents([_case(1, "吧", "bb")], "s.jsonl", "wild")
        para = legacy_rows_to_documents(
            [{"id": "p", "sentences": [{"raw_code": "aa", "expected": "啊"}, {"raw_code": "bb", "expected": "吧"}]}],
            "p.jsonl", "paragraph",
        )
        pool, _ = build_pool([("s", single), ("p", para)], [])
        self.assertEqual([d.doc_id for d in pool], ["s:c1"])


class StratifiedSelectTests(unittest.TestCase):
    def _pool(self):
        rows_a = [_case(i, f"中{i}", f"a{i}", category="pure_chinese") for i in range(300)]
        rows_b = [_case(i, f"英{i}", f"b{i}", category="mixed_single_en") for i in range(100)]
        rows_c = [_case(i, f"外{i}", f"c{i}") for i in range(400)]
        return (
            legacy_rows_to_documents(rows_a + rows_b, "w.jsonl", "wild")
            + legacy_rows_to_documents(rows_c, "o.jsonl", "ood")
        )

    def test_budget_shares_and_determinism(self):
        pool = self._pool()
        shares = {"wild": 0.6, "ood": 0.4}
        a = stratified_select(pool, 200, seed=7, slice_shares=shares)
        b = stratified_select(list(reversed(pool)), 200, seed=7, slice_shares=shares)
        self.assertEqual([d.doc_id for d in a], [d.doc_id for d in b])
        self.assertEqual(clause_count(a), 200)
        wild = [d for d in a if d.slice == "wild"]
        self.assertEqual(len(wild), 120)
        self.assertEqual(sum(1 for d in wild if d.clauses[0].category == "pure_chinese"), 90)
        c = stratified_select(pool, 200, seed=8, slice_shares=shares)
        self.assertNotEqual([d.doc_id for d in a], [d.doc_id for d in c])

    def test_allocate_caps_at_stratum_size(self):
        self.assertIs(_allocate, largest_remainder_alloc)
        self.assertEqual(largest_remainder_alloc(10, {"x": 2, "y": 100}), {"x": 0, "y": 10})
        self.assertEqual(sum(largest_remainder_alloc(51, {"x": 30, "y": 70}).values()), 51)
        self.assertEqual(largest_remainder_alloc(500, {"x": 3, "y": 4}), {"x": 3, "y": 4})


class ReplayDocAndJsonlHelpersTests(unittest.TestCase):
    def test_write_jsonl_records_and_write_jsonl_return_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec_path = root / "nested" / "records.jsonl"
            digest = write_jsonl_records(rec_path, [{"a": 1, "zh": "你好"}, {"a": 2}])
            raw = rec_path.read_text(encoding="utf-8")
            self.assertEqual(digest, hashlib.sha256(raw.encode("utf-8")).hexdigest())
            self.assertEqual(load_jsonl(rec_path), [{"a": 1, "zh": "你好"}, {"a": 2}])

            docs = legacy_rows_to_documents([_case(1, "你好", "nihc")], "d.jsonl", "wild")
            doc_path = root / "docs.jsonl"
            doc_digest = write_jsonl(doc_path, docs)
            self.assertEqual(doc_digest, hashlib.sha256(doc_path.read_bytes()).hexdigest())

    def test_ensure_replay_docs_jsonl_handles_missing_empty_doc_and_flat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "missing.jsonl"
            out = root / "out.jsonl"
            self.assertEqual(
                ensure_replay_docs_jsonl(missing, out, slice_name="external_cs"),
                missing,
            )

            empty = root / "empty.jsonl"
            empty.write_text("\n  \n", encoding="utf-8")
            self.assertEqual(
                ensure_replay_docs_jsonl(empty, out, slice_name="external_cs"),
                empty,
            )

            already_doc = root / "already_doc.jsonl"
            write_jsonl_records(already_doc, [{"doc_id": "d1", "clauses": [{"expected": "你好", "raw_code": "nihc"}]}])
            self.assertEqual(
                ensure_replay_docs_jsonl(already_doc, out, slice_name="external_cs"),
                already_doc,
            )

            flat = root / "flat.jsonl"
            write_jsonl_records(
                flat,
                [
                    {"id": "row_1", "expected": "你好", "raw_code": "nihc", "context": "前文", "app_prior": "code", "category": "mixed"},
                    {"expected": "世界", "raw_code": "uijp", "hotwords": ["ignored"]},
                ],
            )
            converted = ensure_replay_docs_jsonl(
                flat,
                out,
                slice_name="local_replay",
                domain="local_replay",
                source="friction_log",
                default_category="real_pain",
                id_prefix="local",
                id_width=4,
                include_setup=False,
            )
            self.assertEqual(converted, out)
            docs = load_jsonl(converted)
            self.assertEqual(len(docs), 2)
            self.assertEqual(docs[0]["doc_id"], "row_1")
            self.assertEqual(docs[0]["slice"], "local_replay")
            self.assertEqual(docs[0]["domain"], "local_replay")
            self.assertEqual(docs[0]["source"], "friction_log")
            self.assertEqual(docs[0]["preceding_context"], "前文")
            self.assertEqual(docs[0]["app_prior"], "code")
            self.assertEqual(docs[0]["clauses"][0]["category"], "mixed")
            self.assertEqual(docs[1]["doc_id"], "local_0002")
            self.assertEqual(docs[1]["clauses"][0]["category"], "real_pain")
            self.assertEqual(docs[1]["setup"], {})


if __name__ == "__main__":
    unittest.main()
