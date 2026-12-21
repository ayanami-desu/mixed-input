import unittest

from mixed_ml.eval.dataset import (
    _allocate,
    build_pool,
    clause_count,
    legacy_rows_to_documents,
    normalize_text,
    stratified_select,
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
        self.assertEqual(_allocate(10, {"x": 2, "y": 100}), {"x": 0, "y": 10})
        self.assertEqual(sum(_allocate(51, {"x": 30, "y": 70}).values()), 51)
        self.assertEqual(_allocate(500, {"x": 3, "y": 4}), {"x": 3, "y": 4})


if __name__ == "__main__":
    unittest.main()
