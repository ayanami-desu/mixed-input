import unittest

from mixed_ml.eval.stats import clopper_pearson_upper, paired_cluster_bootstrap, per_document_ratio


class PairedClusterBootstrapTests(unittest.TestCase):
    def test_identical_runs_have_zero_delta(self):
        runs = {f"d{i}": (float(i % 3), 10.0) for i in range(200)}
        r = paired_cluster_bootstrap(runs, dict(runs), n_resamples=300)
        self.assertEqual(r.delta, 0.0)
        self.assertEqual((r.ci_low, r.ci_high), (0.0, 0.0))
        self.assertEqual(r.verdict, "no_significant_change")

    def test_clear_improvement_and_regression(self):
        base = {f"d{i}": (2.0 + (i % 2), 10.0) for i in range(300)}
        better = {k: (v[0] - 1.0, v[1]) for k, v in base.items()}
        self.assertEqual(paired_cluster_bootstrap(base, better, n_resamples=300).verdict, "improved")
        self.assertEqual(paired_cluster_bootstrap(better, base, n_resamples=300).verdict, "regressed")
        # Higher-is-better metrics flip the verdict.
        self.assertEqual(
            paired_cluster_bootstrap(base, better, n_resamples=300, lower_is_better=False).verdict, "regressed"
        )

    def test_single_document_flip_is_not_significant(self):
        base = {f"d{i}": (1.0, 10.0) for i in range(500)}
        cur = dict(base)
        cur["d0"] = (3.0, 10.0)
        r = paired_cluster_bootstrap(base, cur, n_resamples=500)
        self.assertGreater(r.delta, 0.0)
        self.assertEqual(r.verdict, "no_significant_change")

    def test_only_paired_documents_are_compared(self):
        r = paired_cluster_bootstrap({"a": (1.0, 10.0), "b": (5.0, 10.0)}, {"a": (1.0, 10.0)}, n_resamples=50)
        self.assertEqual(r.n_docs, 1)
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap({"a": (1.0, 1.0)}, {"b": (1.0, 1.0)})

    def test_per_document_ratio(self):
        rows = [
            {"doc": "p1", "extra": 1, "chars": 5},
            {"doc": "p1", "extra": 0, "chars": 7},
            {"doc": "s1", "extra": 2, "chars": 4},
        ]
        self.assertEqual(per_document_ratio(rows, "doc", "extra", "chars"), {"p1": (1.0, 12.0), "s1": (2.0, 4.0)})

    def test_clopper_pearson_upper_bounds(self):
        self.assertIsNone(clopper_pearson_upper(0, 0))
        self.assertEqual(clopper_pearson_upper(5, 5), 1.0)
        # 0/300 -> 1 - 0.05^(1/300) ≈ 0.009936 (< 1.0%)
        ucb_zero = clopper_pearson_upper(0, 300)
        self.assertIsNotNone(ucb_zero)
        self.assertLess(ucb_zero, 0.01)
        self.assertGreater(ucb_zero, 0.009)
        # 3/1000 -> ~0.00773 (< 1.0%)
        ucb_pos = clopper_pearson_upper(3, 1000)
        self.assertIsNotNone(ucb_pos)
        self.assertLess(ucb_pos, 0.01)
        self.assertGreater(ucb_pos, 0.005)


if __name__ == "__main__":
    unittest.main()
