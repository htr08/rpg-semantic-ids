"""Kiểm tra đo độ khớp luật ↔ ID lai và tỉ lệ phủ luật trên gợi ý đúng bằng ví dụ tính tay."""

import unittest

import numpy as np
import pandas as pd

from src.hybrid_alignment import build_variants, component_split, format_markdown, variant_alignment
from src.rule_coverage import (
    compare_pair,
    coverage_summary,
    covered_users,
    two_proportion_p,
    hit_users,
    wilson_interval,
)


def make_ids(n=40, n_text=4, n_beh=2, seed=0):
    rng = np.random.default_rng(seed)
    text = rng.integers(0, 256, size=(n, n_text))
    beh = rng.integers(0, 256, size=(n, n_beh))
    return text, beh


class BuildVariantsTests(unittest.TestCase):
    def setUp(self):
        text, beh = make_ids()
        self.hyb = np.hstack([text, beh])
        self.pq = np.hstack([text, np.random.default_rng(1).integers(0, 256, size=beh.shape)])
        self.opq = np.random.default_rng(2).integers(0, 256, size=self.hyb.shape)
        perm = np.random.default_rng(3).permutation(len(self.hyb))
        self.shuf = self.hyb.copy()
        self.shuf[:, 4:] = self.hyb[perm, 4:]

    def test_blocks_are_sliced_by_position(self):
        v = build_variants(self.opq, self.pq, self.hyb, self.shuf, n_behavior=2)
        self.assertEqual(v["hyb_text"].shape[1], 4)
        np.testing.assert_array_equal(v["hyb_behavior"], self.hyb[:, 4:])
        np.testing.assert_array_equal(v["hybshuf_behavior"], self.shuf[:, 4:])

    def test_rejects_text_block_not_equal_to_pq(self):
        bad = self.pq.copy()
        bad[0, 0] = (bad[0, 0] + 1) % 256
        with self.assertRaises(ValueError):
            build_variants(self.opq, bad, self.hyb, self.shuf, n_behavior=2)

    def test_rejects_shuffle_that_is_not_a_row_permutation(self):
        bad = self.shuf.copy()
        bad[0, 4] = (bad[0, 4] + 1) % 256
        with self.assertRaises(ValueError):
            build_variants(self.opq, self.pq, self.hyb, bad, n_behavior=2)

    def test_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            build_variants(self.opq[:, :5], self.pq, self.hyb, self.shuf, n_behavior=2)


class VariantAlignmentTests(unittest.TestCase):
    def test_identical_rows_for_rule_pairs_beat_null(self):
        rng = np.random.default_rng(0)
        ids = rng.integers(0, 256, size=(200, 8))
        pairs = np.array([[i, i + 1] for i in range(1, 40, 2)])
        for a, b in pairs:
            ids[b - 1] = ids[a - 1]
        out = variant_alignment(ids, pairs, n_null=2000, n_perm=200, seed=1)
        self.assertEqual(out["mean_shared"], 8.0)
        self.assertEqual(out["rate_at_threshold"], 1.0)
        self.assertLess(out["null_rate_at_threshold"], 0.06)
        self.assertLess(out["permutation"]["p_value_mean"], 0.05)
        self.assertEqual(out["n_positions"], 8)

    def test_markdown_renders(self):
        rng = np.random.default_rng(0)
        ids = rng.integers(0, 256, size=(50, 6))
        pairs = np.array([[1, 2], [3, 4], [5, 6]])
        v = variant_alignment(ids, pairs, 500, 50, 1)
        level = {"min_support": 0.001, "n_pairs_used": 3, "n_unique_pairs_available": 3, "n_items_in_pairs": 6,
                 "count_min": 2, "variants": {n: v for n in ("opq", "pq", "hyb", "hybshuf")}}
        result = {"n_items": 50, "n_transactions": 10, "n_null_pairs": 500, "levels": [level],
                  "inputs": {"hyb": {"file": "h.npy", "sha256": "x"}}}
        self.assertIn("| hyb |", format_markdown(result))


class ComponentSplitTests(unittest.TestCase):
    def test_by_hand(self):
        # cụm {1,2,3} (cặp luật 1-2, 2-3) và cụm {4,5}; cặp cùng cụm không phải cặp luật chỉ có (1,3)
        ids = np.array([[7, 7], [7, 7], [7, 0], [7, 9], [8, 9]])
        out = component_split(ids, np.array([[1, 2], [2, 3], [4, 5]]))
        self.assertEqual(out["n_components"], 2)
        self.assertEqual(out["same_non_rule_mean"], 1.0)
        # khác cụm: (1,4)=1 (1,5)=0 (2,4)=1 (2,5)=0 (3,4)=1 (3,5)=0
        self.assertEqual(out["different_mean"], 0.5)
        self.assertEqual(out["same_pair_share"], 0.4)
        # mã chung cùng cụm: (1,2)=2 (1,3)=1 (2,3)=1 (4,5)=1 = 5 trên tổng 8
        self.assertEqual(out["same_code_share"], 5 / 8)


class CoverageTests(unittest.TestCase):
    def test_wilson_bounds(self):
        low, high = wilson_interval(50, 100)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        self.assertEqual(wilson_interval(0, 0), (None, None))
        self.assertEqual(wilson_interval(0, 10)[0], 0.0)

    def test_summary_by_hand(self):
        hit = [1, 1, 1, 0, 0, 0]
        covered = [1, 0, 0, 1, 0, 0]
        s = coverage_summary(hit, covered)
        self.assertEqual(s["hits"], 3)
        self.assertAlmostEqual(s["coverage_of_hits"]["rate"], 1 / 3)
        self.assertAlmostEqual(s["coverage_of_misses"]["rate"], 1 / 3)
        self.assertAlmostEqual(s["coverage_all_users"]["rate"], 2 / 6)
        self.assertAlmostEqual(s["hits_vs_all_ratio"], 1.0)

    def test_no_hits_gives_none_not_crash(self):
        s = coverage_summary([0, 0], [1, 0])
        self.assertIsNone(s["coverage_of_hits"]["rate"])
        self.assertIsNone(s["hits_vs_all_ratio"])

    def test_pair_groups(self):
        before = [1, 1, 0, 0]
        after = [1, 0, 1, 0]
        covered = [1, 1, 1, 0]
        p = compare_pair(before, after, covered)
        self.assertEqual((p["both"]["n"], p["both"]["of"]), (1, 1))
        self.assertEqual((p["lost"]["n"], p["lost"]["of"]), (1, 1))
        self.assertEqual((p["gained"]["n"], p["gained"]["of"]), (1, 1))

    def test_two_proportion_p(self):
        self.assertAlmostEqual(two_proportion_p(50, 100, 50, 100), 1.0)
        self.assertLess(two_proportion_p(90, 100, 10, 100), 1e-10)
        self.assertIsNone(two_proportion_p(0, 0, 1, 2))
        self.assertIsNone(two_proportion_p(0, 10, 0, 10))
        # tính tay: p1 = 0.6, p2 = 0.4, p gộp 0.5, se = sqrt(0.25 * 0.02) ≈ 0.0707, z ≈ 2.828, p ≈ 0.00468
        self.assertAlmostEqual(two_proportion_p(60, 100, 40, 100), 0.004678, places=4)

    def test_hit_users_uses_top_k_only_and_validates(self):
        split = {1: {"target": 5}, 2: {"target": 9}}
        rankings = {1: [3, 5, 7], 2: [1, 2, 9]}
        np.testing.assert_array_equal(hit_users(rankings, split, [1, 2], 2), [True, False])
        with self.assertRaises(ValueError):
            hit_users(rankings, split, [1, 2], 4)
        with self.assertRaises(ValueError):
            hit_users({1: [5, 6]}, split, [1, 2], 2)

    def test_covered_users_matches_rules(self):
        from src.ar_rec import ARRecommender

        rules = pd.DataFrame({"antecedents": [frozenset({1}), frozenset({2, 3})],
                              "consequents": [frozenset({4}), frozenset({5})],
                              "confidence": [0.5, 0.5], "lift": [2.0, 2.0]})
        rec = ARRecommender(rules, 5, [1, 2, 3, 4, 5])
        split = {1: {"target": 4, "seen_item_ids": [1]},
                 2: {"target": 5, "seen_item_ids": [2]},      # tiền đề {2,3} chưa đủ
                 3: {"target": 5, "seen_item_ids": [2, 3]},
                 4: {"target": 5, "seen_item_ids": [1]}}      # luật khớp nhưng hậu quả khác nhãn
        users, covered = covered_users(rec, split)
        self.assertEqual(users, [1, 2, 3, 4])
        np.testing.assert_array_equal(covered, [True, False, True, False])


if __name__ == "__main__":
    unittest.main()
