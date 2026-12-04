"""Kiểm tra trích số liệu và vẽ hình RQ2 trên dữ liệu nhỏ."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from src.rq2_figures import GROUPS, VARIANTS, alignment_series, main, order_series

ALIGNMENT = {"rules": [
    {"min_support": 0.001, "n_pairs_used": 200,
     "vs_random_catalog": {"rate_at_threshold": 0.155, "null_rate_at_threshold": 0.01, "threshold": 2},
     "permutation": {"permuted_rate_at_threshold": 0.02}},
    {"min_support": 0.5, "n_pairs_used": 0},  # mức không có cặp bị bỏ
]}
ORDER = {"prediction": {"3": {"models": {
    name: {"ndcg@10": 0.03 + i / 100, "ndcg@10[nhãn trùng ngày]": 0.04 + i / 100, "ndcg@10[nhãn muộn hơn]": 0.02 + i / 100}
    for i, (name, _) in enumerate(VARIANTS)}}}}


class SeriesTests(unittest.TestCase):
    def test_alignment_series_values_and_skips_empty_levels(self):
        rows = alignment_series(ALIGNMENT)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1:], (0.155, 0.02, 0.01, 2))

    def test_alignment_series_rejects_no_pairs(self):
        with self.assertRaises(ValueError):
            alignment_series({"rules": [{"min_support": 0.5, "n_pairs_used": 0}]})

    def test_order_series_follows_group_order(self):
        series = order_series(ORDER)
        self.assertEqual(series["unordered"], [0.03, 0.04, 0.02])
        self.assertEqual(len(series), len(VARIANTS))
        self.assertTrue(all(len(v) == len(GROUPS) for v in series.values()))

    def test_order_series_missing_threshold_is_key_error(self):
        with self.assertRaises(KeyError):
            order_series(ORDER, min_count="12")

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "CI không cài matplotlib")
    def test_main_writes_both_figures_and_reports_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.json").write_text(json.dumps(ALIGNMENT), encoding="utf-8")
            (root / "o.json").write_text(json.dumps(ORDER), encoding="utf-8")
            args = ["--alignment", str(root / "a.json"), "--order", str(root / "o.json"),
                    "--alignment-figure", str(root / "f1.png"), "--order-figure", str(root / "f2.png")]
            self.assertEqual(main(args), 0)
            self.assertGreater((root / "f1.png").stat().st_size, 0)
            self.assertGreater((root / "f2.png").stat().st_size, 0)
            self.assertEqual(main(["--alignment", str(root / "missing.json"), "--order", str(root / "o.json")]), 1)


if __name__ == "__main__":
    unittest.main()
