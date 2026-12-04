"""Số liệu bổ sung cho thí nghiệm ablation đồ thị, tính trên CPU từ ranking đã ghi.

Không chạy lại RPG. Với mỗi lượt trong ``reports/rpg_graph_ablation.json``, script kiểm SHA-256
của ``rankings.jsonl`` rồi tính coverage@10 và long-tail@10 chỉ trên item chưa xem (không nhãn
test nào là item đã xem) và Spearman giữa bậc vào của adjacency tham chiếu (CPU, RQ3) với số lần
mỗi item xuất hiện trong top-10. Kết quả ghi vào khóa ``post_hoc`` của báo cáo JSON.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from scripts.analyze_rq4 import graph_indegree, unseen_exposure
from src.evaluate import build_evaluation_context, load_rankings, load_split
from src.preprocessing import ROOT, read_records, sha256_file, verify_preprocessed, write_json


def top10_counts(rankings, n_items):
    counts = Counter(item for ranked in rankings.values() for item in ranked[:10])
    return np.array([counts[item] for item in range(1, n_items + 1)])


def summarize(report, runs_dir, adjacency_path, processed, splits):
    verify_preprocessed(processed, splits)
    test_path = processed / "test.jsonl"
    if sha256_file(test_path) != report["inputs_sha256"]["test"]:
        raise ValueError("test.jsonl khác lượt chạy ablation")
    split = load_split(test_path)
    train = [row for _, row in read_records(processed / "train_sequences.jsonl")]
    context = build_evaluation_context(train, (row for _, row in read_records(processed / "items.jsonl")))
    n_items = len(context.catalog)
    indegree = graph_indegree(np.load(adjacency_path, allow_pickle=False), n_items)
    runs = {}
    for mode, run in report["runs"].items():
        path = runs_dir / mode / "rankings.jsonl"
        if sha256_file(path) != run["ranking_sha256"]:
            raise ValueError(f"{path}: ranking khác lượt đã báo cáo")
        rankings = load_rankings(path)
        if rankings.keys() != split.keys():
            raise ValueError(f"{path}: ranking không khớp user test")
        counts = top10_counts(rankings, n_items)
        runs[mode] = {
            **unseen_exposure(rankings, split, context.head_items, n_items),
            "spearman_reference_indegree_vs_top10_count": float(spearmanr(indegree, counts).statistic),
        }
    return {
        "reference_adjacency_sha256": sha256_file(adjacency_path),
        "note": "Bậc vào lấy từ adjacency CPU của RQ3 (khác adjacency GPU ở 12/12.101 hàng).",
        "runs": runs,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "rpg_graph_ablation.json")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "experiments" / "rpg_graph_ablation")
    parser.add_argument("--reference-adjacency", type=Path,
                        default=ROOT / "experiments" / "graph_hubness" / "adjacency.npy")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data" / "splits")
    args = parser.parse_args(argv)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    report["post_hoc"] = summarize(report, args.runs_dir, args.reference_adjacency, args.processed_dir, args.splits_dir)
    write_json(args.report, report)
    print(json.dumps(report["post_hoc"]["runs"], indent=2))


if __name__ == "__main__":
    main()
