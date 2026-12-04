"""Xuất ranking test của ItemKNN chọn trên validation để chấm bằng bộ chấm chung.

``src.arrec_vs_itemknn`` chọn cấu hình (k, shrink) trên validation và chỉ ghi điểm tổng hợp.
Script này dựng lại đúng cấu hình đã chọn trong ``reports/arrec_vs_itemknn.json``, ghi top-K
theo từng user (chưa lọc item đã xem) và chỉ ghi file khi Recall/NDCG khớp số đã báo cáo.
"""

import argparse
import json
import math
from pathlib import Path

from src.arrec_vs_itemknn import KS, itemknn_weights, read_split_rows, train_user_item
from src.baselines import rank_itemknn
from src.evaluate import build_evaluation_context, evaluate, load_split
from src.preprocessing import read_records, verify_preprocessed

ROOT = Path(__file__).resolve().parents[1]
MODEL = "ItemKNN (chọn trên validation)"
METRICS = ("recall@5", "recall@10", "ndcg@5", "ndcg@10")


def selected_config(report):
    chosen = report["itemknn_selected"]
    return int(chosen["k"]), float(chosen["shrink"]), report["splits"]["test"]["models"][MODEL]


def export(processed, splits, reference_path, output, *, overwrite=False):
    if output.exists() and not overwrite:
        raise FileExistsError(output)
    verify_preprocessed(processed, splits)
    k, shrink, reference = selected_config(json.loads(reference_path.read_text(encoding="utf-8")))
    train = [row for _, row in read_records(processed / "train_sequences.jsonl")]
    catalog = build_evaluation_context(train, (row for _, row in read_records(processed / "items.jsonl"))).catalog
    weights = itemknn_weights(train_user_item(processed / "train_sequences.jsonl", len(catalog)), k=k, shrink=shrink)
    test_path = processed / "test.jsonl"
    rankings = rank_itemknn(weights, read_split_rows(test_path), catalog, max(KS))
    scores = evaluate(rankings, load_split(test_path), ks=KS, exclude_seen=False)
    if any(not math.isclose(scores[key], reference[key], rel_tol=0, abs_tol=1e-9) for key in METRICS):
        raise ValueError(f"Điểm test lệch {reference_path.name}: {[(key, scores[key], reference[key]) for key in METRICS]}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for user in sorted(rankings):
            stream.write(json.dumps({"user_id": int(user), "ranked_items": [int(i) for i in rankings[user]]}) + "\n")
    return {"k": k, "shrink": shrink, "users": len(rankings), **{key: scores[key] for key in METRICS}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data" / "splits")
    parser.add_argument("--reference", type=Path, default=ROOT / "reports" / "arrec_vs_itemknn.json")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments" / "rq4" / "itemknn_val_selected" / "test" / "rankings.jsonl")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(export(args.processed_dir, args.splits_dir, args.reference, args.output, overwrite=args.overwrite)))


if __name__ == "__main__":
    main()
