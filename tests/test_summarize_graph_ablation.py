"""Unit test cho scripts/summarize_graph_ablation.py trên dữ liệu tổng hợp nhỏ."""
import json

import numpy as np
import pytest
from scipy.stats import spearmanr

from scripts import summarize_graph_ablation as S
from src.preprocessing import sha256_file, write_json


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def case(tmp_path):
    processed, splits, runs = tmp_path / "processed", tmp_path / "splits", tmp_path / "runs"
    for folder in (processed, splits, runs):
        folder.mkdir()
    # 6 item; item 1–2 phổ biến nhất trong train nên là head (20% catalog làm tròn lên).
    items = [{"item_id": item, "metadata": {"categories": [["Beauty"]]}} for item in range(1, 7)]
    train = [{"user_id": 1, "item_ids": [1, 1, 2]}, {"user_id": 2, "item_ids": [1, 2, 3]}]
    test = [{"user_id": 1, "target": 6, "history": [1, 1, 2], "seen_item_ids": [1, 2]},
            {"user_id": 2, "target": 5, "history": [1, 2, 3], "seen_item_ids": [1, 2, 3]}]
    for name, rows in (("items.jsonl", items), ("train_sequences.jsonl", train), ("test.jsonl", test)):
        write_jsonl(processed / name, rows)
    write_json(splits / "manifest.json", {"artifacts": {
        path.name: {"sha256": sha256_file(path), "size_bytes": path.stat().st_size} for path in processed.iterdir()
    }})
    report = {"inputs_sha256": {"test": sha256_file(processed / "test.jsonl")}, "runs": {}}
    for mode, rankings in (("native", {1: [1, 3, 4], 2: [1, 4, 5]}), ("random_matched", {1: [3, 4, 5], 2: [4, 5, 6]})):
        (runs / mode).mkdir()
        path = runs / mode / "rankings.jsonl"
        write_jsonl(path, [{"user_id": user, "ranked_items": ranked} for user, ranked in rankings.items()])
        report["runs"][mode] = {"ranking_sha256": sha256_file(path)}
    # Bậc vào (bỏ tự nối): item 1 -> 2, item 4 -> 3, còn lại 1 hoặc 0.
    adjacency = np.array([[1, 4, 2], [2, 1, 4], [3, 1, 4], [4, 5, 0], [5, 6, 0], [6, 3, 0]])
    np.save(tmp_path / "adjacency.npy", adjacency)
    return report, runs, tmp_path / "adjacency.npy", processed, splits


def test_summarize_counts_unseen_items_and_reference_indegree(case):
    result = S.summarize(*case)
    native, random = result["runs"]["native"], result["runs"]["random_matched"]
    # native: user 1 xem item 1 -> chưa xem 3, 4; user 2 xem item 1 -> chưa xem 4, 5.
    assert native["seen_slot_share@10"] == pytest.approx(2 / 6)
    assert native["users_with_seen_item_in_top_10"] == 2
    assert native["coverage@10_unseen"] == pytest.approx(3 / 6)
    # random_matched không gợi ý item đã xem: phủ 3, 4, 5, 6.
    assert random["seen_slot_share@10"] == 0
    assert random["coverage@10_unseen"] == pytest.approx(4 / 6)
    indegree = [2, 1, 1, 3, 1, 1]
    assert native["spearman_reference_indegree_vs_top10_count"] == pytest.approx(
        spearmanr(indegree, [2, 0, 1, 2, 1, 0]).statistic)


def test_summarize_refuses_ranking_that_differs_from_report(case):
    report, runs, adjacency, processed, splits = case
    write_jsonl(runs / "native" / "rankings.jsonl", [{"user_id": 1, "ranked_items": [3]}, {"user_id": 2, "ranked_items": [4]}])
    with pytest.raises(ValueError, match="ranking khác"):
        S.summarize(report, runs, adjacency, processed, splits)


def test_summarize_refuses_other_test_split(case):
    report, runs, adjacency, processed, splits = case
    report["inputs_sha256"]["test"] = "0" * 64
    with pytest.raises(ValueError, match="test.jsonl"):
        S.summarize(report, runs, adjacency, processed, splits)
