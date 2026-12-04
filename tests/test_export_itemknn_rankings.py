"""Unit test cho scripts/export_itemknn_rankings.py trên dữ liệu tổng hợp nhỏ."""
import json

import pytest

from scripts import export_itemknn_rankings as E
from src.arrec_vs_itemknn import itemknn_weights, read_split_rows, train_user_item
from src.baselines import rank_itemknn
from src.evaluate import evaluate, load_rankings, load_split
from src.preprocessing import sha256_file, write_json


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def case(tmp_path):
    processed, splits = tmp_path / "processed", tmp_path / "splits"
    processed.mkdir()
    splits.mkdir()
    items = [{"item_id": item, "metadata": {"categories": [["Beauty", str(item % 3)]]}} for item in range(1, 13)]
    histories = {1: [1, 2, 3], 2: [2, 3, 4], 3: [3, 4, 5, 6], 4: [1, 5, 7], 5: [6, 7, 8, 9]}
    train = [{"user_id": user, "item_ids": history} for user, history in histories.items()]
    test = [{"user_id": user, "target": target, "history": histories[user], "seen_item_ids": sorted(set(histories[user]))}
            for user, target in zip(histories, (4, 5, 7, 2, 10))]
    for name, rows in (("items.jsonl", items), ("train_sequences.jsonl", train), ("test.jsonl", test)):
        write_jsonl(processed / name, rows)
    write_json(splits / "manifest.json", {"artifacts": {
        path.name: {"sha256": sha256_file(path), "size_bytes": path.stat().st_size} for path in processed.iterdir()
    }})
    # Điểm tham chiếu tính trực tiếp từ hàm của src.arrec_vs_itemknn với k = 2, shrink = 1.
    weights = itemknn_weights(train_user_item(processed / "train_sequences.jsonl", 12), k=2, shrink=1.0)
    rankings = rank_itemknn(weights, read_split_rows(processed / "test.jsonl"), set(range(1, 13)), 10)
    scores = evaluate(rankings, load_split(processed / "test.jsonl"), ks=(5, 10))
    reference = {"itemknn_selected": {"k": 2, "shrink": 1.0},
                 "splits": {"test": {"models": {E.MODEL: {key: scores[key] for key in E.METRICS}}}}}
    reference_path = tmp_path / "arrec_vs_itemknn.json"
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    return processed, splits, reference_path, rankings, scores


def test_export_writes_rankings_matching_reported_scores(case, tmp_path):
    processed, splits, reference_path, rankings, scores = case
    output = tmp_path / "out" / "rankings.jsonl"
    summary = E.export(processed, splits, reference_path, output)
    assert (summary["k"], summary["shrink"], summary["users"]) == (2, 1.0, 5)
    assert load_rankings(output) == {user: [int(i) for i in ranked] for user, ranked in rankings.items()}
    assert summary["ndcg@10"] == scores["ndcg@10"]
    with pytest.raises(FileExistsError):
        E.export(processed, splits, reference_path, output)
    E.export(processed, splits, reference_path, output, overwrite=True)


def test_export_refuses_scores_that_differ_from_report(case, tmp_path):
    processed, splits, reference_path, _, scores = case
    report = json.loads(reference_path.read_text(encoding="utf-8"))
    report["splits"]["test"]["models"][E.MODEL]["ndcg@10"] = scores["ndcg@10"] + 1e-6
    reference_path.write_text(json.dumps(report), encoding="utf-8")
    output = tmp_path / "out" / "rankings.jsonl"
    with pytest.raises(ValueError, match="lệch"):
        E.export(processed, splits, reference_path, output)
    assert not output.exists()


def test_export_uses_configuration_from_report(case, tmp_path):
    processed, splits, reference_path, _, _ = case
    report = json.loads(reference_path.read_text(encoding="utf-8"))
    report["itemknn_selected"] = {"k": 1, "shrink": 0.0}
    reference_path.write_text(json.dumps(report), encoding="utf-8")
    weights = itemknn_weights(train_user_item(processed / "train_sequences.jsonl", 12), k=1, shrink=0.0)
    rankings = rank_itemknn(weights, read_split_rows(processed / "test.jsonl"), set(range(1, 13)), 10)
    scores = evaluate(rankings, load_split(processed / "test.jsonl"), ks=(5, 10))
    report["splits"]["test"]["models"][E.MODEL] = {key: scores[key] for key in E.METRICS}
    reference_path.write_text(json.dumps(report), encoding="utf-8")
    summary = E.export(processed, splits, reference_path, tmp_path / "r.jsonl")
    assert (summary["k"], summary["shrink"]) == (1, 0.0)
