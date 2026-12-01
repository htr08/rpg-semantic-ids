"""Kiểm tra bàn giao ranking từ lượt chấm RPG mà không cần checkpoint hay GPU."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from adapters.rpg_rankings import USER_COLUMN, run_with_rankings
from scripts.run_rpg import parse_args
from src.evaluate import load_rankings


class FakeTestDataset:
    def add_column(self, name, values):
        assert name == USER_COLUMN
        return SimpleNamespace(with_format=lambda _: values)


@pytest.fixture
def evaluation(tmp_path):
    mapping = {"id2user": [None, "u1", "u2"], "id2item": [None, "a", "b", "c"]}
    (tmp_path / "id_mapping.json").write_text(json.dumps(mapping), encoding="utf-8")
    rows = [
        {"user_id": 1, "history": [3], "target": 1, "seen_item_ids": [3]},
        {"user_id": 2, "history": [1], "target": 2, "seen_item_ids": [1]},
    ]
    (tmp_path / "test.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    def generate(batch, n_return_sequences):
        assert USER_COLUMN not in batch and n_return_sequences == 2
        return np.array(pipeline.predictions)[..., None], np.array([[3], [2]], dtype=float)

    pipeline = SimpleNamespace(
        accelerator=SimpleNamespace(num_processes=1),
        config={"use_ddp": False, "steps": 0, "topk": [1, 2], "max_item_seq_len": 2},
        raw_dataset=SimpleNamespace(id_mapping={
            "id2user": ["[PAD]", "u1", "u2"], "id2item": ["[PAD]", "a", "b", "c"],
            "user2id": {"[PAD]": 0, "u1": 1, "u2": 2}, "item2id": {"[PAD]": 0, "a": 1, "b": 2, "c": 3},
        }),
        split_datasets={"test": [{"user": "u2", "item_seq": ["a", "b"]},
                                 {"user": "u1", "item_seq": ["c", "a"]}]},
        tokenized_datasets={"test": FakeTestDataset()},
        trainer=SimpleNamespace(model=SimpleNamespace(generate=generate)),
        batch_overrides={},
        predictions=[[1, 2], [3, 1]],
    )

    def run():
        user_ids = pipeline.tokenized_datasets["test"]
        rows = {USER_COLUMN: user_ids, "labels": [[2], [1]], "input_ids": [[1, 0], [3, 0]]}
        rows.update(pipeline.batch_overrides)
        result = pipeline.trainer.model.generate({key: np.array(value) for key, value in rows.items()},
                                                 n_return_sequences=2)
        np.testing.assert_array_equal(result[0].squeeze(-1), pipeline.predictions)
        return {"test_results": {"recall@1": 0, "recall@2": 1, "ndcg@1": 0, "ndcg@2": 1 / np.log2(3)}}

    pipeline.run = run
    return pipeline


def test_export_preserves_native_order_and_seen_items(evaluation, tmp_path):
    output = tmp_path / "rankings.jsonl"
    generate = evaluation.trainer.model.generate
    dataset = evaluation.tokenized_datasets["test"]
    visited = {}
    _, users, top_k = run_with_rankings(evaluation, tmp_path, output, visited=visited)

    assert (users, top_k) == (2, 2)
    # Cả hai nhãn ở hạng 2 sau một item đã xem. Nếu loại item đó, NDCG@1 thành 1.
    assert load_rankings(output) == {1: [3, 1], 2: [1, 2]}
    assert visited == {1: 2, 2: 3}
    assert evaluation.trainer.model.generate is generate
    assert evaluation.tokenized_datasets["test"] is dataset


def test_export_rejects_mismatched_split_before_running(evaluation, tmp_path):
    evaluation.split_datasets["test"][0]["item_seq"] = ["c", "b", "b"]
    output = tmp_path / "rankings.jsonl"

    with pytest.raises(ValueError, match="lệch split chung"):
        run_with_rankings(evaluation, tmp_path, output)
    assert not output.exists()


@pytest.mark.parametrize("changes, message", [
    ({"labels": [[1], [1]]}, "nhãn của batch test không khớp"),
    ({USER_COLUMN: [2, 2], "labels": [[2], [2]], "input_ids": [[1, 0], [1, 0]]}, "User 2 bị lặp"),
    ({USER_COLUMN: [2, 99]}, "User 99"),
    ({"input_ids": [[3, 0], [1, 0]]}, "Lịch sử của batch test không khớp user 2"),
    ({"input_ids": [[1, 2], [3, 0]]}, "Lịch sử của batch test không khớp user 2"),
])
def test_export_rejects_bad_batch_identity(evaluation, tmp_path, changes, message):
    evaluation.batch_overrides.update(changes)
    output = tmp_path / "rankings.jsonl"
    with pytest.raises(ValueError, match=message):
        run_with_rankings(evaluation, tmp_path, output)
    assert not output.exists()


@pytest.mark.parametrize("predictions", [
    [[1, 1], [3, 1]],
    [[0, 2], [3, 1]],
    [[4, 2], [3, 1]],
    [[1], [3]],
])
def test_export_rejects_invalid_ranked_items(evaluation, tmp_path, predictions):
    evaluation.predictions = predictions
    output = tmp_path / "rankings.jsonl"
    with pytest.raises(ValueError, match="thiếu item, có item trùng hoặc ID ngoài catalog"):
        run_with_rankings(evaluation, tmp_path, output)
    assert not output.exists()


def test_export_rejects_incomplete_ranking(evaluation, tmp_path):
    evaluation.run = lambda: {}
    with pytest.raises(ValueError, match="Ranking không đủ user test"):
        run_with_rankings(evaluation, tmp_path, tmp_path / "rankings.jsonl")


def test_export_rejects_mismatched_mapping(evaluation, tmp_path):
    evaluation.raw_dataset.id_mapping["item2id"]["a"] = 2
    with pytest.raises(ValueError, match="Mapping item của RPG không khớp"):
        run_with_rankings(evaluation, tmp_path, tmp_path / "rankings.jsonl")


def test_export_rejects_incomplete_raw_test_cohort(evaluation, tmp_path):
    evaluation.split_datasets["test"].pop()
    with pytest.raises(ValueError, match="Tập user test của RPG không khớp"):
        run_with_rankings(evaluation, tmp_path, tmp_path / "rankings.jsonl")


@pytest.mark.parametrize("config, num_processes, message", [
    ({"use_ddp": True}, 1, "một tiến trình"),
    ({}, 2, "một tiến trình"),
    ({"steps": 1}, 1, "steps=0"),
    ({"steps": None}, 1, "steps=0"),
])
def test_export_rejects_unsupported_pipeline_before_evaluation(evaluation, tmp_path, config, num_processes, message):
    evaluation.config.update(config)
    evaluation.accelerator.num_processes = num_processes
    evaluation.run = lambda: pytest.fail("không được chạy pipeline")
    with pytest.raises(ValueError, match=message):
        run_with_rankings(evaluation, tmp_path, tmp_path / "rankings.jsonl")


def test_export_refuses_to_overwrite_before_running(evaluation, tmp_path):
    output = tmp_path / "rankings.jsonl"
    output.write_text("ranking cũ", encoding="utf-8")
    evaluation.run = lambda: pytest.fail("không được chạy pipeline")
    with pytest.raises(FileExistsError):
        run_with_rankings(evaluation, tmp_path, output)
    assert output.read_text(encoding="utf-8") == "ranking cũ"


def test_export_overwrites_only_when_requested(evaluation, tmp_path):
    output = tmp_path / "rankings.jsonl"
    output.write_text("ranking cũ", encoding="utf-8")
    run_with_rankings(evaluation, tmp_path, output, overwrite=True)
    assert load_rankings(output) == {1: [3, 1], 2: [1, 2]}


def test_metric_mismatch_does_not_publish_rankings(evaluation, tmp_path):
    run = evaluation.run

    def mismatched_run():
        result = run()
        result["test_results"]["ndcg@2"] = 0
        return result

    evaluation.run = mismatched_run
    output = tmp_path / "rankings.jsonl"
    visited = {}
    with pytest.raises(ValueError, match="ndcg@2 lệch"):
        run_with_rankings(evaluation, tmp_path, output, visited=visited)
    assert not output.exists()
    assert visited == {}


def test_export_requires_a_checkpoint():
    with pytest.raises(SystemExit):
        parse_args(["--rankings-output", "rankings.jsonl"])
