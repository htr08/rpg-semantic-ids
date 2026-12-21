"""Kiểm tra gộp điểm theo user, phân khúc train và phép đo hub trong top-10."""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from scripts.analyze_rq4 import (
    METRICS, add_holm, analyze, compare_training_seeds, exposure, graph_indegree, group_comparison_pairs,
    group_scores, holm,
    cold_start_by_model, compare_in_group, format_p_value, load_model, reference_graph, seed_spread,
    segment_users, unseen_exposure,
)
from src.evaluate import build_evaluation_context, main as evaluate
from src.preprocessing import sha256_file, write_json, write_jsonl


@pytest.fixture
def evaluation_runs(tmp_path):
    inputs = {"split": "test-sha", "train": "train-sha", "items": "items-sha", "manifest": "manifest-sha"}
    dirs = {42: str(tmp_path / "first"), 43: str(tmp_path / "second")}
    for path, rows in zip(map(Path, dirs.values()), [[(1, 1.0), (2, 0.0)], [(2, 0.5), (1, 0.5)]],
                          strict=True):
        path.mkdir()
        ranking_path = path / "rankings.jsonl"
        ranking_path.write_text("ranking", encoding="utf-8")
        (path / "per_user.csv").write_text("user_id,ndcg@10\n" + "".join(f"{uid},{score}\n" for uid, score in rows),
                                           encoding="utf-8")
        metrics = {
            "split": "test", "protocol": {"exclude_seen": False, "ks": [5, 10]}, "counts": {"users": len(rows)},
            "metrics": dict.fromkeys(METRICS, 0.5),
            "inputs": {**{key: {"sha256": value} for key, value in inputs.items()},
                       "rankings": {"sha256": sha256_file(ranking_path)}},
        }
        (path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return dirs, inputs


def test_load_model_pairs_by_user(evaluation_runs):
    dirs, inputs = evaluation_runs
    aggregated, scores = load_model(dirs, [1, 2], inputs)

    assert scores == {1: 0.75, 2: 0.25}
    assert aggregated["metrics"]["ndcg@10"] == {"mean": 0.5, "sample_std": 0.0}
    assert aggregated["runs"]["42"]["metrics"]["ndcg@10"] == 0.5


def test_load_model_rejects_replaced_rankings(evaluation_runs):
    dirs, inputs = evaluation_runs
    (Path(dirs[43]) / "rankings.jsonl").write_text("replacement", encoding="utf-8")
    with pytest.raises(ValueError, match="ranking không khớp"):
        load_model(dirs, [1, 2], inputs)


def test_load_model_rejects_changed_protocol_and_scores(evaluation_runs):
    dirs, inputs = evaluation_runs
    with pytest.raises(ValueError, match="Danh sách user"):
        load_model(dirs, [1, 3], inputs)
    with pytest.raises(ValueError, match="lệch protocol"):
        load_model(dirs, [1, 2], {**inputs, "train": "other"})
    (Path(dirs[43]) / "per_user.csv").write_text("user_id,ndcg@10\n1,0.1\n2,0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="không khớp số tổng hợp"):
        load_model(dirs, [1, 2], inputs)


@pytest.fixture
def segmentation_case():
    histories = [[1, 1], [1, 1, 1], [2, 3, 2, 3], [2, 3, 2, 3, 2]]
    train = [{"user_id": i, "item_ids": history} for i, history in enumerate(histories, 1)]
    catalog = [
        {"item_id": i, "metadata": {"categories": [[category]]}}
        for i, category in enumerate(("A", "B", "C"), 1)
    ]
    return histories, build_evaluation_context(train, catalog)


def test_segments_use_train_features_and_keep_each_user_once(segmentation_case):
    histories, context = segmentation_case
    masks, profiles, method = segment_users(histories, context, n_clusters=2, seed=42)

    np.testing.assert_array_equal(np.sum(masks, axis=0), [1, 1, 1, 1])
    assert [profile["mean_history_length"] for profile in profiles] == [2.5, 4.5]
    assert [profile["mean_head_share"] for profile in profiles] == [1, 0]
    assert method["users_with_imputed_diversity"] == 0


def test_segmentation_imputes_train_median_for_single_item_user(segmentation_case):
    histories, context = segmentation_case
    masks, _, method = segment_users([*histories, [1]], context, n_clusters=2, seed=42)
    np.testing.assert_array_equal(np.sum(masks, axis=0), [1, 1, 1, 1, 1])
    assert method["users_with_imputed_diversity"] == 1
    assert method["imputed_diversity"] == pytest.approx(0.3)


def test_segmentation_rejects_histories_without_measurable_diversity(segmentation_case):
    _, context = segmentation_case
    with pytest.raises(ValueError, match="ít nhất hai item"):
        segment_users([[1], [2], [3]], context, n_clusters=2, seed=42)
    with pytest.warns(ConvergenceWarning), pytest.raises(ValueError, match="đủ số phân khúc"):
        segment_users([[1, 1], [1, 1]], context, n_clusters=2, seed=42)
    with pytest.raises(ValueError, match="lịch sử train"):
        segment_users([[]], context, n_clusters=1, seed=42)


def test_group_scores_includes_misses_and_returns_null_for_empty_group():
    scores = {"model": np.array([0.8, 0, 0.3])}
    assert group_scores(np.array([True, True, False]), scores) == {"users": 2, "ndcg@10": {"model": 0.4}}
    assert group_scores(np.zeros(3, dtype=bool), scores) == {"users": 0, "ndcg@10": {"model": None}}


def test_welch_uses_one_observation_from_each_training_run():
    def model(values):
        metrics = ("ndcg@10", "recall@10", "coverage@10", "long_tail_ratio@10")
        return {"runs": {str(i): {"metrics": dict.fromkeys(metrics, v)} for i, v in enumerate(values)}}

    models = {"hybrid": model([0.13, 0.11, 0.16]), "opq": model([0.09, 0.1, 0.11])}
    result = compare_training_seeds(models, "hybrid", "opq")
    assert result["n_model"] == result["n_reference"] == 3
    assert result["metrics"]["ndcg@10"]["mean_difference"] == pytest.approx(1 / 30)
    assert result["metrics"]["ndcg@10"]["p_value"] == pytest.approx(0.135931458, abs=1e-8)


def test_hub_exposure_retains_zero_count_items_and_excludes_self_edges():
    adjacency = np.array([[1, 2, 0], [2, 1, 0], [3, 1, 2], [4, 1, 2]])
    degree = graph_indegree(adjacency, 4)
    result, counts = exposure(degree, {1: [1, 2], 2: [2, 1]})

    np.testing.assert_array_equal(degree, [3, 3, 0, 0])
    np.testing.assert_array_equal(counts, [2, 2, 0, 0])
    assert result["top10_slots"] == 4
    assert result["item_coverage"] == 2
    assert result["two_most_exposed_hubs_slots"] == 4
    assert result["hubs_above_uniform_expected_slots"] == 2
    assert result["spearman"] == pytest.approx(1)


def test_analyze_uses_shared_scorer_and_checks_reference_graph(tmp_path):
    processed, splits = tmp_path / "processed", tmp_path / "splits"
    processed.mkdir()
    splits.mkdir()
    items = [{"item_id": item, "metadata": {"categories": [["Beauty", str(item)]]}} for item in range(1, 13)]
    train = [
        {"user_id": 1, "item_ids": [1, 1, 1]}, {"user_id": 2, "item_ids": [1, 2, 3]},
        {"user_id": 3, "item_ids": [2, 3, 4, 5]},
    ]
    test = [{"user_id": row["user_id"], "target": row["user_id"], "seen_item_ids": list(set(row["item_ids"]))}
            for row in train]
    for name, rows in (("items.jsonl", items), ("train_sequences.jsonl", train), ("test.jsonl", test)):
        write_jsonl(processed / name, rows)
    write_json(splits / "manifest.json", {"artifacts": {
        path.name: {"sha256": sha256_file(path), "size_bytes": path.stat().st_size} for path in processed.iterdir()
    }})
    models = {}
    for name, shift in (("opq", 0), ("other", 1)):
        output = tmp_path / name
        output.mkdir()
        rankings = output / "rankings.jsonl"
        rows = [{"user_id": i, "ranked_items": list(range(i + shift, i + shift + 10))} for i in (1, 2)]
        rows.append({"user_id": 3, "ranked_items": list(range(1, 11))})
        write_jsonl(rankings, rows)
        assert evaluate(["--rankings", str(rankings), "--model-name", name, "--split", "test", "--ks", "5", "10",
                         "--processed-dir", str(processed), "--splits-dir", str(splits),
                         "--output-dir", str(output)]) == 0
        models[name] = {"label": name, "runs": {42: name}}

    adjacency = np.stack((np.arange(1, 13), np.ones(12, dtype=int), 2 * np.ones(12, dtype=int)), axis=1)
    degrees = graph_indegree(adjacency, 12)
    path = tmp_path / "adjacency.npy"
    np.save(path, adjacency[:, ::-1])
    config = {
        "models": models, "segments": {"n_clusters": 2, "seed": 42}, "reference_model": "opq",
        "hub_exposure": {"adjacency": path.name, "reference": reference_graph(degrees), "runs": {"opq": 42}},
    }
    report, actual, counts = analyze(config, processed, splits, artifacts_root=tmp_path)
    np.testing.assert_array_equal(actual, degrees)
    assert counts["opq"].sum() == 30
    assert report["popularity_baseline"]["train_interaction_head_share"] == 0.8
    cold = report["cold_start"]["groups"]
    assert [group["users"] for group in cold] == [3, 0, 0, 0, 0]
    assert cold[-1]["min"] == 21 and cold[-1]["max"] is None
    assert cold[0]["ndcg@10"]["opq"] == pytest.approx(5 / 6)
    assert cold[0]["ndcg@10"]["other"] == pytest.approx(1 / 6)
    assert sum(g["users"] for g in report["segmentation"]["groups"]) == 3
    assert report["paired_t_test"]["comparisons"]["other"]["mean_difference"] == pytest.approx(-2 / 3)
    assert "pair_comparisons" not in report
    assert report["hub_exposure"]["indegree_sum"] == 22
    # OPQ: item đã xem ở top-10 là 1 (user 1), 2–3 (user 2), 2–5 (user 3) -> 7/30 vị trí; còn lại phủ item 1–11.
    opq = report["models"]["opq"]
    assert opq["runs"]["42"]["seen_items_in_top_10"] == {"seen_slot_share@10": pytest.approx(7 / 30),
                                                         "users_with_seen_item_in_top_10": 3}
    assert opq["metrics"]["coverage@10_unseen"]["mean"] == pytest.approx(11 / 12)
    assert cold[0]["ndcg@10_seed_range"] == {}
    # Cặp so sánh thêm: có trong từng nhóm (kèm Holm) và ở toàn tập.
    paired, _, _ = analyze({**config, "group_comparisons": [["other", "opq"]]}, processed, splits,
                           artifacts_root=tmp_path)
    assert paired["cold_start"]["groups"][0]["other_vs_opq"]["mean_difference"] == pytest.approx(-2 / 3)
    assert paired["cold_start"]["groups"][0]["other_vs_opq"]["holm_family_size"] >= 1
    assert paired["pair_comparisons"]["other_vs_opq"]["paired_t_test"]["mean_difference"] == pytest.approx(-2 / 3)
    assert paired["pair_comparisons"]["other_vs_opq"]["seed_welch_t_test"] is None  # mỗi mô hình một lượt
    # Đổi một cạnh làm lệch bậc vào của hub: bị từ chối.
    changed = adjacency.copy()
    changed[2, 1] = 4
    np.save(path, changed)
    with pytest.raises(ValueError, match="top_hubs"):
        analyze(config, processed, splits, artifacts_root=tmp_path)
    # Bỏ một cạnh: tổng bậc vào lệch.
    changed = adjacency.copy()
    changed[2, 1] = 0
    np.save(path, changed)
    with pytest.raises(ValueError, match="indegree_sum"):
        analyze(config, processed, splits, artifacts_root=tmp_path)


def test_reference_graph_ignores_changes_outside_hubs():
    # 30 item; hub là các item có bậc vào cao. Chuyển một cạnh giữa hai item ngoài top-20
    # giữ nguyên tổng và 20 hub, nên vẫn được chấp nhận.
    degree = np.concatenate([np.arange(50, 30, -1), [3, 3, 2, 2, 1, 1, 1, 1, 1, 1]])
    moved = degree.copy()
    moved[20] -= 1
    moved[29] += 1
    assert reference_graph(moved) == reference_graph(degree)
    moved[0] -= 1
    moved[29] += 1
    assert reference_graph(moved)["top_hubs"] != reference_graph(degree)["top_hubs"]


@pytest.mark.parametrize("p_value, text", [
    (0.0644, "0,0644"), (0.0471, "0,0471"), (1.11e-96, "1,11 × 10⁻⁹⁶"), (4.0e-9, "4,00 × 10⁻⁹"),
])
def test_p_value_format_matches_report(p_value, text):
    assert format_p_value(p_value) == text


def test_cold_start_adds_group_above_last_threshold():
    from collections import Counter
    # Item đích có 0, 3, 25 và 40 lượt train: hai user cuối thuộc nhóm trên 20.
    split = {1: {"target": 1}, 2: {"target": 2}, 3: {"target": 3}, 4: {"target": 4}}
    train_counts = Counter({2: 3, 3: 25, 4: 40})
    scores = {"a": np.array([1.0, 0.5, 0.25, 0.75]), "b": np.zeros(4)}
    groups = cold_start_by_model([1, 2, 3, 4], scores, split, train_counts)["groups"]
    assert sum(group["users"] for group in groups) == 4
    last = groups[-1]
    assert (last["min"], last["max"], last["users"]) == (21, None, 2)
    assert last["ndcg@10"] == {"a": pytest.approx(0.5), "b": 0.0}


def test_unseen_exposure_drops_seen_slots_without_refilling():
    split = {1: {"target": 9, "seen_item_ids": [1, 2]}, 2: {"target": 9, "seen_item_ids": [3]}}
    rankings = {1: [1, 2, 3, 4], 2: [3, 5, 6, 7]}
    result = unseen_exposure(rankings, split, head_items={3, 5}, n_items=10, k=4)
    # Chưa xem: user 1 -> 3, 4 (long-tail 1/2); user 2 -> 5, 6, 7 (long-tail 2/3).
    assert result["coverage@10_unseen"] == pytest.approx(5 / 10)
    assert result["long_tail_ratio@10_unseen"] == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert result["seen_slot_share@10"] == pytest.approx(3 / 8)
    assert result["users_with_seen_item_in_top_10"] == 2


def test_group_seed_range_and_paired_comparison():
    mask = np.array([True, True, False])
    runs = [np.array([0.2, 0.4, 1.0]), np.array([0.0, 0.2, 1.0]), np.array([0.4, 0.6, 0.0])]
    assert seed_spread(runs, mask) == pytest.approx([0.1, 0.5])
    assert seed_spread(runs[:1], mask) is None
    left, right = {1: 0.5, 2: 0.3, 3: 0.0}, {1: 0.1, 2: 0.2, 3: 1.0}
    result = compare_in_group(mask, [1, 2, 3], left, right)
    assert result["users"] == 2 and result["mean_difference"] == pytest.approx(0.25)


def test_holm_matches_step_down_and_keeps_input_order():
    # Sắp tăng: 0,01 × 3 = 0,03; 0,02 × 2 = 0,04; 0,04 × 1 = 0,04 (không giảm so với bước trước).
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])


def test_group_comparison_pairs_and_holm_per_pair():
    models = dict.fromkeys(("opq", "hybrid", "pq"))
    config = {"reference_model": "opq", "seed_comparison_model": "hybrid",
              "group_comparisons": [["hybrid", "pq"], ["pq", "opq"]]}
    assert group_comparison_pairs(config, models) == [("hybrid", "opq"), ("hybrid", "pq"), ("pq", "opq")]
    assert group_comparison_pairs({"reference_model": "opq"}, models) == []
    for bad, message in (([["hybrid", "hybrid"]], "khác nhau"), ([["hybrid", "text24"]], "text24"),
                         ([["hybrid", "pq"], ["hybrid", "pq"]], "trùng")):
        with pytest.raises(ValueError, match=message):
            group_comparison_pairs({**config, "group_comparisons": bad}, models)
    groups = [{"hybrid_vs_pq": {"p_value": 0.01}}, {"hybrid_vs_pq": {"p_value": 0.04}},
              {"hybrid_vs_pq": {"p_value": None}}, {"users": 1}]
    add_holm([("hybrid", "pq")], groups)
    assert [g["hybrid_vs_pq"].get("p_value_holm") for g in groups[:3]] == pytest.approx([0.02, 0.04, None])
    assert groups[0]["hybrid_vs_pq"]["holm_family_size"] == 2
    assert "hybrid_vs_pq" not in groups[3]
