import numpy as np
import pytest
from scipy import sparse

from src import arrec_vs_itemknn
from src.arrec_vs_itemknn import (check_against_recbole, itemknn_weights, itemknn_weights_multi, ndcg_by_target_frequency,
                                  paired_summary, select_itemknn, top_overlap, train_user_item)


def dense_reference(matrix, k, shrink):
    x = matrix.toarray().astype(np.float32)
    norms = np.sqrt((x ** 2).sum(axis=0))
    weights = np.zeros((x.shape[1], x.shape[1]), dtype=np.float32)
    for i in range(x.shape[1]):
        sims = (x.T @ x[:, i]) / (norms[i] * norms + shrink + 1e-6)
        sims[i] = 0
        for j in np.argsort(-sims, kind="stable")[:k]:
            weights[j, i] = sims[j]  # cột i giữ các láng giềng của i
    return weights


def test_itemknn_weights_match_dense_cosine_top_k_cell_by_cell():
    rng = np.random.default_rng(0)
    dense = (rng.random((40, 12)) < 0.3).astype(np.float32)
    dense[:, 0] = 0  # cột 0 là padding
    # Trọng số cột khác nhau để độ tương tự không hòa ở ranh giới top-k: nhân thêm cột phụ làm thay đổi chuẩn của từng item.
    for column, extra in enumerate(range(12)):
        dense[: extra + 1, column] = 1 if column else 0
    matrix = sparse.csr_matrix(dense)
    for k, shrink in ((3, 0.5), (50, 0.0)):
        weights = itemknn_weights(matrix, k=k, shrink=shrink, block=5).toarray()
        expected = dense_reference(matrix, k, shrink)
        assert np.allclose(weights, expected, atol=1e-6)
        assert (np.diag(weights) == 0).all() and (weights != 0).sum(axis=0).max() <= k
        assert (weights[0] == 0).all() and (weights[:, 0] == 0).all()
    # Hướng ma trận: W[j, i] != 0 chỉ khi j nằm trong top-k láng giềng của i (cột i), không phải ngược lại.
    narrow = itemknn_weights(matrix, k=1, shrink=0.0).toarray()
    assert (narrow != 0).sum(axis=0).max() <= 1 and (narrow != 0).sum(axis=1).max() > 1


def test_multi_config_weights_equal_single_config_weights():
    rng = np.random.default_rng(1)
    matrix = sparse.csr_matrix((rng.random((30, 10)) < 0.4).astype(np.float32))
    configs = [(2, 0.0), (5, 10.0)]
    many = itemknn_weights_multi(matrix, configs, block=3)
    for config in configs:
        assert np.allclose(many[config].toarray(), itemknn_weights(matrix, *config).toarray())


def test_select_itemknn_prefers_higher_ndcg_then_smaller_k_then_smaller_shrink():
    sweep = {(100, 0.0): {"ndcg@10": 0.03}, (50, 10.0): {"ndcg@10": 0.04}, (200, 10.0): {"ndcg@10": 0.04}, (50, 50.0): {"ndcg@10": 0.04}}
    assert select_itemknn(sweep) == (50, 10.0)


def test_train_user_item_is_binary_with_padding_column(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text('{"user_id": 1, "item_ids": [1, 2, 2]}\n{"user_id": 2, "item_ids": [3]}\n', encoding="utf-8")
    matrix = train_user_item(path, 3)
    assert matrix.shape == (3, 4)
    assert matrix.toarray().tolist() == [[0, 0, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]]
    path.write_text('{"user_id": 1, "item_ids": [9]}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        train_user_item(path, 3)


def test_paired_summary_counts_and_handles_constant_difference():
    s = paired_summary([0.5, 0.2, 0.0, 0.4], [0.1, 0.2, 0.3, 0.1])
    assert (s["wins"], s["ties"], s["losses"]) == (2, 1, 1)
    assert s["mean_diff"] == pytest.approx(0.1)
    same = paired_summary([0.1, 0.2], [0.1, 0.2])
    assert same["p_value"] == 1.0 and same["t"] is None
    with pytest.raises(ValueError):
        paired_summary([1.0], [0.0])


def test_top_overlap_and_recbole_check():
    assert top_overlap({1: [1, 2, 3], 2: [4, 5, 6]}, {1: [3, 2, 9], 2: [7, 8, 9]}, 3) == pytest.approx((2 / 3 + 0) / 2)
    ref = {"recall@5": 0.1, "recall@10": 0.2, "ndcg@5": 0.05, "ndcg@10": 0.07}
    assert check_against_recbole(dict(ref), ref, "validation")["max_abs_error"] == 0
    with pytest.raises(ValueError):
        check_against_recbole({**ref, "ndcg@10": 0.08}, ref, "validation")


def test_ndcg_by_target_frequency_includes_group_above_20():
    groups = ndcg_by_target_frequency({"m": [0.1, 0.3, 0.5, 0.7]}, [0, 5, 20, 21])
    assert [(g["min"], g["max"], g["users"]) for g in groups] == [(0, 5, 2), (6, 10, 0), (11, 15, 0), (16, 20, 1), (21, None, 1)]
    assert groups[0]["ndcg@10"]["m"] == pytest.approx(0.2) and groups[1]["ndcg@10"]["m"] is None
    assert groups[4]["ndcg@10"]["m"] == pytest.approx(0.7)


def test_main_creates_missing_directories_for_both_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(arrec_vs_itemknn, "run", lambda *args: {})
    monkeypatch.setattr(arrec_vs_itemknn, "format_markdown", lambda payload: "ok")
    output, markdown = tmp_path / "a" / "r.json", tmp_path / "b" / "r.md"
    assert arrec_vs_itemknn.main(["--output", str(output), "--markdown", str(markdown)]) == 0
    assert output.exists() and markdown.read_text(encoding="utf-8") == "ok"
