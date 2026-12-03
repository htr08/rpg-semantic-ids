import numpy as np
import pytest
from scipy import sparse

from src.cooc_neighbors import (evaluate_pairs, format_markdown, hit_rates, neighbor_cooccurrence, null_partners, pair_ranks,
                                rule_pair_sets, symmetric_ranks, unit_rows)


def line_embeddings():
    """Năm item trên nửa đường tròn (0°, 10°, 20°, 90°); hàng thứ năm là vector 0."""
    angles = np.deg2rad([0, 10, 20, 90, 0])
    matrix = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    matrix[4] = 0
    return unit_rows(matrix)


def test_unit_rows_normalizes_and_flags_zero_rows():
    out, valid = unit_rows(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(out[0], [0.6, 0.8]) and (out[1] == 0).all()
    assert valid.tolist() == [True, False]
    assert out.dtype == np.float32


def test_pair_ranks_counts_closer_items_among_valid_candidates():
    emb, valid = line_embeddings()
    # Láng giềng của item 0: item 1 (10°), item 2 (20°), item 3 (90°); hàng 4 không có vector nên không phải ứng viên.
    assert pair_ranks(emb, valid, [0, 0, 0], [1, 2, 3]).tolist() == [1, 2, 3]
    # Láng giềng của item 3: item 2 (70°), item 1 (80°), item 0 (90°).
    assert pair_ranks(emb, valid, [3, 3, 3], [2, 1, 0]).tolist() == [1, 2, 3]
    assert symmetric_ranks(emb, valid, [0], [3]).tolist() == [3]


def test_pair_ranks_splits_ties_and_rejects_items_without_vector():
    emb, valid = unit_rows(np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    assert pair_ranks(emb, valid, [0], [1]).tolist() == [1.5]  # item 2 hòa với item 1: 1 + 0 + 1/2
    emb, valid = line_embeddings()
    with pytest.raises(ValueError):
        pair_ranks(emb, valid, [0], [4])


def test_hit_rates_and_null_partners_never_pick_the_query_item():
    assert hit_rates(np.array([1.0, 5.0, 60.0]), ks=(1, 10)) == {"1": 1 / 3, "10": 2 / 3}
    rng = np.random.default_rng(0)
    first = np.array([0, 1, 2, 3] * 50)
    partners = null_partners(first, first, [0, 1, 2, 3], rng)
    assert (partners != first).all() and set(partners) <= {0, 1, 2, 3}


def test_neighbor_cooccurrence_reports_share_and_null():
    emb, valid = unit_rows(np.array([[1, 0.1], [1, 0.0], [0, 1], [0.1, 1]], dtype=np.float32))
    cooc = sparse.csr_matrix(np.array([[0, 5, 0, 0], [5, 0, 0, 0], [0, 0, 0, 5], [0, 0, 5, 0]]))
    result = neighbor_cooccurrence(emb, valid, cooc, [0, 1, 2, 3], k=1, thresholds=(1, 6), seed=0, repeats=5)
    assert result["share"] == {"1": 1.0, "6": 0.0}
    assert 0 <= result["null_share"]["1"] < 1
    assert result["null_share_popularity"] is None
    popular = neighbor_cooccurrence(emb, valid, cooc, [0, 1, 2, 3], k=1, thresholds=(1,), seed=0, train_counts=[10, 10, 1, 1], repeats=5)
    assert popular["null_share_popularity"]["1"] is not None


def test_evaluate_pairs_computes_null_separately_for_each_embedding():
    # Embedding tốt: hai cặp (0,1) và (2,3) là láng giềng gần nhất của nhau. Embedding xấu: các vector gần như song song nên hạng gần ngẫu nhiên.
    good, valid = unit_rows(np.array([[1, 0], [1, 0.05], [0, 1], [0.05, 1], [-1, 0], [0, -1]], dtype=np.float32))
    bad, _ = unit_rows(np.array([[1, 0.40], [1, 0.1], [1, 0.30], [1, 0.2], [1, 0.0], [1, 0.5]], dtype=np.float32))
    pairs = np.array([[1, 2], [3, 4]])
    result_good = evaluate_pairs(good, valid, pairs, rng_seed=0, repeats=10)
    result_bad = evaluate_pairs(bad, valid, pairs, rng_seed=0, repeats=10)
    assert result_good["hit"]["1"] == 1.0 and result_bad["hit"]["1"] < 1.0
    assert result_good["null"]["1"]["mean"] != result_bad["null"]["1"]["mean"] or result_good["null"] != result_bad["null"]


def test_format_markdown_prints_the_null_of_each_embedding():
    def block(hit, null):
        return {"median_rank": 3.0, "hit": {str(k): hit for k in (1, 10, 50, 100)},
                "null": {str(k): {"mean": null, "min": null, "max": null} for k in (1, 10, 50, 100)}}

    payload = {
        "n_transactions": 10, "n_items": 5, "n_common_items": 5, "rule_support": 0.1, "rule_confidence": 0.1, "null_repeats": 3,
        "pairs": {"set": {"n_pairs": 2, "n_distinct_items": 4, "embeddings": {"item2vec": block(0.9, 0.111), "text": block(0.5, 0.222)}}},
        "neighbors": {"n_query_items": 3, "embeddings": {"item2vec": {"share": {"1": 0.9, "3": 0.5, "12": 0.1},
                                                                        "null_share": {"1": 0.01, "3": 0.01, "12": 0.01},
                                                                        "null_share_popularity": {"1": 0.05, "3": 0.05, "12": 0.05}}}},
    }
    text = format_markdown(payload)
    assert "0.900 (0.111)" in text and "0.500 (0.222)" in text and "ngẫu nhiên theo độ phổ biến" in text


def test_rule_pair_sets_returns_unordered_unique_pairs():
    pytest.importorskip("mlxtend")
    # 40 giao dịch: item 1 và 2 luôn đi cùng nhau; item 3 xuất hiện riêng.
    rows = [[0, 1]] * 30 + [[2]] * 10
    indptr = np.cumsum([0] + [len(r) for r in rows])
    matrix = sparse.csr_matrix((np.ones(indptr[-1], dtype=bool), np.concatenate(rows), indptr), shape=(40, 3))
    sets, total = rule_pair_sets(matrix, support=0.1, confidence=0.1, top=5)
    assert total == 1
    assert sets["top200_lift"].tolist() == [[1, 2]] and sets["count_ge_23"].tolist() == [[1, 2]]
    assert sets["top200_count"].tolist() == [[1, 2]]
