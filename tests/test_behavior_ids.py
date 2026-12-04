"""Unit test cho src/behavior_ids.py. Test cần faiss thật tự bỏ qua khi không có faiss; CI cài faiss theo
requirements-ci.txt nên chạy đủ. Các test khác dùng quantizer giả."""
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from adapters import load_ids as A
from src import behavior_ids as B
from src import tokenizer as T


def make_cache(tmp_path, seqs, n_items):
    proc = A.processed_dir(tmp_path / "cache")
    proc.mkdir(parents=True)
    asins = [f"A{i}" for i in range(1, n_items + 1)]
    (proc / "id_mapping.json").write_text(json.dumps(
        {"id2item": ["[PAD]"] + asins, "item2id": {a: i + 1 for i, a in enumerate(asins)}}))
    (proc / "all_item_seqs.json").write_text(json.dumps({u: [f"A{i}" for i in s] for u, s in seqs.items()}))
    return proc


# --- ghép ---

def test_combine_inner_product_is_weighted_cosine():
    rng = np.random.default_rng(0)
    text, cooc = rng.normal(size=(5, 6)), rng.normal(size=(5, 3))
    z = B.combine(text, cooc, 0.25)
    assert z.shape == (5, 9) and z.dtype == np.float32
    cos = lambda m: (m / np.linalg.norm(m, axis=1, keepdims=True)) @ (m / np.linalg.norm(m, axis=1, keepdims=True)).T
    np.testing.assert_allclose(z @ z.T, 0.75 * cos(text) + 0.25 * cos(cooc), atol=1e-5)


def test_combine_alpha_zero_and_zero_rows():
    text = np.array([[3.0, 4.0], [1.0, 0.0]])
    np.testing.assert_allclose(B.combine(text, np.ones((2, 2)), 0.0), [[0.6, 0.8], [1.0, 0.0]], atol=1e-6)
    z = B.combine(text, np.array([[0.0, 0.0], [2.0, 0.0]]), 0.5)
    np.testing.assert_allclose(z[0], [0.6 * math.sqrt(0.5), 0.8 * math.sqrt(0.5), 0, 0], atol=1e-6)  # item ngoài train
    with pytest.raises(ValueError):
        B.combine(text, np.ones((2, 2)), 1.5)
    with pytest.raises(ValueError):
        B.combine(text, np.ones((3, 2)), 0.5)


def test_load_cooc_checks_shape_and_finite(tmp_path):
    np.save(tmp_path / "ok.npy", np.ones((4, 3), dtype=np.float32))
    assert B.load_cooc(tmp_path / "ok.npy", 4).shape == (4, 3)
    with pytest.raises(ValueError):
        B.load_cooc(tmp_path / "ok.npy", 5)
    np.save(tmp_path / "bad.npy", np.array([[np.nan, 1.0]]))
    with pytest.raises(ValueError):
        B.load_cooc(tmp_path / "bad.npy", 1)


# --- chuỗi, cặp, độ phổ biến ---

def test_train_pairs_and_popularity_use_only_train_part(tmp_path):
    proc = make_cache(tmp_path, {"u1": [1, 2, 3, 4, 5], "u2": [2, 2, 6, 1], "u3": [3, 4]}, n_items=6)
    seqs, n = B.train_sequences(proc)
    assert n == 6 and seqs[0] == [0, 1, 2, 3, 4]
    pairs = B.consecutive_train_pairs(seqs)
    # u1 train = [1,2,3] -> (1,2),(2,3); u2 train = [2,2] -> cặp trùng item bị bỏ; u3 không đủ dài
    np.testing.assert_array_equal(pairs, [[0, 1], [1, 2]])
    np.testing.assert_array_equal(B.train_popularity(seqs, n), [1, 3, 1, 0, 0, 0])


# --- kiểm tra thứ tự ---

def test_order_check_passes_aligned_and_fails_shuffled():
    rng = np.random.default_rng(0)
    n = 200
    groups = np.arange(n) % 10
    cooc = rng.normal(size=(10, 8))[groups] + 0.1 * rng.normal(size=(n, 8))
    mask = np.ones(n, bool)
    mask[[5, 50]] = False
    cooc[~mask] = 0
    pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n) if groups[i] == groups[j]][:300])
    ok = B.order_check(cooc, mask, pairs)
    assert ok["passed"] and ok["zero_rows_match_outside_train"] and ok["cos_consecutive_pairs"] > 0.9
    shuffled = cooc[rng.permutation(n)]
    assert not B.order_check(shuffled, mask, pairs)["passed"]


def test_order_check_ignores_zero_rows_in_random_pairs():
    # 30% hàng 0 (ngoài train), vector dương nên cặp ngẫu nhiên giữa hàng khác 0 có cosine cao; cặp "mua liền nhau"
    # lấy ngẫu nhiên nên không có tín hiệu: phải KHÔNG đạt (trước đây hàng 0 kéo thấp mức ngẫu nhiên nên vẫn đạt)
    rng = np.random.default_rng(0)
    n = 1000
    cooc = np.abs(rng.normal(size=(n, 8))) + 1.0
    mask = rng.random(n) > 0.3
    cooc[~mask] = 0
    live = np.flatnonzero(mask)
    pairs = live[rng.integers(0, len(live), size=(2000, 2))]
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    out = B.order_check(cooc, mask, pairs, n_random=20000)
    assert out["zero_rows_match_outside_train"] and not out["passed"]
    assert abs(out["cos_consecutive_pairs"] - out["cos_random_pairs"]) < 0.01


# --- độ đo hành vi ---

def test_pair_shared_codes_against_random():
    ids = np.zeros((100, 4), dtype=int)
    ids[:, 1:] = np.arange(100)[:, None] * np.array([1, 7, 13])         # 3 vị trí riêng cho từng item
    ids[:, 0] = np.arange(100) // 2                                     # cặp (2k, 2k+1) chung vị trí 0
    pairs = np.array([[2 * k, 2 * k + 1] for k in range(50)])
    out = B.pair_shared_codes(ids, pairs, n_random=5000)
    assert out["pair_shared_mean"] == 1.0 and out["pair_any_shared"] == 1.0
    assert out["random_shared_mean"] < 0.05 and out["pair_lift"] > 20


def test_proxy_finds_target_sharing_codes_with_last_item():
    # 200 item; item 2k và 2k+1 có ID giống hệt nhau trừ vị trí cuối; user mua 2k rồi 2k+1 (đích validation)
    n = 200
    ids = np.stack([np.arange(n) // 2, np.arange(n) // 2, np.arange(n)], axis=1)
    seqs = [[(2 * k + 10) % n, 2 * k, 2 * k + 1, (2 * k + 20) % n] for k in range(n // 2)]
    pop = np.ones(n)
    perfect = B.last_item_overlap_proxy(ids, seqs, pop, n_users=100, k=10)
    assert perfect["proxy_ndcg@10"] == pytest.approx(1.0) and perfect["proxy_users"] == 100
    shuffled = B.last_item_overlap_proxy(ids[np.random.default_rng(0).permutation(n)], seqs, pop, n_users=100)
    assert shuffled["proxy_ndcg@10"] < 0.2


def test_proxy_breaks_ties_by_popularity():
    ids = np.zeros((5, 2), dtype=int)                                   # mọi item cùng ID: chỉ còn độ phổ biến
    seqs = [[0, 0, 3, 4]]
    assert B.last_item_overlap_proxy(ids, seqs, np.array([0, 0, 0, 9, 0]), k=1)["proxy_recall@1"] == 1.0
    assert B.last_item_overlap_proxy(ids, seqs, np.array([0, 9, 0, 1, 0]), k=1)["proxy_recall@1"] == 0.0


# --- thử nhanh đầu cuối với quantizer giả ---

def fake_quantize(z, mask):
    return T.rq_ids(z, n_codebook=4, codebook_size=4, train_mask=mask, backend="sklearn")


def items_jsonl(tmp_path, n):
    path = tmp_path / "items.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            meta = {"categories": [["Beauty", "X", f"L{i % 4}"]], "brand": f"B{i % 3}"}
            f.write(json.dumps({"item_id": i + 1, "asin": f"A{i + 1}", "metadata_missing": False, "metadata": meta}) + "\n")
    return path


def trial_setup(tmp_path, n=80):
    rng = np.random.default_rng(0)
    seqs = {f"u{u}": [int(x) for x in rng.choice(np.arange(1, n + 1), size=6, replace=False)] for u in range(60)}
    proc = make_cache(tmp_path, seqs, n)
    text = (rng.normal(size=(4, 32))[np.arange(n) % 4] + rng.normal(size=(n, 32))).astype(np.float32)
    cooc = rng.normal(size=(n, 8)).astype(np.float32)
    cooc[~T.train_item_mask(proc)] = 0
    from src import cluster_metrics as M
    labels, _ = M.load_item_labels(items_jsonl(tmp_path, n))
    return proc, text, cooc, labels


def test_run_trial_rows_files_and_recommendation(tmp_path):
    proc, text, cooc, labels = trial_setup(tmp_path)
    out = tmp_path / "out"
    rows = B.run_trial(text, {"svd": cooc}, [0, 0.5], proc, labels, out, quantize=fake_quantize,
                       extra_ids={"ref": np.zeros((80, 4), dtype=int)}, n_proxy_users=50, pca_dim=8)
    assert [r["config"] for r in rows] == ["ref", "text", "svd_a50"]
    assert (out / "trial_ids" / "text.npy").exists() and (out / "trial_ids" / "svd_a50.npy").exists()
    assert not (out / "trial_ids" / "ref.npy").exists()
    assert rows[0]["collision_rate"] == 1.0 and rows[0]["cooc"] == "có sẵn"
    for key in ("proxy_ndcg@10", "pair_shared_mean", "leaf_neighbor_purity@10", "entropy_min"):
        assert key in rows[1]


# --- dữ liệu có tín hiệu hành vi xác định: item 2k và 2k+1 luôn mua liền nhau, văn bản không chứa thông tin cặp ---

def fake_pq(z, mask, *args, n_codebook=4, codebook_size=16, train_mask=None, threads=None, **kw):
    """PQ giả cho CI (không có faiss): k-means riêng trên từng khối chiều liền nhau."""
    from sklearn.cluster import KMeans
    z = np.asarray(z)
    mask = np.ones(len(z), bool) if mask is None else np.asarray(mask, bool)
    width = z.shape[1] // n_codebook
    return np.stack([KMeans(codebook_size, n_init=4, random_state=0).fit(z[mask, j * width:(j + 1) * width])
                     .predict(z[:, j * width:(j + 1) * width]) for j in range(n_codebook)], axis=1)


def pair_setup(tmp_path, n=80):
    rng = np.random.default_rng(1)
    # lịch sử train [x, 2k+1, 2k]; truy vấn validation 2k, đích 2k+1
    seqs = {f"u{k}": [int(rng.integers(1, n + 1)), 2 * k + 2, 2 * k + 1, 2 * k + 2, int(rng.integers(1, n + 1))]
            for k in range(n // 2)}
    proc = make_cache(tmp_path, seqs, n)
    text = rng.normal(size=(n, 32)).astype(np.float32)
    cooc = (rng.normal(size=(n // 2, 8))[np.arange(n) // 2] + 0.05 * rng.normal(size=(n, 8))).astype(np.float32)
    cooc[~T.train_item_mask(proc)] = 0
    from src import cluster_metrics as M
    labels, _ = M.load_item_labels(items_jsonl(tmp_path, n))
    ref = rng.integers(0, 16, size=(n, 4))
    return proc, text, cooc, labels, ref


def test_run_trial_recommends_behaviour_config_on_paired_data(tmp_path):
    proc, text, cooc, labels, ref = pair_setup(tmp_path)
    rows = B.run_trial(text, {"svd": cooc}, [], proc, labels, tmp_path / "o", mode="split", behavior_codes=[2],
                       baseline="ref", quantize=lambda z, m: fake_pq(z, m), extra_ids={"ref": ref},
                       n_proxy_users=40, pca_dim=8, n_codebook=4)
    by = {r["config"]: r for r in rows}
    assert by["svd_b2"]["proxy_ndcg@10"] > 0.5 > by["ref"]["proxy_ndcg@10"]
    assert by["svd_b2"]["proxy_diff_z"] > 2
    loose = dict(max_collision=1.0, min_entropy=0.0, min_purity_ratio=0.0)
    rec = B.recommend(rows, baseline="ref", min_z=2.0, **loose)
    assert rec["config"] == "svd_b2" and rec["thresholds"]["min_z"] == 2.0
    assert B.recommend(rows, baseline="ref", min_z=1e6, **loose)["config"] is None


def test_run_trial_rejects_missing_baseline_before_building_ids(tmp_path):
    proc, text, cooc, labels, ref = pair_setup(tmp_path)
    with pytest.raises(ValueError, match="mốc"):
        B.run_trial(text, {"svd": cooc}, [0.5], proc, labels, tmp_path / "o", quantize=fake_quantize, pca_dim=8)
    assert not (tmp_path / "o").exists()                                     # chưa tạo gì
    assert B.trial_config_names("blend", ["svd"], [0.5]) == ["svd_a50"]
    assert B.trial_config_names("split", ["svd"], behavior_codes=[8], extra_names=["pq"]) == ["pq", "svd_b8"]


def test_run_trial_prints_on_non_utf8_console(tmp_path, monkeypatch):
    proc, text, cooc, labels, ref = pair_setup(tmp_path)
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    rows = B.run_trial(text, {"svd": cooc}, [], proc, labels, tmp_path / "o", mode="split", behavior_codes=[2],
                       baseline="ref", quantize=lambda z, m: fake_pq(z, m), extra_ids={"ref": ref},
                       n_proxy_users=40, pca_dim=8, n_codebook=4)
    assert len(rows) == 2


def test_recommend_rules():
    base = {"config": "text", "cooc": "", "alpha": 0.0, "collision_rate": 0.0, "entropy_min": 0.98,
            "leaf_neighbor_purity@10": 0.20, "proxy_ndcg@10": 0.010}
    rows = [base,
            dict(base, config="svd_a25", cooc="svd", alpha=0.25, **{"proxy_ndcg@10": 0.013}),
            dict(base, config="svd_a50", cooc="svd", alpha=0.5, **{"proxy_ndcg@10": 0.020, "leaf_neighbor_purity@10": 0.10}),
            dict(base, config="opq_goc", cooc="có sẵn", alpha="", **{"proxy_ndcg@10": 0.05})]
    rec = B.recommend(rows)
    assert rec["config"] == "svd_a25" and rec["proxy_gain"] == pytest.approx(0.3)   # svd_a50 mất ngữ nghĩa, bị loại
    worse = [base, dict(base, config="svd_a25", cooc="svd", alpha=0.25, **{"proxy_ndcg@10": 0.009})]
    assert B.recommend(worse)["config"] is None
    with pytest.raises(ValueError):
        B.recommend(rows[1:])


def test_behavior_ids_with_real_opq():
    pytest.importorskip("faiss")
    rng = np.random.default_rng(0)
    text = rng.normal(size=(600, 48)).astype(np.float32)
    cooc = rng.normal(size=(600, 8)).astype(np.float32)
    ids = B.behavior_ids(text, cooc, 0.25, np.ones(600, bool), pca_dim=16,
                         quantize=lambda z, m: T.opq_ids(z, n_codebook=4, codebook_size=16, train_mask=m, threads=1))
    assert ids.shape == (600, 4) and ids.max() < 16


def test_cli_stops_when_order_check_fails(tmp_path, capsys):
    proc, text, cooc, _ = trial_setup(tmp_path)
    text.tofile(proc / "sentence-t5-base.sent_emb")
    np.save(tmp_path / "bad.npy", np.roll(cooc, 7, axis=0))                         # lệch thứ tự hàng
    code = B.main(["trial", "--processed-dir", str(proc), "--items", str(tmp_path / "items.jsonl"),
                   "--cooc", f"svd={tmp_path / 'bad.npy'}", "--out-dir", str(tmp_path / "out"), "--emb-dim", "32", "--pca-dim", "8"])
    assert code == 2 and "DỪNG" in capsys.readouterr().out
    assert json.loads((tmp_path / "out" / "order_check.json").read_text(encoding="utf-8"))["svd"]["passed"] is False


# --- chia codebook (mode split) ---

def test_split_features_puts_behaviour_in_last_dims():
    rng = np.random.default_rng(0)
    text = rng.normal(size=(300, 40))
    cooc = rng.normal(size=(300, 12))
    z = B.split_features(text, cooc, 2, n_codebook=8, pca_dim=16)          # 16/8 = 2 chiều mỗi mã; 2 mã -> 4 chiều
    assert z.shape == (300, 16)
    np.testing.assert_allclose(z[:, :12], T.pca_whiten(text, 12), atol=1e-4)
    cooc_l2 = cooc / np.linalg.norm(cooc, axis=1, keepdims=True)
    np.testing.assert_allclose(z[:, 12:], T.pca_whiten(cooc_l2, 4), atol=1e-4)
    with pytest.raises(ValueError):
        B.split_features(text, cooc, 0, n_codebook=8, pca_dim=16)
    with pytest.raises(ValueError):
        B.split_features(text, cooc, 2, n_codebook=6, pca_dim=16)


def test_split_ids_with_real_pq_keeps_text_codes_independent_of_behaviour():
    pytest.importorskip("faiss")
    rng = np.random.default_rng(0)
    text = rng.normal(size=(600, 48)).astype(np.float32)
    c1, c2 = rng.normal(size=(600, 12)), rng.normal(size=(600, 12))
    kw = dict(n_codebook=8, codebook_size=16, pca_dim=16, threads=1)
    a = B.split_ids(text, c1, 2, np.ones(600, bool), **kw)
    b = B.split_ids(text, c2, 2, np.ones(600, bool), **kw)
    np.testing.assert_array_equal(a[:, :6], b[:, :6])                       # 6 mã văn bản không đổi theo hành vi
    assert not np.array_equal(a[:, 6:], b[:, 6:])


def test_paired_difference():
    d = B.paired_difference([1.0, 2.0, 3.0, 4.0], [0.0, 2.0, 2.0, 4.0])
    assert d["diff"] == pytest.approx(0.5) and d["se"] == pytest.approx(np.std([1, 0, 1, 0], ddof=1) / 2)


def test_proxy_per_user_matches_mean():
    ids = np.stack([np.arange(40) // 2, np.arange(40)], axis=1)
    seqs = [[(2 * k + 10) % 40, 2 * k, 2 * k + 1, 0] for k in range(20)]
    out = B.last_item_overlap_proxy(ids, seqs, np.ones(40), n_users=20, per_user=True)
    assert out["per_user_ndcg"].shape == (20,) and out["proxy_ndcg@10"] == pytest.approx(out["per_user_ndcg"].mean())


def test_run_trial_split_mode_with_baseline(tmp_path):
    proc, text, cooc, labels = trial_setup(tmp_path)
    fake = lambda z, m: T.rq_ids(z, n_codebook=4, codebook_size=4, train_mask=m, backend="sklearn")
    rows = B.run_trial(text, {"svd": cooc}, [], proc, labels, tmp_path / "o", mode="split", behavior_codes=[1, 2],
                       baseline="pq_ref", quantize=fake, extra_ids={"pq_ref": np.zeros((80, 4), dtype=int)},
                       n_proxy_users=50, pca_dim=8, n_codebook=4)
    assert [r["config"] for r in rows] == ["pq_ref", "svd_b1", "svd_b2"]
    assert rows[1]["behavior_codes"] == 1 and rows[1]["alpha"] == ""
    assert rows[0]["proxy_diff_vs_baseline"] == 0.0 and rows[0]["baseline"] == "pq_ref"
    assert {"proxy_diff_se", "proxy_diff_z"} <= set(rows[2])
    assert (tmp_path / "o" / "trial_ids" / "svd_b2.npy").exists()
    with pytest.raises(ValueError):
        B.run_trial(text, {"svd": cooc}, [], proc, labels, tmp_path / "o", mode="mix")


def test_recommend_custom_baseline_and_min_z():
    base = {"config": "pq_rq1", "cooc": "có sẵn", "collision_rate": 0.0, "entropy_min": 0.98,
            "leaf_neighbor_purity@10": 0.20, "proxy_ndcg@10": 0.010}
    cand = dict(base, config="svd_b8", cooc="svd", behavior_codes=8, **{"proxy_ndcg@10": 0.012, "proxy_diff_z": 1.5})
    assert B.recommend([base, cand], baseline="pq_rq1")["config"] == "svd_b8"
    assert B.recommend([base, cand], baseline="pq_rq1", min_z=2.0)["config"] is None


def test_cli_split_requires_reference(tmp_path):
    proc, text, cooc, _ = trial_setup(tmp_path)
    text.tofile(proc / "sentence-t5-base.sent_emb")
    np.save(tmp_path / "svd.npy", cooc)
    with pytest.raises(SystemExit):
        B.main(["trial", "--mode", "split", "--processed-dir", str(proc), "--items", str(tmp_path / "items.jsonl"),
                "--cooc", f"svd={tmp_path / 'svd.npy'}", "--out-dir", str(tmp_path / "o"), "--emb-dim", "32",
                "--pca-dim", "8"])


# --- thí nghiệm kiểm soát: xáo khối hành vi ---

def test_shuffle_block_moves_only_behaviour_block():
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 256, size=(500, 32))
    out = B.shuffle_block(ids, 8, seed=42)
    np.testing.assert_array_equal(out[:, :24], ids[:, :24])                    # 24 mã văn bản giữ nguyên
    assert not np.array_equal(out[:, 24:], ids[:, 24:])
    # cả khối 8 mã đi cùng nhau: tập các hàng của khối không đổi
    assert sorted(map(tuple, out[:, 24:])) == sorted(map(tuple, ids[:, 24:]))
    assert B._collisions(out) <= B._collisions(ids)
    np.testing.assert_array_equal(B.shuffle_block(ids, 8, seed=42), out)       # tái lập theo seed
    with pytest.raises(ValueError):
        B.shuffle_block(ids, 32)


def test_cli_control_writes_ids_and_proxy_report(tmp_path):
    proc, text, cooc, labels, ref = pair_setup(tmp_path)
    hyb = np.hstack([ref[:, :2], fake_pq(B.split_features(text, cooc, 2, n_codebook=4, pca_dim=8), None)[:, 2:]])
    np.save(tmp_path / "hyb.npy", hyb)
    np.save(tmp_path / "ref.npy", ref)
    assert B.main(["control", "--ids", str(tmp_path / "hyb.npy"), "--behavior-codes", "2", "--seed", "42",
                   "--out", str(tmp_path / "shuf.npy"), "--processed-dir", str(proc),
                   "--reference", f"ref={tmp_path / 'ref.npy'}", "--proxy-users", "40",
                   "--report", str(tmp_path / "control.json")]) == 0
    rep = json.loads((tmp_path / "control.json").read_text(encoding="utf-8"))
    assert rep["text_codes_unchanged"] and rep["collisions_control"] <= rep["collisions_source"]
    assert np.load(tmp_path / "shuf.npy").shape == (80, 4)
    # khối hành vi mang tín hiệu cặp: xáo đi thì proxy giảm rõ
    assert rep["proxy_ndcg@10_source"] > rep["proxy_ndcg@10_control"] and rep["proxy_diff_control_vs_source"]["z"] < -2


def test_cli_trial_split_success_path_writes_outputs(tmp_path, monkeypatch):
    proc, text, cooc, labels, ref = pair_setup(tmp_path)
    text.tofile(proc / "sentence-t5-base.sent_emb")
    np.save(tmp_path / "svd.npy", cooc)
    np.save(tmp_path / "ref.npy", ref)
    monkeypatch.setattr(T, "pq_ids", lambda z, n_codebook, codebook_size, train_mask, threads=None: fake_pq(z, train_mask))
    out = tmp_path / "o"
    assert B.main(["trial", "--mode", "split", "--processed-dir", str(proc), "--items", str(tmp_path / "items.jsonl"),
                   "--cooc", f"svd={tmp_path / 'svd.npy'}", "--behavior-codes", "2", "--reference",
                   f"ref={tmp_path / 'ref.npy'}", "--out-dir", str(out), "--emb-dim", "32", "--pca-dim", "8",
                   "--n-codebook", "4", "--proxy-users", "40"]) == 0
    assert json.loads((out / "order_check.json").read_text(encoding="utf-8"))["svd"]["passed"] is True
    rows = list(__import__("csv").DictReader(open(out / "behavior_trial_split.csv", encoding="utf-8")))
    assert [r["config"] for r in rows] == ["ref", "svd_b2"] and (out / "trial_ids" / "svd_b2.npy").exists()
    rec = json.loads((out / "behavior_recommendation_split.json").read_text(encoding="utf-8"))
    assert rec["baseline"] == "ref" and "versions" in rec
    assert rec["thresholds"]["min_z"] == 2.0


def test_cli_trial_missing_baseline_stops_before_any_output(tmp_path):
    proc, text, cooc, labels, ref = pair_setup(tmp_path)
    np.save(tmp_path / "svd.npy", cooc)
    with pytest.raises(SystemExit, match="mốc"):
        B.main(["trial", "--processed-dir", str(proc), "--items", str(tmp_path / "items.jsonl"),
                "--cooc", f"svd={tmp_path / 'svd.npy'}", "--alphas", "0.5", "--out-dir", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()


def test_compare_runs_mean_welch_and_per_seed():
    runs = [{"variant": "hyb", "seed": s, "test_ndcg10": x, "test_recall10": 2 * x, "test_ndcg5": x, "test_recall5": x}
            for s, x in [(42, 0.046), (43, 0.044), (44, 0.046)]]
    runs += [{"variant": "pq", "seed": s, "test_ndcg10": x, "test_recall10": 2 * x, "test_ndcg5": x, "test_recall5": x}
             for s, x in [(42, 0.0440), (43, 0.0436), (44, 0.0444)]]
    rows = B.compare_runs([{k: str(v) for k, v in r.items()} for r in runs], "hyb", "pq")
    nd = rows[0]
    assert nd["metric"] == "test_ndcg10" and nd["variant_mean"] == pytest.approx(0.136 / 3)
    assert nd["rel_diff"] == pytest.approx(0.136 / 3 / 0.044 - 1) and nd["rel_diff_s43"] == pytest.approx(0.044 / 0.0436 - 1)
    assert 0 < nd["welch_p"] < 1
    with pytest.raises(ValueError):
        B.compare_runs(runs[:1] + runs[3:], "hyb", "pq")


def test_cli_compare_on_repo_runs_table(tmp_path, capsys):
    out = tmp_path / "cmp.csv"
    runs_csv = Path(__file__).resolve().parents[1] / "reports" / "rq1" / "rq1_runs.csv"
    assert B.main(["compare", "--runs-csv", str(runs_csv), "--variant", "hyb", "--baseline", "pq", "opq",
                   "--out", str(out)]) == 0
    rows = list(__import__("csv").DictReader(open(out, encoding="utf-8")))
    assert [(r["baseline"], r["metric"]) for r in rows][:2] == [("pq", "test_ndcg10"), ("pq", "test_recall10")]
    assert "tham khảo" in capsys.readouterr().out


def test_cli_control_drop_keeps_only_text_codes(tmp_path):
    proc, text, cooc, labels, ref = pair_setup(tmp_path)
    hyb = np.hstack([ref[:, :2], fake_pq(B.split_features(text, cooc, 2, n_codebook=4, pca_dim=8), None)[:, 2:]])
    np.save(tmp_path / "hyb.npy", hyb)
    assert B.main(["control", "--mode", "drop", "--ids", str(tmp_path / "hyb.npy"), "--behavior-codes", "2",
                   "--out", str(tmp_path / "text.npy"), "--processed-dir", str(proc), "--proxy-users", "40",
                   "--report", str(tmp_path / "drop.json")]) == 0
    out = np.load(tmp_path / "text.npy")
    np.testing.assert_array_equal(out, hyb[:, :2])
    rep = json.loads((tmp_path / "drop.json").read_text(encoding="utf-8"))
    assert rep["mode"] == "drop" and rep["n_codebook_out"] == 2 and "seed" not in rep
    assert rep["proxy_ndcg@10_source"] > rep["proxy_ndcg@10_control"]      # bỏ khối hành vi: mất tín hiệu cặp
