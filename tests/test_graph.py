"""Kiểm tra đồ thị giải mã và phép đo bậc vào của RQ3."""

import hashlib
import json
import sys
import types
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from math import comb

from scripts import analyze_graph_robustness as robustness
from scripts.analyze_graph_robustness import degrees_at_depth, uniform_null_degrees
from scripts.verify_graph_parity import compare_adjacencies
from src import graph
from src.evaluate import build_evaluation_context
from src.graph import analyze_graph, build_adjacency, load_config, summarize_degrees


def test_adjacency_matches_dense_token_cosines_with_rpg_item_ids():
    torch = pytest.importorskip("torch", reason="Kiểm tra số học trên máy có torch; CI kiểm tra đầu vào riêng")
    codes = np.array([[0, 1], [1, 0], [0, 1], [1, 2], [2, 0]])
    weights = torch.rand(8, 4, generator=torch.Generator().manual_seed(42))
    selected = torch.stack([weights[1 + 3 * pos + codes[:, pos]] for pos in range(2)])
    real_scores = sum(
        (torch.nn.functional.cosine_similarity(vectors[:, None], vectors[None, :], dim=-1) + 1) / 2
        for vectors in selected
    ) / len(selected)
    padded_scores = torch.nn.functional.pad(real_scores, (1, 0))
    expected = padded_scores.topk(3, dim=1).indices.numpy()

    actual = build_adjacency(codes, weights, codebook_size=3, k=3, block_size=2)

    np.testing.assert_array_equal(actual, expected)
    assert np.all(np.any(actual == np.arange(1, len(codes) + 1)[:, None], axis=1))


def test_graph_counts_directed_neighbors_and_louvain_uses_undirected_union():
    items = [{"item_id": item, "asin": str(item)} for item in range(1, 5)]
    context = build_evaluation_context(
        [{"user_id": 1, "item_ids": [2, 2, 3]}, {"user_id": 2, "item_ids": [3, 2]}], items,
    )
    labels = {"leaf": ["A", "A", "B", None], "level3": ["C"] * 4}
    adjacency = np.array([[1, 2, 3], [2, 1, 3], [3, 1, 2], [4, 1, 2]])

    report, degree, train_counts = analyze_graph(adjacency, items, context, labels, louvain_seed=42)

    np.testing.assert_array_equal(degree, [3, 3, 2, 0])
    np.testing.assert_array_equal(train_counts, [0, 3, 2, 0])
    assert report["directed_edges"] == 8
    assert report["self_edges_excluded"] == 4
    assert report["indegree"]["skewness"] == pytest.approx(-np.sqrt(2))
    assert report["popularity"]["spearman"] == pytest.approx(7 / 18)
    assert report["louvain"]["undirected_edges"] == 5
    assert report["louvain"]["category_agreement"]["leaf"]["labeled_items"] == 3
    assert [hub["item_id"] for hub in report["top_hubs"]] == [1, 2, 3, 4]


def test_graph_handles_padding_and_edgeless_catalog():
    items = [{"item_id": 1, "asin": "A"}, {"item_id": 2, "asin": "B"}]
    context = build_evaluation_context([], items)
    labels = {"leaf": [None, None], "level3": [None, None]}

    report, degree, _ = analyze_graph(
        np.array([[1, 0], [0, 2]]), items, context, labels, louvain_seed=42,
    )

    np.testing.assert_array_equal(degree, [0, 0])
    assert report["padding_edges_excluded"] == 2
    assert report["louvain"]["community_sizes"] == [1, 1]
    assert report["louvain"]["modularity"] is None
    assert report["popularity"]["spearman"] is None


def test_louvain_passes_seed_and_computes_modularity(monkeypatch):
    def partition(network, *, weight, seed):
        assert weight is None and seed == 73
        assert set(network.edges) == {(0, 1), (2, 3)}
        return [{0, 1}, {2, 3}]

    monkeypatch.setattr(nx.community, "louvain_communities", partition)
    labels = {"leaf": ["A", "A", "B", "B"], "level3": ["C"] * 4}
    result = graph.analyze_communities(nx.Graph([(0, 1), (2, 3)]), labels, 73)
    assert result["modularity"] == pytest.approx(0.5)
    assert result["category_agreement"]["leaf"]["nmi"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("codes", "message"),
    [([[1.5]], "ma trận mã nguyên"), ([[2]], "ngoài phạm vi codebook")],
)
def test_bad_codes_fail_before_importing_torch(codes, message):
    with pytest.raises(ValueError, match=message):
        build_adjacency(codes, None, codebook_size=2, k=1)


@pytest.mark.parametrize(
    ("yaml_text", "message"),
    [("", "YAML mapping"), ("n_edges: '200'\n", "n_edges phải là số nguyên"), ("n_edges: 200\n", "thiếu khóa codebook_size")],
)
def test_graph_config_errors_explain_bad_keys(tmp_path, yaml_text, message):
    path = tmp_path / "graph.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_checkpoint_errors_explain_invalid_content(tmp_path):
    torch = pytest.importorskip("torch", reason="Cần torch để kiểm tra giải tuần tự checkpoint thật")
    path = tmp_path / "model.pth"
    for content in (b"", b"not a torch checkpoint"):
        path.write_bytes(content)
        with pytest.raises(ValueError, match="Không đọc được checkpoint"):
            graph.load_checkpoint_weights(path)
    torch.save({"unexpected": torch.ones(1)}, path)
    with pytest.raises(ValueError, match="thiếu tensor gpt2.wte.weight"):
        graph.load_checkpoint_weights(path)


def test_graph_main_writes_outputs_and_handles_missing_plot_dependency(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="test"))
    items = [{"item_id": 1, "asin": "A"}, {"item_id": 2, "asin": "B"}]
    labels = {"leaf": ["A", "B"], "level3": ["C", "C"]}
    context = build_evaluation_context([], items)
    adjacency = np.array([[1, 2], [2, 1]], dtype=np.int32)
    monkeypatch.setattr(graph, "load_catalog", lambda *args: (np.zeros((2, 1), dtype=int), items, context, labels))
    monkeypatch.setattr(graph, "load_checkpoint_weights", lambda path: None)
    monkeypatch.setattr(graph, "build_adjacency", lambda *args, **kwargs: adjacency)
    for name in ("checkpoint.pth", "ids.sem_ids", "manifest.json"):
        (tmp_path / name).write_bytes(b"fixture")
    config = tmp_path / "graph.yaml"
    config.write_text("n_edges: 2\ncodebook_size: 2\nblock_size: 16\nlouvain_seed: 42\n", encoding="utf-8")
    out, adj = tmp_path / "out.json", tmp_path / "out.npy"
    args = [
        "--checkpoint", str(tmp_path / "checkpoint.pth"), "--semantic-ids", str(tmp_path / "ids.sem_ids"),
        "--splits-dir", str(tmp_path), "--config", str(config), "--output", str(out),
        "--adjacency-output", str(adj),
    ]

    def fail_plot(*args):
        raise ModuleNotFoundError("matplotlib")

    monkeypatch.setattr(graph, "plot_hubness", fail_plot)
    with pytest.raises(SystemExit) as missing:
        graph.main(args + ["--figure", str(tmp_path / "plot.png")])
    assert missing.value.code == 1
    assert "matplotlib" in capsys.readouterr().err
    assert not out.exists() and not adj.exists()
    assert graph.main(args) == 0
    assert json.loads(out.read_bytes())["adjacency_sha256"] == graph.sha256_file(adj)
    np.testing.assert_array_equal(np.load(adj), adjacency)


def test_small_depth_skips_self_before_counting_and_null_preserves_outdegree():
    adjacency = np.array([[1, 2, 3], [1, 2, 3], [3, 1, 2]])
    degree, outdegree = degrees_at_depth(adjacency, nonself_k=1)
    np.testing.assert_array_equal(degree, [2, 1, 0])
    np.testing.assert_array_equal(outdegree, [1, 1, 1])
    np.testing.assert_array_equal(uniform_null_degrees([2, 2, 2], 42), [2, 2, 2])


def test_parity_distinguishes_order_from_neighbor_set():
    actual = np.array([[1, 2], [2, 1], [3, 1]])
    reference = np.array([[2, 1], [2, 3], [3, 1]])
    assert compare_adjacencies(actual, reference) == {
        "n_items": 3, "neighbors_per_item": 2, "positions_compared": 6, "positions_different": 3,
        "rows_with_different_ordered_neighbors": 2, "rows_with_different_neighbor_set": 1,
    }


def test_head_hub_p_value_matches_hand_count():
    # 10 item, nhóm phổ biến {1, 2, 3, 4}; 5 hub (ID 1, 2, 3, 5, 6) có 3 item phổ biến.
    degree = np.array([9, 8, 7, 0, 6, 5, 1, 1, 1, 1])
    summary, hubs = summarize_degrees(degree, np.arange(10), {1, 2, 3, 4}, n_hubs=5)
    popularity = summary["popularity"]
    assert (hubs + 1).tolist() == [1, 2, 3, 5, 6] and popularity["head_hubs"] == 3
    assert popularity["expected_head_hubs_if_independent"] == pytest.approx(5 * 4 / 10)
    # P(X >= 3) = [C(4,3)C(6,2) + C(4,4)C(6,1)] / C(10,5) = 66/252
    expected = (comb(4, 3) * comb(6, 2) + comb(4, 4) * comb(6, 1)) / comb(10, 5)
    assert popularity["p_at_least_head_hubs_if_independent"] == pytest.approx(expected)


CONFIG = {"codebook_size": 3, "n_edges": 2, "block_size": 2}
CODES = np.zeros((3, 2), dtype=int)
SOURCE = {"checkpoint_sha256": "a", "semantic_ids_sha256": "b", "config_sha256": "c"}


def fake_build(calls):
    def build(codes, weights, **kwargs):
        calls.append(kwargs)
        return np.array([[1, 2], [2, 3], [3, 1]])
    return build


def test_adjacency_cache_records_inputs_and_reuses_only_matching_ones(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(robustness, "build_adjacency", fake_build(calls))
    path = tmp_path / "main_s42.npy"
    built = robustness.load_or_build(path, True, CODES, None, CONFIG, SOURCE)
    assert len(calls) == 1
    assert json.loads(robustness.provenance_path(path).read_text(encoding="utf-8")) == SOURCE
    reused = robustness.load_or_build(path, True, CODES, None, CONFIG, SOURCE)
    assert len(calls) == 1 and np.array_equal(built, reused)
    with pytest.raises(ValueError, match="không được dựng từ đầu vào hiện tại"):
        robustness.load_or_build(path, True, CODES, None, CONFIG, {**SOURCE, "checkpoint_sha256": "khác"})
    robustness.load_or_build(path, False, CODES, None, CONFIG, {**SOURCE, "checkpoint_sha256": "khác"})
    assert len(calls) == 2


def test_adjacency_cache_without_inputs_record_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(robustness, "build_adjacency", fake_build([]))
    path = tmp_path / "main_s42.npy"
    np.save(path, np.array([[1, 2], [2, 3], [3, 1]]))
    with pytest.raises(ValueError, match="--reuse-artifacts"):
        robustness.load_or_build(path, True, CODES, None, CONFIG, SOURCE)


def test_louvain_cache_is_tied_to_adjacency_and_seed(tmp_path, monkeypatch):
    seeds = []

    def communities(graph_, labels, seed):
        seeds.append(seed)
        agreement = {"nmi": seed / 100, "ami": seed / 100}
        return {"n_communities": 2, "modularity": seed / 100,
                "category_agreement": {"leaf": agreement, "level3": agreement}}

    monkeypatch.setattr(robustness, "analyze_communities", communities)
    adjacency = np.array([[1, 2], [2, 3], [3, 1]])
    first = robustness.community_trials(adjacency, {}, tmp_path, True, 42, {"adjacency_sha256": "x"})
    assert seeds == list(range(42, 52))
    record = json.loads((tmp_path / "louvain_42.json.inputs.json").read_text(encoding="utf-8"))
    assert record == {"adjacency_sha256": "x", "louvain_seed": 42}
    assert robustness.community_trials(adjacency, {}, tmp_path, True, 42, {"adjacency_sha256": "x"}) == first
    assert seeds == list(range(42, 52))
    with pytest.raises(ValueError, match="không được dựng từ đầu vào hiện tại"):
        robustness.community_trials(adjacency, {}, tmp_path, True, 42, {"adjacency_sha256": "y"})


# --- degree_trials và main() của scripts.analyze_graph_robustness (review 04/12) ---

def adjacency_from(rows):
    return np.array(rows, dtype=np.int64)


# 6 item, mỗi hàng: tự nối rồi 3 láng giềng. Bậc vào (bỏ tự nối) tính tay: [5, 4, 3, 2, 2, 2].
TRAINED = adjacency_from([[1, 2, 3, 4], [2, 1, 3, 5], [3, 1, 2, 6], [4, 1, 2, 3], [5, 1, 6, 2], [6, 1, 5, 4]])
# Đổi nhãn item x -> 7 - x ở cả nguồn và đích: bậc vào thành [2, 2, 2, 3, 4, 5].
RELABELED = adjacency_from([[7 - x for x in TRAINED[6 - item]] for item in range(1, 7)])
# Spearman tính tay giữa [5, 4, 3, 2, 2, 2] và [2, 2, 2, 3, 4, 5] (hạng trung bình khi hòa): −13,5 / 15,5.
RHO_REVERSED = -27 / 31


def test_degree_trials_compares_trained_with_control_and_seeds():
    trained = {42: TRAINED, 43: TRAINED, 44: RELABELED}
    randomized = {42: RELABELED, 43: RELABELED, 44: TRAINED}
    result = robustness.degree_trials(trained, randomized, np.arange(6), {6})
    for name in ("decoding", "n10"):
        by_seed = result[name]["by_seed"]
        assert by_seed[42]["trained"]["indegree"]["p100"] == 5
        for seed in (42, 43, 44):
            assert by_seed[seed]["spearman_trained_vs_random_token_weights"] == pytest.approx(RHO_REVERSED)
        between = {tuple(row["seeds"]): row for row in result[name]["between_trained_seeds"]}
        assert between[(42, 43)]["spearman"] == pytest.approx(1)
        assert between[(42, 44)]["spearman"] == pytest.approx(RHO_REVERSED)
        assert between[(43, 44)]["spearman"] == pytest.approx(RHO_REVERSED)
        # Chỉ có 6 item nên top-20 của mỗi seed là cả catalog.
        assert {row["top20_overlap"] for row in between.values()} == {6}


def test_main_rejects_parity_of_another_adjacency(tmp_path, monkeypatch, capsys):
    torch = types.ModuleType("torch")
    torch.__version__ = "test"
    torch.float32 = "float32"
    torch.randn = lambda shape, dtype, generator: np.zeros(shape)
    torch.Generator = lambda: types.SimpleNamespace(manual_seed=lambda seed: None)
    monkeypatch.setitem(sys.modules, "torch", torch)
    items = [{"item_id": item} for item in (1, 2, 3)]
    context = types.SimpleNamespace(train_counts={1: 0, 2: 0, 3: 0}, head_items=set())
    monkeypatch.setattr(robustness, "load_catalog", lambda *args: (np.zeros((3, 2), dtype=int), items, context, None))
    monkeypatch.setattr(robustness, "load_embeddings", lambda path: np.zeros((3, 4)))
    monkeypatch.setattr(robustness, "load_checkpoint_weights", lambda path: np.zeros((5, 2)))
    monkeypatch.setattr(robustness, "build_adjacency", lambda *args, **kwargs: np.tile([1, 2, 3], (3, 4))[:, :11])
    config = tmp_path / "graph.yaml"
    config.write_text("n_edges: 11\ncodebook_size: 2\nblock_size: 2\nlouvain_seed: 42\n", encoding="utf-8")
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "manifest.json").write_text("{}", encoding="utf-8")
    checkpoints = []
    for seed in (42, 43, 44):
        path = tmp_path / f"main_s{seed}.pth"
        path.write_bytes(str(seed).encode())
        checkpoints.append(str(path))
    for name in ("ids.sem_ids", "emb.npy"):
        (tmp_path / name).write_bytes(b"x")
    work = tmp_path / "work"
    work.mkdir()
    (work / "parity_42.json").write_text(json.dumps({"adjacency_sha256": "khác"}), encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        robustness.main(["--checkpoints", *checkpoints, "--semantic-ids", str(tmp_path / "ids.sem_ids"),
                         "--embedding", str(tmp_path / "emb.npy"), "--config", str(config),
                         "--splits-dir", str(splits), "--processed-dir", str(tmp_path),
                         "--work-dir", str(work), "--output", str(tmp_path / "out.json")])
    assert exit_info.value.code == 1
    assert "Parity của seed 42 không khớp adjacency" in capsys.readouterr().err
    assert not (tmp_path / "out.json").exists()
    # Cache seed 42 dựng trước lượt kiểm parity ghi cả manifest dữ liệu (thứ tự item, nhãn danh mục).
    record = json.loads((work / "main_s42.npy.inputs.json").read_text(encoding="utf-8"))
    assert record["split_manifest_sha256"] == hashlib.sha256(b"{}").hexdigest()
