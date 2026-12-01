"""Kiểm tra đồ thị giải mã và phép đo bậc vào của RQ3."""

import json
import sys
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from scripts.analyze_graph_robustness import degrees_at_depth, uniform_null_degrees
from scripts.verify_graph_parity import compare_adjacencies
from src import graph
from src.evaluate import build_evaluation_context
from src.graph import analyze_graph, build_adjacency, load_config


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
