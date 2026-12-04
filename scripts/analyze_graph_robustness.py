"""So sánh hubness qua ba checkpoint, hai đối chứng và mười seed Louvain."""

import argparse
import json
import platform
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import spearmanr

from src.cluster_metrics import _utf8_stdout
from src.clustering import fit_pca, l2_normalize, load_embeddings, run_kmeans
from src.graph import (
    ROOT, analyze_communities, build_adjacency, directed_edges, label_agreement,
    load_catalog, load_checkpoint_weights, load_config, summarize_degrees, undirected_graph,
)
from src.preprocessing import sha256_file, write_json

SEEDS = (42, 43, 44)


def degrees_at_depth(adjacency, nonself_k=None):
    rows, targets = directed_edges(adjacency)
    n_items = len(adjacency)
    if nonself_k is not None:
        sizes = np.bincount(rows, minlength=n_items)
        starts = np.repeat(np.cumsum(sizes) - sizes, sizes)
        within_depth = np.arange(len(rows)) - starts < nonself_k
        rows, targets = rows[within_depth], targets[within_depth]
    return np.bincount(targets, minlength=n_items), np.bincount(rows, minlength=n_items)


def uniform_null_degrees(outdegree, seed):
    """Giữ đúng số cạnh ra từng item. Chọn đích đều không hoàn lại, bỏ tự nối."""
    rng = np.random.default_rng(seed)
    n = len(outdegree)
    degree = np.zeros(n, dtype=np.int64)
    for source, count in enumerate(outdegree):
        sampled = rng.choice(n - 1, size=count, replace=False)
        sampled += sampled >= source
        degree[sampled] += 1
    return degree


def describe_sample(values):
    return {"mean": mean(values), "sample_std": stdev(values), "min": min(values), "max": max(values)}


def provenance_path(path):
    return path.with_name(path.name + ".inputs.json")


def reusable(path, reuse, provenance):
    """Chỉ dùng lại cache khi file phụ ghi đúng đầu vào của lượt chạy hiện tại."""
    if not (reuse and path.exists()):
        return False
    record = provenance_path(path)
    if not record.exists() or json.loads(record.read_bytes()) != provenance:
        raise ValueError(f"Cache {path} không được dựng từ đầu vào hiện tại; chạy lại không có --reuse-artifacts")
    return True


def load_or_build(path, reuse, codes, weights, config, provenance):
    if not reusable(path, reuse, provenance):
        adjacency = build_adjacency(
            codes, weights, codebook_size=config["codebook_size"], k=config["n_edges"], block_size=config["block_size"],
        )
        np.save(path, adjacency, allow_pickle=False)
        write_json(provenance_path(path), provenance)
    adjacency = np.load(path, allow_pickle=False)
    if (adjacency.shape != (len(codes), config["n_edges"]) or adjacency.dtype.kind not in "iu"
            or adjacency.min() < 0 or adjacency.max() > len(codes)):
        raise ValueError(f"Adjacency không hợp lệ: {path}")
    return adjacency


def degree_trials(trained, randomized, train_counts, head_items):
    result = {}
    for name, k in (("decoding", None), ("n10", 10)):
        by_seed, degree_by_seed, hubs_by_seed = {}, {}, {}
        for seed in SEEDS:
            degree, outdegree = degrees_at_depth(trained[seed], k)
            control, _ = degrees_at_depth(randomized[seed], k)
            null = uniform_null_degrees(outdegree, seed)
            observed, hubs = summarize_degrees(degree, train_counts, head_items)
            degree_by_seed[seed], hubs_by_seed[seed] = degree, set(hubs)
            by_seed[seed] = {
                "trained": {**observed, "top_hubs_item_ids": (hubs + 1).tolist()},
                "random_token_weights": summarize_degrees(control, train_counts, head_items)[0],
                "uniform_random_graph": summarize_degrees(null, train_counts, head_items)[0],
                "mean_outdegree_trained": float(outdegree.mean()),
                "spearman_trained_vs_random_token_weights": float(spearmanr(degree, control).statistic),
            }
        between = [
            {"seeds": [left, right], "top20_overlap": len(hubs_by_seed[left] & hubs_by_seed[right]),
             "spearman": float(spearmanr(degree_by_seed[left], degree_by_seed[right]).statistic)}
            for left, right in combinations(SEEDS, 2)
        ]
        result[name] = {"by_seed": by_seed, "between_trained_seeds": between}
    return result


def community_trials(adjacency, labels, work_dir, reuse, first_seed, provenance):
    rows = []
    graph = None
    for seed in range(first_seed, first_seed + 10):
        path = work_dir / f"louvain_{seed}.json"
        trial = {**provenance, "louvain_seed": seed}
        if reusable(path, reuse, trial):
            row = json.loads(path.read_bytes())
        else:
            if graph is None:
                graph = undirected_graph(len(adjacency), *directed_edges(adjacency))
            row = analyze_communities(graph, labels, seed)
            write_json(path, row)
            write_json(provenance_path(path), trial)
        rows.append(row)
    return {
        "per_seed": rows,
        "community_count": describe_sample([row["n_communities"] for row in rows]),
        "modularity": describe_sample([row["modularity"] for row in rows]),
        "category_agreement": {
            label: {
                metric: describe_sample([row["category_agreement"][label][metric] for row in rows])
                for metric in ("nmi", "ami")
            } for label in ("leaf", "level3")
        },
    }


def main(argv=None):
    _utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs=3, required=True, metavar="PTH",
                        help="Checkpoint OPQ theo thứ tự seed 42, 43, 44")
    parser.add_argument("--semantic-ids", type=Path, required=True)
    parser.add_argument("--embedding", type=Path, required=True, help="Embedding sentence-t5 theo thứ tự item ID")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data" / "splits")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "graph_hubness.yaml")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--reuse-artifacts", action="store_true",
                        help="Dùng lại adjacency và Louvain ở work-dir; từ chối khi file *.inputs.json thiếu hoặc lệch đầu vào")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        import networkx as nx
        import torch

        config = load_config(args.config)
        if config["n_edges"] < 11:
            raise ValueError("Cần ít nhất 11 cột adjacency để đo N_10 khi có tự nối")
        codes, items, context, labels = load_catalog(args.semantic_ids, args.processed_dir, args.splits_dir)
        counts = np.array([context.train_counts[item["item_id"]] for item in items])
        embeddings = load_embeddings(args.embedding)
        if len(embeddings) != len(items):
            raise ValueError("Embedding và catalog có số item khác nhau")
        args.work_dir.mkdir(parents=True, exist_ok=True)
        # Thứ tự item và nhãn danh mục (NMI/AMI của Louvain) lấy từ dữ liệu đã xử lý, nên cache gắn cả manifest.
        shared = {"semantic_ids_sha256": sha256_file(args.semantic_ids), "config_sha256": sha256_file(args.config),
                  "split_manifest_sha256": sha256_file(args.splits_dir / "manifest.json")}
        trained, randomized, inputs = {}, {}, {}
        for seed, checkpoint in zip(SEEDS, args.checkpoints, strict=True):
            weights = load_checkpoint_weights(checkpoint)
            source = {**shared, "checkpoint_sha256": sha256_file(checkpoint)}
            trained_file = args.work_dir / f"main_s{seed}.npy"
            random_file = args.work_dir / f"random_s{seed}.npy"
            trained[seed] = load_or_build(trained_file, args.reuse_artifacts, codes, weights, config, source)
            control = torch.randn(weights.shape, dtype=torch.float32, generator=torch.Generator().manual_seed(seed)) * 0.02
            randomized[seed] = load_or_build(
                random_file, args.reuse_artifacts, codes, control, config,
                {**source, "random_token_seed": seed, "random_token_std": 0.02},
            )
            inputs[seed] = {
                "checkpoint_sha256": sha256_file(checkpoint), "trained_adjacency_sha256": sha256_file(trained_file),
                "random_token_adjacency_sha256": sha256_file(random_file),
            }
            parity = args.work_dir / f"parity_{seed}.json"
            if parity.exists():
                result = json.loads(parity.read_bytes())
                if result["adjacency_sha256"] != inputs[seed]["trained_adjacency_sha256"]:
                    raise ValueError(f"Parity của seed {seed} không khớp adjacency")
                inputs[seed]["upstream_parity"] = result

        scores = degree_trials(trained, randomized, counts, context.head_items)
        louvain = community_trials(
            trained[42], labels, args.work_dir, args.reuse_artifacts, config["louvain_seed"],
            {**shared, "adjacency_sha256": inputs[42]["trained_adjacency_sha256"]},
        )
        reduced, _ = fit_pca(l2_normalize(embeddings), n_components=50, seed=42)
        groups, _, _ = run_kmeans(reduced, k=7, n_init=5, seed=42)
        report = {
            "inputs": {"checkpoints": inputs, "semantic_ids_sha256": sha256_file(args.semantic_ids),
                       "embedding_sha256": sha256_file(args.embedding),
                       "split_manifest_sha256": sha256_file(args.splits_dir / "manifest.json"),
                       "config_sha256": sha256_file(args.config)},
            "environment": {"python": platform.python_version(), "os": platform.system(),
                            "torch": str(torch.__version__), "networkx": nx.__version__, "device": "cpu"},
            "protocol": {"decoding_k": config["n_edges"], "small_k_nonself": 10,
                         "louvain_train_seed": 42, "random_token_std": 0.02},
            "degrees": scores,
            "louvain": louvain,
            "text_kmeans": {"k": 7, "pca_dims": 50, "seed": 42, "n_init": 5,
                            "category_agreement": label_agreement(labels, groups)},
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f"Lỗi: {error}\n")
    print(f"Đã ghi {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
