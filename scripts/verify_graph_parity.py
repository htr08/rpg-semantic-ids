"""Đối chiếu adjacency đã xuất với bộ dựng đồ thị của RPG tại commit đã pin."""

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.cluster_metrics import _utf8_stdout
from src.graph import ROOT, RPG_REVISION, load_catalog, load_checkpoint_weights, load_config
from src.preprocessing import sha256_file


def compare_adjacencies(actual, upstream):
    if actual.shape != upstream.shape:
        raise ValueError(f"Shape adjacency khác RPG: {actual.shape}, cần {upstream.shape}")
    different = actual != upstream
    return {
        "n_items": actual.shape[0],
        "neighbors_per_item": actual.shape[1],
        "positions_compared": actual.size,
        "positions_different": int(np.count_nonzero(different)),
        "rows_with_different_ordered_neighbors": int(np.count_nonzero(different.any(axis=1))),
        "rows_with_different_neighbor_set": int(np.count_nonzero(
            np.any(np.sort(actual, axis=1) != np.sort(upstream, axis=1), axis=1)
        )),
    }


def load_upstream_graph(repo, torch):
    """Đọc đúng hai hàm thuần tensor từ blob đã pin, không khởi tạo backbone RPG."""
    filename = "genrec/models/RPG/model.py"
    source = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{RPG_REVISION}:{filename}"], encoding="utf-8"
    )
    model = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == "RPG")
    names = ("build_ii_sim_mat", "build_adjacency_list")
    methods = [node for node in model.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"torch": torch, "F": torch.nn.functional}
    exec(compile(ast.Module(body=methods, type_ignores=[]), filename, "exec"), namespace)
    return (namespace[name] for name in names)


def main(argv=None):
    _utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Checkout RPG_KDD2025 tại 7dcf95c")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--semantic-ids", type=Path, required=True)
    parser.add_argument("--adjacency", type=Path, required=True, help="Mảng .npy do src.graph dựng")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data" / "splits")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "graph_hubness.yaml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        import torch

        build_similarity, build_list = load_upstream_graph(args.repo, torch)

        config = load_config(args.config)
        codes, _, _, _ = load_catalog(args.semantic_ids, args.processed_dir, args.splits_dir)
        weights = load_checkpoint_weights(args.checkpoint)
        offset = 1 + config["codebook_size"] * np.arange(codes.shape[1])
        tokens = torch.from_numpy(np.pad(codes + offset, ((1, 0), (0, 0))))
        model = SimpleNamespace(
            dataset=SimpleNamespace(n_items=len(codes) + 1), item_id2tokens=tokens,
            tokenizer=SimpleNamespace(n_digit=codes.shape[1], codebook_size=config["codebook_size"]),
            gpt2=SimpleNamespace(wte=SimpleNamespace(weight=weights), device=weights.device),
            chunk_size=1024, n_edges=config["n_edges"],
        )
        expected = build_list(model, build_similarity(model))[1:].numpy()
        actual = np.load(args.adjacency, allow_pickle=False)
        result = compare_adjacencies(actual, expected)
        result.update({"rpg_source_revision": RPG_REVISION, "torch_version": str(torch.__version__),
                       "device": "cpu", "adjacency_sha256": sha256_file(args.adjacency)})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Lỗi: {error}\n")
    print(f"Đã ghi {args.output}")
    return int(result["positions_different"] > 0)


if __name__ == "__main__":
    sys.exit(main())
