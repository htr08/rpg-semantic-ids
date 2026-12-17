from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Sequence

DEFAULT_REPO = os.environ.get("RPG_KDD2025_DIR", "/content/RPG_KDD2025")
DEFAULT_ROOT = os.environ.get("RPG_ROOT", "/content/drive/MyDrive/rpg")
DEFAULT_SENT_EMB_MODEL = "sentence-transformers/sentence-t5-base"
DEFAULT_SENT_EMB_DIM = 768
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_COLUMNS = ["run_id", "seed", "gpu_hours", "best_epoch", "val_ndcg10",
               "test_recall5", "test_recall10", "test_ndcg5", "test_ndcg10", "finished_at"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python scripts/run_rpg.py", description='Chạy code gốc RPG_KDD2025 (không sửa) với cấu hình của nhóm; mọi output ghi ra một thư mục gốc.')
    p.add_argument("--repo", default=DEFAULT_REPO, help="thư mục code gốc RPG_KDD2025 (commit 7dcf95c)")
    p.add_argument("--root", default=DEFAULT_ROOT, help="thư mục gốc chứa cache, ckpt, logs, results")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--run_id", default=None,
                   help="mặc định main_s<seed>, <tên>_s<seed>, <run gốc>_salvage hoặc <run gốc>_rankings "
                        "(thêm _s<seed> khi --seed khác seed train của run gốc)")
    p.add_argument("--cache_name", default="cache", help="thư mục cache bên trong --root")
    p.add_argument("--sent_emb_model", default=DEFAULT_SENT_EMB_MODEL,
                   help="adapter: 'x/<tên>' để code gốc đọc file <tên>.sent_emb hoặc <tên>_OPQ<m>,IVF1,PQ<m>x8.sem_ids")
    p.add_argument("--n_codebook", type=int, default=32,
                   help="số vị trí mã m của semantic ID (mặc định 32 như cấu hình Beauty của code gốc); "
                        "đổi chỉ khi nạp ID qua adapter với cùng m, ví dụ control 24 mã văn bản")
    p.add_argument("--sent_emb_dim", type=int, default=None,
                   help="số chiều embedding; mặc định 768, hoặc lấy từ <tên>.adapter.json ở chế độ (a)")
    p.add_argument("--checkpoint", default=None, help="chỉ chấm test từ checkpoint có sẵn, không train")
    p.add_argument("--rankings-output", "--rankings_output", dest="rankings_output", type=Path,
                   help="xuất ranking test JSONL từ checkpoint")
    p.add_argument("--processed-dir", "--processed_dir", dest="processed_dir", type=Path,
                   default=PROJECT_ROOT / "data" / "processed")
    p.add_argument("--splits-dir", "--splits_dir", dest="splits_dir", type=Path,
                   default=PROJECT_ROOT / "data" / "splits")
    p.add_argument("--overwrite_results", action="store_true",
                   help="cho phép ghi đè cả JSON kết quả và ranking nếu có")
    args = p.parse_args(argv)
    if args.rankings_output and not args.checkpoint:
        p.error("--rankings-output cần --checkpoint")
    return args


def adapter_name(args: argparse.Namespace) -> str | None:
    if args.sent_emb_model == DEFAULT_SENT_EMB_MODEL:
        return None
    return os.path.basename(args.sent_emb_model)


def source_run_seed(root: str | Path, source: str) -> int | None:
    path = results_path(root, source)
    if path.exists():
        seed = json.loads(path.read_text(encoding="utf-8")).get("seed")
        if seed is not None:
            return int(seed)
    match = re.search(r"_s(\d+)$", source)
    return int(match.group(1)) if match else None


def default_run_id(args: argparse.Namespace) -> str:
    if args.run_id:
        return args.run_id
    if args.checkpoint:
        source = Path(args.checkpoint).parent.name
        if not args.rankings_output:
            return f"{source}_salvage"
        same_seed = source_run_seed(args.root, source) == args.seed
        return f"{source}_rankings" if same_seed else f"{source}_rankings_s{args.seed}"
    name = adapter_name(args)
    return f"main_s{args.seed}" if name is None else f"{name}_s{args.seed}"


def build_config(args: argparse.Namespace) -> dict:
    run_id = default_run_id(args)
    root = args.root
    cfg = {
        "category": "Beauty", "lr": 0.01, "temperature": 0.03,
        "n_codebook": args.n_codebook, "codebook_size": 256,
        "num_beams": 20, "n_edges": 200, "propagation_steps": 3,
        "sent_emb_model": args.sent_emb_model,
        "sent_emb_dim": args.sent_emb_dim or DEFAULT_SENT_EMB_DIM, "sent_emb_pca": 128,
        "rand_seed": args.seed, "epochs": args.epochs, "run_id": run_id,
        "cache_dir": f"{root}/{args.cache_name}/",
        "ckpt_dir": f"{root}/ckpt/{run_id}/",
        "log_dir": f"{root}/logs/",
        "tensorboard_log_dir": f"{root}/tb/",
        "faiss_omp_num_threads": os.cpu_count() or 2,
    }
    if args.checkpoint:
        cfg["steps"] = 0
    return cfg


def results_path(root: str | Path, run_id: str) -> Path:
    return Path(root) / "results" / f"{run_id}.json"


def check_results_free(root: str | Path, run_id: str, overwrite: bool = False) -> None:
    path = results_path(root, run_id)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} đã tồn tại; đặt --run_id khác hoặc thêm --overwrite_results")


def check_adapter(args: argparse.Namespace) -> dict | None:
    name = adapter_name(args)
    if name is None:
        if args.n_codebook != 32:
            raise ValueError("--n_codebook khác 32 chỉ dùng khi nạp semantic ID qua adapter (--sent_emb_model x/<tên>)")
        return None
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from adapters.load_ids import processed_dir, resolve_run

    info = resolve_run(processed_dir(Path(args.root) / args.cache_name), name, args.sent_emb_dim,
                       n_codebook=args.n_codebook)
    if info["mode"] == "embeddings":
        args.sent_emb_dim = info["sent_emb_dim"]
    return info


def source_run_metrics(root: str | Path, checkpoint: str) -> dict:
    source = Path(checkpoint).parent.name
    path = results_path(root, source)
    if not path.exists():
        return {"source_run": source}
    src = json.loads(path.read_text(encoding="utf-8"))
    return {"source_run": source, "best_epoch": src.get("best_epoch"),
            "best_val_ndcg10": src.get("best_val_ndcg10")}


def patch_torchvision_videoreader() -> bool:
    try:
        import torchvision.io as tvio
    except ImportError:
        return False
    if hasattr(tvio, "VideoReader"):
        return False

    class _NoVideoReader:
        pass

    tvio.VideoReader = _NoVideoReader
    return True


def write_results(out: dict, root: str | Path, overwrite: bool = False) -> Path:
    check_results_free(root, out["run_id"], overwrite)
    path = results_path(root, out["run_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")

    log_path = path.parent / "log.csv"
    new = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(LOG_COLUMNS)
        t = out["test"]
        w.writerow([out["run_id"], out["seed"], out["gpu_hours"], out["best_epoch"], out["best_val_ndcg10"],
                    t.get("recall@5"), t.get("recall@10"), t.get("ndcg@5"), t.get("ndcg@10"), out["finished_at"]])
    return path


def main(argv: Sequence[str] | None = None) -> dict:
    args = parse_args(argv)
    run_id = default_run_id(args)
    check_results_free(args.root, run_id, args.overwrite_results)
    info = check_adapter(args)
    if info:
        print(f"[run_rpg] Adapter {adapter_name(args)}: chế độ {info['mode']}, sent_emb_dim={args.sent_emb_dim}")
    cfg = build_config(args)
    if args.rankings_output:
        if args.rankings_output.exists() and not args.overwrite_results:
            raise FileExistsError(args.rankings_output)
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from adapters.load_ids import processed_dir, read_semantic_ids, sem_ids_path
        from adapters.rpg_rankings import run_with_rankings
        from src.preprocessing import sha256_file, verify_preprocessed

        manifest = verify_preprocessed(args.processed_dir, args.splits_dir)
        cache = processed_dir(cfg["cache_dir"], cfg["category"])
        encoder = os.path.basename(args.sent_emb_model)
        sem_ids = sem_ids_path(cache, encoder, cfg["n_codebook"], cfg["codebook_size"])
        if args.rankings_output.resolve() in {
            results_path(args.root, run_id).resolve(), Path(args.checkpoint).resolve(), sem_ids.resolve(),
        }:
            raise ValueError("Đường dẫn ranking phải khác checkpoint, semantic ID và JSON kết quả")
        read_semantic_ids(cache, encoder, n_codebook=cfg["n_codebook"], codebook_size=cfg["codebook_size"])

    sys.path.insert(0, args.repo)
    sys.argv = [os.path.basename(sys.argv[0]) or "run_rpg.py"]
    if patch_torchvision_videoreader():
        print("[run_rpg] Đã vá torchvision.io.VideoReader")
    from genrec.pipeline import Pipeline

    t0 = time.time()
    pipe = Pipeline(model_name="RPG", dataset_name="AmazonReviews2014",
                    checkpoint_path=args.checkpoint, config_dict=cfg)
    if args.rankings_output:
        if pipe.config["max_item_seq_len"] != manifest["max_history"]:
            raise ValueError(f"max_item_seq_len={pipe.config['max_item_seq_len']} của RPG không khớp "
                             f"max_history={manifest['max_history']} của dữ liệu đã xử lý")
        res, users, top_k = run_with_rankings(
            pipe, args.processed_dir, args.rankings_output, overwrite=args.overwrite_results,
        )
    else:
        res = pipe.run()
    out = {
        "run_id": run_id, "seed": args.seed, "gpu_hours": round((time.time() - t0) / 3600, 2),
        "best_epoch": res["best_epoch"], "best_val_ndcg10": res["best_val_score"],
        "test": dict(res["test_results"]),
        "sent_emb_model": args.sent_emb_model,
        "checkpoint": args.checkpoint or pipe.trainer.saved_model_ckpt,
        "finished_at": time.strftime("%Y-%m-%d %H:%M"),
    }
    if args.checkpoint:
        out["mode"] = "evaluate_only"
        for key, value in source_run_metrics(args.root, args.checkpoint).items():
            if key == "source_run" or out.get(key) is None:
                out[key] = value
    if args.rankings_output:
        import torch

        device = pipe.accelerator.device
        if device.type == "cpu":
            out["gpu_hours"] = 0
        out["ranking_export"] = {
            "split": "test", "inference_seed": args.seed, "users": users, "top_k": top_k,
            "path": str(args.rankings_output),
            "sha256": sha256_file(args.rankings_output),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "semantic_ids_sha256": sha256_file(sem_ids),
            "test_split_file_sha256": manifest["artifacts"]["test.jsonl"]["sha256"],
            "split_manifest_sha256": sha256_file(args.splits_dir / "manifest.json"),
            "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_version": str(torch.__version__), "eval_batch_size": pipe.config["eval_batch_size"],
        }
    write_results(out, args.root, args.overwrite_results)
    print("DONE", json.dumps(out, default=str))
    return out


if __name__ == "__main__":
    main()
