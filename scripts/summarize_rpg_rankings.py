"""Tổng hợp báo cáo xuất ranking RPG và đối chiếu nguồn của từng lượt chấm."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev

from src.evaluate import evaluate, load_rankings, load_split
from src.preprocessing import sha256_file

RUNS = {model: [f"{prefix}_s{seed}" for seed in (42, 43, 44)]
        for model, prefix in (("opq", "main"), ("hybrid", "hyb"))}
METRICS = ("recall@5", "recall@10", "ndcg@5", "ndcg@10")
RUNTIME_FIELDS = ("device", "gpu", "torch_version", "eval_batch_size")
# Sáu lượt export chính chạy trước khi run_rpg ghi hai khóa này. Với các lượt đó,
# split test được đối chiếu qua ``metrics.json`` của bộ chấm chung (xem report_run).
PROVENANCE_FIELDS = ("test_split_file_sha256", "inference_seed")
UPSTREAM_COMMIT = "7dcf95ce9e08601810efdd1c850ed6dada5f97c2"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_name(path):
    """Tên file của đường dẫn ghi trên Windows hoặc POSIX (JSON có thể tạo ở máy khác)."""
    return re.split(r"[\\/]", str(path))[-1]


def rng_rankings_path(root, run_id):
    """Ranking của lượt thử RNG nằm dưới ``--root`` theo cùng cấu trúc ``<run>/test/`` với lượt chính."""
    return root / run_id / "test" / "rankings.jsonl"


def metrics(source):
    return {key: source[key] for key in METRICS}


def read_verified_export(result, ranking_path, split, split_digest, *, allow_legacy=False):
    """Kiểm tra metadata của một lượt export; trả về ``(meta, rankings, legacy)``.

    Thiếu khóa nguồn gốc luôn báo lỗi, trừ khi ``allow_legacy`` và thiếu cả hai khóa
    (schema cũ). Khi đó người gọi phải tự đối chiếu split bằng nguồn khác.
    """
    meta = result["ranking_export"]
    present = [key for key in PROVENANCE_FIELDS if key in meta]
    legacy = allow_legacy and not present
    if not legacy and len(present) != len(PROVENANCE_FIELDS):
        missing = sorted(set(PROVENANCE_FIELDS) - set(present))
        raise ValueError(f"{ranking_path}: metadata thiếu {', '.join(missing)}")
    if (meta["split"] != "test" or meta["top_k"] != 10
            or (not legacy and meta["test_split_file_sha256"] != split_digest)
            or (not legacy and meta["inference_seed"] != result["seed"])
            or meta["sha256"] != sha256_file(ranking_path)):
        raise ValueError(f"{ranking_path}: metadata của lượt xuất không khớp")
    rankings = load_rankings(ranking_path)
    if rankings.keys() != split.keys() or len(rankings) != meta["users"]:
        raise ValueError(f"{ranking_path}: tập user không khớp split test")
    return meta, rankings, legacy


def report_run(root, run, model, split, split_digest):
    results = root / "results"
    folder = root / run / "test"
    export = read_json(results / f"{run}_rankings.json")
    meta, rankings, legacy = read_verified_export(
        export, folder / "rankings.jsonl", split, split_digest, allow_legacy=True,
    )
    scored = read_json(folder / "metrics.json")
    if (scored["split"] != "test" or scored["protocol"]["exclude_seen"]
            or scored["inputs"]["split"]["sha256"] != split_digest
            or scored["inputs"]["manifest"]["sha256"] != meta["split_manifest_sha256"]
            or scored["inputs"]["rankings"]["sha256"] != meta["sha256"]):
        raise ValueError(f"{run}: bộ chấm chung dùng split, ranking hoặc protocol khác")
    original = read_json(results / f"{run}.json")
    checkpoint = file_name(export["checkpoint"])
    if export["source_run"] != run or file_name(original["checkpoint"]) != checkpoint:
        raise ValueError(f"{run}: checkpoint không khớp lượt gốc")
    common = metrics(scored["metrics"])
    if any(not math.isclose(value, export["test"][key], rel_tol=0, abs_tol=1e-6)
           for key, value in common.items()):
        raise ValueError(f"{run}: metric của bộ chấm chung lệch RPG")
    report = {
        "run": run, "seed": original["seed"], "inference_seed": export["seed"],
        "export_metadata": "legacy" if legacy else "current",
        "model": model, "checkpoint": checkpoint, "checkpoint_sha256": meta["checkpoint_sha256"],
        "semantic_ids_sha256": meta["semantic_ids_sha256"], "rankings_sha256": meta["sha256"],
        "reference_test": metrics(original["test"]), "common_evaluation": common,
        "absolute_ndcg_at_10_difference": abs(common["ndcg@10"] - original["test"]["ndcg@10"]),
        "users_with_seen_item_in_top_10": sum(
            bool(set(items).intersection(split[user]["seen_item_ids"])) for user, items in rankings.items()
        ),
    }
    rescore_path = results / f"{run}_salvage.json"
    if rescore_path.exists():
        rescore = read_json(rescore_path)
        if file_name(rescore["checkpoint"]) != checkpoint:
            raise ValueError(f"{run}: checkpoint của lượt chấm lại khác lượt gốc")
        report["reference_checkpoint_rescore"] = {
            "rescore_seed": rescore["seed"], "ndcg@10": rescore["test"]["ndcg@10"],
        }
    return report, meta


def rng_report(root, result_paths, baseline, split, split_digest):
    baseline_export = read_json(root / "results" / "hyb_s42_rankings.json")
    baseline_meta = baseline_export["ranking_export"]
    checks = [{
        "inference_seed": baseline["inference_seed"],
        "rankings_sha256": baseline["rankings_sha256"],
        **baseline["common_evaluation"],
    }]
    same_fields = (*RUNTIME_FIELDS, "checkpoint_sha256", "semantic_ids_sha256", "split_manifest_sha256")
    for path in result_paths:
        export = read_json(path)
        ranking_path = rng_rankings_path(root, export["run_id"])
        meta, rankings, _ = read_verified_export(export, ranking_path, split, split_digest)
        if export["source_run"] != "hyb_s42" or any(meta[key] != baseline_meta[key] for key in same_fields):
            raise ValueError(f"{path}: thí nghiệm RNG cần cùng checkpoint, semantic ID, split và môi trường")
        common = metrics(evaluate(rankings, split, ks=(5, 10), exclude_seen=False))
        if any(not math.isclose(value, export["test"][key], rel_tol=0, abs_tol=1e-6)
               for key, value in common.items()):
            raise ValueError(f"{path}: metric của bộ chấm chung lệch RPG")
        checks.append({"inference_seed": export["seed"], "rankings_sha256": meta["sha256"], **common})
    if len({row["inference_seed"] for row in checks}) != len(checks):
        raise ValueError("Lượt chấm trong thí nghiệm RNG phải dùng seed phân biệt")
    checks.sort(key=lambda row: row["inference_seed"])
    summary = {}
    for key in ("ndcg@10", "recall@10"):
        values = [row[key] for row in checks]
        summary[key] = {"mean": mean(values), "sample_std": stdev(values),
                        "min": min(values), "max": max(values)}
    return {"checkpoint_run": "hyb_s42", "runs": checks, "summary": summary}


def build_report(root, test_file, result_paths=()):
    split = load_split(test_file)
    split_digest = sha256_file(test_file)
    runs, stats = [], {}
    runtime = manifest_digest = None
    for model, names in RUNS.items():
        reports = []
        for name in names:
            row, meta = report_run(root, name, model, split, split_digest)
            run_runtime = {key: meta[key] for key in RUNTIME_FIELDS}
            if runtime is not None and (runtime != run_runtime or manifest_digest != meta["split_manifest_sha256"]):
                raise ValueError(f"{name}: môi trường hoặc manifest khác các lượt trước")
            runtime, manifest_digest = run_runtime, meta["split_manifest_sha256"]
            reports.append(row)
        common = [row["common_evaluation"]["ndcg@10"] for row in reports]
        original = [row["reference_test"]["ndcg@10"] for row in reports]
        stats[model] = {
            "common_mean": mean(common), "common_sample_std": stdev(common),
            "reference_mean": mean(original), "reference_sample_std": stdev(original),
        }
        runs.extend(reports)
    report = {
        "upstream_commit": UPSTREAM_COMMIT,
        "protocol": {
            "split": "test", "keep_seen": True, "users": len(split), "top_k": 10,
            "test_split_file_sha256": split_digest, "split_manifest_sha256": manifest_digest,
        },
        "runs": runs, "ndcg_at_10": stats, "runtime": runtime,
    }
    if result_paths:
        baseline = next(row for row in runs if row["run"] == "hyb_s42")
        report["hybrid_rng_check"] = rng_report(root, result_paths, baseline, split, split_digest)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Thư mục chứa cache và các lượt xuất RPG")
    parser.add_argument("--test-file", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--rng-export", type=Path, action="append", default=[],
                        help="JSON của lượt chấm lại hyb_s42 với seed khác, có thể truyền nhiều lần")
    parser.add_argument("--output", type=Path, default=Path("reports/rpg_ranking_exports.json"))
    args = parser.parse_args(argv)
    report = build_report(args.root, args.test_file, args.rng_export)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
