"""Tổng hợp đánh giá RQ4 và đo mức xuất hiện của hub trong top-10 (thành viên B)."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import yaml
from scipy.stats import spearmanr, ttest_ind
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from scripts.paired_t_test import load_scores, paired_t_test
from src.evaluate import (
    _cold_start_scores, build_evaluation_context, category_diversity, load_rankings, load_split,
)
from src.preprocessing import ROOT, read_records, sha256_file, verify_preprocessed, write_json

METRICS = (
    "recall@5", "recall@10", "ndcg@5", "ndcg@10",
    "coverage@10", "long_tail_ratio@10", "category_diversity@10",
)
SEED_METRICS = ("ndcg@10", "recall@10", "coverage@10", "long_tail_ratio@10")
# Không nhãn test nào là item đã xem, nên item đã xem trong top-10 luôn là lượt trượt.
# Hai độ đo dưới đây chỉ tính trên các vị trí top-10 là item chưa xem (không bù item mới).
UNSEEN_METRICS = ("coverage@10_unseen", "long_tail_ratio@10_unseen")


def load_model(runs, user_ids, inputs, *, artifacts_root=ROOT):
    """Kiểm tra thí nghiệm chấm cùng dữ liệu và gộp điểm mỗi user qua các seed."""
    directories = [artifacts_root / path for path in runs.values()]
    signature = ("test", inputs["split"], inputs["manifest"], False)
    by_metric = {metric: [] for metric in METRICS}
    provenance = {}
    for run, directory in zip(runs, directories, strict=True):
        report_path = directory / "metrics.json"
        report = json.loads(report_path.read_bytes())
        if (any(report["inputs"][key]["sha256"] != digest for key, digest in inputs.items())
                or set(report["protocol"]["ks"]) != {5, 10}):
            raise ValueError(f"{directory}: bộ dữ liệu hoặc K lệch protocol")
        rankings_path = directory / "rankings.jsonl"
        rankings_digest = sha256_file(rankings_path)
        if rankings_digest != report["inputs"]["rankings"]["sha256"]:
            raise ValueError(f"{directory}: ranking không khớp báo cáo đã chấm")
        for key in METRICS:
            by_metric[key].append(report["metrics"][key])
        provenance[str(run)] = {
            "directory": str(runs[run]),
            "metrics_sha256": sha256_file(report_path),
            "rankings_sha256": rankings_digest,
            "per_user_sha256": sha256_file(directory / "per_user.csv"),
            "metrics": {key: report["metrics"][key] for key in SEED_METRICS},
        }
    scores, _ = load_scores(directories, signature)
    if scores.keys() != set(user_ids):
        raise ValueError("Danh sách user đã chấm không khớp split test")
    summary = {
        key: {"mean": mean(values), "sample_std": stdev(values) if len(values) > 1 else None}
        for key, values in by_metric.items()
    }
    if not math.isclose(mean(scores.values()), summary["ndcg@10"]["mean"], abs_tol=1e-12):
        raise ValueError("NDCG@10 theo user không khớp số tổng hợp")
    return {"metrics": summary, "runs": provenance}, scores


def segment_users(histories, context, *, n_clusters, seed):
    """Phân cụm chỉ từ train, sắp cụm theo độ dài lịch sử trung bình."""
    if not histories or any(not history for history in histories):
        raise ValueError("Mỗi user phải có lịch sử train để phân khúc")
    features = np.array([
        (len(history), category_diversity(history, context.item_categories),
         sum(item in context.head_items for item in history) / len(history))
        for history in histories
    ], dtype=float)
    missing = np.isnan(features[:, 1])
    if missing.all():
        raise ValueError("Cần lịch sử có ít nhất hai item có danh mục để tính đa dạng")
    imputed = float(np.nanmedian(features[:, 1]))
    features[missing, 1] = imputed
    transformed = features.copy()
    transformed[:, 0] = np.log1p(transformed[:, 0])
    standardized = StandardScaler().fit_transform(transformed)
    labels = KMeans(n_clusters=n_clusters, n_init=20, random_state=seed).fit_predict(standardized)
    if len(set(labels)) != n_clusters:
        raise ValueError("Đặc trưng train không tạo đủ số phân khúc yêu cầu")
    groups = sorted((labels == index for index in range(n_clusters)),
                    key=lambda mask: features[mask, 0].mean())
    profiles = []
    for index, mask in enumerate(groups, 1):
        length, diversity, head_share = features[mask].mean(axis=0)
        profiles.append({
            "segment": index,
            "mean_history_length": float(length),
            "mean_category_diversity": float(diversity),
            "mean_head_share": float(head_share),
        })
    method = {"n_clusters": n_clusters, "seed": seed, "n_init": 20,
              "users_with_imputed_diversity": int(missing.sum()), "imputed_diversity": imputed}
    return groups, profiles, method


def group_scores(mask, scores):
    """Trung bình NDCG@10 của các user trong nhóm, với cùng trọng số mỗi user."""
    count = int(mask.sum())
    return {
        "users": count,
        "ndcg@10": {name: float(values[mask].mean()) if count else None for name, values in scores.items()},
    }


def cold_start_by_model(users, scores, split, train_counts):
    """Dùng các nhóm tần suất và quy tắc điểm từ bộ chấm chung, thêm nhóm còn lại (trên 20 lượt)."""
    results = {
        model: _cold_start_scores(users, {"ndcg@10": values}, split, train_counts)
        for model, values in scores.items()
    }
    shared = next(iter(results.values()))
    groups = [
        {
            "min": group["min_train_interactions"], "max": group["max_train_interactions"], "users": group["users"],
            "ndcg@10": {model: result["groups"][index]["ndcg@10"] for model, result in results.items()},
        }
        for index, group in enumerate(shared["groups"])
    ]
    # Bộ chấm chung chỉ đếm số user trên ngưỡng cuối; thêm nhóm đó để bảng phủ đủ mọi user.
    frequencies = np.array([train_counts[split[user]["target"]] for user in users])
    above = frequencies > groups[-1]["max"]
    groups.append({"min": groups[-1]["max"] + 1, "max": None, **group_scores(above, scores)})
    if sum(group["users"] for group in groups) != len(users):
        raise ValueError("Các nhóm cold-start không phủ đủ user test")
    return {**shared, "groups": groups}


def unseen_exposure(rankings, split, head_items, n_items, k=10):
    """Coverage và long-tail chỉ trên item chưa xem trong top-k, kèm tỉ lệ vị trí là item đã xem."""
    recommended, ratios, seen_slots, slots, users_with_seen = set(), [], 0, 0, 0
    for user in sorted(split):
        seen = set(split[user]["seen_item_ids"])
        top = rankings[user][:k]
        unseen = [item for item in top if item not in seen]
        slots += len(top)
        seen_slots += len(top) - len(unseen)
        users_with_seen += len(unseen) < len(top)
        recommended.update(unseen)
        if unseen:
            ratios.append(sum(item not in head_items for item in unseen) / len(unseen))
    return {
        "coverage@10_unseen": len(recommended) / n_items,
        "long_tail_ratio@10_unseen": float(np.mean(ratios)) if ratios else None,
        "seen_slot_share@10": seen_slots / slots if slots else None,
        "users_with_seen_item_in_top_10": int(users_with_seen),
    }


def add_unseen_metrics(model, split, head_items, n_items, *, artifacts_root=ROOT):
    """Thêm độ đo trên item chưa xem vào từng lượt chạy và vào bảng tổng hợp của mô hình."""
    for run in model["runs"].values():
        rankings = load_rankings(artifacts_root / run["directory"] / "rankings.jsonl")
        if rankings.keys() != split.keys():
            raise ValueError(f"{run['directory']}: ranking không khớp user test")
        extra = unseen_exposure(rankings, split, head_items, n_items)
        run["metrics"].update({key: extra[key] for key in UNSEEN_METRICS})
        run["seen_items_in_top_10"] = {
            key: extra[key] for key in ("seen_slot_share@10", "users_with_seen_item_in_top_10")
        }
    runs = list(model["runs"].values())
    for key in UNSEEN_METRICS:
        values = [run["metrics"][key] for run in runs]
        model["metrics"][key] = {"mean": mean(values), "sample_std": stdev(values) if len(values) > 1 else None}
    shares = [run["seen_items_in_top_10"]["seen_slot_share@10"] for run in runs]
    model["metrics"]["seen_slot_share@10"] = {
        "mean": mean(shares), "sample_std": stdev(shares) if len(shares) > 1 else None,
    }


def seed_spread(run_scores, mask):
    """Min–max theo seed của NDCG@10 trung bình trong nhóm (None nếu mô hình chỉ có một lượt)."""
    if len(run_scores) < 2:
        return None
    values = [float(scores[mask].mean()) for scores in run_scores]
    return [min(values), max(values)]


def compare_in_group(mask, users, left, right):
    """Paired t-test theo user trong nhóm, trên điểm trung bình seed."""
    selected = [user for user, keep in zip(users, mask, strict=True) if keep]
    return paired_t_test({u: left[u] for u in selected}, {u: right[u] for u in selected})


def group_comparison_pairs(config, models):
    """Các cặp (mô hình, đối chứng) so trong từng nhóm: cặp theo seed trước, rồi ``group_comparisons``."""
    pairs = []
    if config.get("seed_comparison_model"):
        pairs.append((config["seed_comparison_model"], config["reference_model"]))
    for pair in config.get("group_comparisons", []):
        if len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError(f"group_comparisons cần hai mô hình khác nhau: {pair}")
        pairs.append(tuple(pair))
    unknown = sorted({name for pair in pairs for name in pair} - models.keys())
    if unknown:
        raise ValueError(f"group_comparisons nhắc mô hình không có trong models: {unknown}")
    if len(set(pairs)) != len(pairs):
        raise ValueError("group_comparisons có cặp trùng")
    return pairs


def holm(p_values):
    """p-value hiệu chỉnh Holm–Bonferroni, giữ thứ tự đầu vào."""
    order = np.argsort(p_values, kind="stable")
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def add_holm(pairs, groups):
    """Hiệu chỉnh Holm riêng cho từng cặp, trên mọi nhóm tần suất và phân khúc có p-value."""
    for left, right in pairs:
        key = f"{left}_vs_{right}"
        tested = [group[key] for group in groups if group.get(key, {}).get("p_value") is not None]
        for result, adjusted in zip(tested, holm([result["p_value"] for result in tested]), strict=True):
            result["p_value_holm"] = adjusted
            result["holm_family_size"] = len(tested)


def compare_training_seeds(models, comparison, reference):
    """Welch hai phía với một quan sát cho mỗi lần train, giữ cố định bộ ID mỗi mô hình."""
    left = models[comparison]["runs"].values()
    right = models[reference]["runs"].values()
    if min(len(left), len(right)) < 2:
        raise ValueError("Kiểm định theo seed cần ít nhất hai lần train cho mỗi mô hình")
    results = {}
    extra = [key for key in UNSEEN_METRICS if all(key in run["metrics"] for run in (*left, *right))]
    for metric in (*SEED_METRICS, *extra):
        a = [run["metrics"][metric] for run in left]
        b = [run["metrics"][metric] for run in right]
        statistic = p_value = None
        if np.ptp(a) or np.ptp(b):
            test = ttest_ind(a, b, equal_var=False)
            statistic, p_value = float(test.statistic), float(test.pvalue)
        elif a[0] == b[0]:
            statistic, p_value = 0.0, 1.0
        results[metric] = {"mean_difference": mean(a) - mean(b), "statistic": statistic, "p_value": p_value}
    return {"model": comparison, "reference": reference, "n_model": len(left),
            "n_reference": len(right), "metrics": results}


def graph_indegree(adjacency, n_items):
    """Bậc vào của các item thật sau khi bỏ padding và cạnh tự nối."""
    if (adjacency.ndim != 2 or adjacency.shape[0] != n_items or not adjacency.shape[1]
            or adjacency.dtype.kind not in "iu" or adjacency.min() < 0 or adjacency.max() > n_items):
        raise ValueError("Adjacency phải dùng item ID đúng catalog")
    items = np.arange(1, n_items + 1)
    neighbors = adjacency[(adjacency > 0) & (adjacency != items[:, None])]
    return np.bincount(neighbors.astype(np.int64, copy=False), minlength=n_items + 1)[1:]


def indegree_sha256(indegree):
    """Băm số cạnh vào theo thứ tự item ID bằng int64 little-endian (chỉ để ghi nguồn)."""
    return hashlib.sha256(np.asarray(indegree, dtype="<i8").tobytes()).hexdigest()


def top_hubs(indegree, n_hubs=20):
    """``n_hubs`` item có bậc vào cao nhất, hòa thì ưu tiên ``item_id`` nhỏ hơn (chỉ số 0)."""
    return np.lexsort((np.arange(1, len(indegree) + 1), -indegree))[:n_hubs]


def reference_graph(indegree):
    """Đặc trưng của đồ thị tham chiếu dùng để kiểm tra đầu vào: tổng bậc vào và 20 hub."""
    return {
        "indegree_sum": int(indegree.sum()),
        "top_hubs": [[int(index + 1), int(indegree[index])] for index in top_hubs(indegree)],
    }


def check_reference_graph(indegree, expected):
    """Adjacency dựng lại ở môi trường khác có thể lệch vài láng giềng ngoài nhóm hub.

    Phép đo hub chỉ dùng 20 hub và bậc vào, nên kiểm tra đúng hai đại lượng đó thay cho
    checksum toàn bộ vector bậc vào.
    """
    actual = reference_graph(indegree)
    for key in ("indegree_sum", "top_hubs"):
        if actual[key] != expected[key]:
            raise ValueError(f"Đồ thị tham chiếu không khớp cấu hình ở {key}")


def exposure(indegree, rankings):
    """So bậc vào và tần suất top-10 trên toàn catalog, kể cả item chưa được gợi ý."""
    n_items = len(indegree)
    items = np.arange(1, n_items + 1)
    if any(item < 1 or item > n_items for row in rankings.values() for item in row[:10]):
        raise ValueError("Ranking có item ngoài catalog")
    counts = np.bincount([item for row in rankings.values() for item in row[:10]], minlength=n_items + 1)[1:]
    hubs = np.lexsort((items, -indegree))[:20]
    slots = int(counts.sum())
    rho = spearmanr(indegree, counts) if np.ptp(indegree) and np.ptp(counts) else None
    hub_slots = int(counts[hubs].sum())
    expected_per_item = slots / n_items
    leading_hubs = hubs[np.lexsort((hubs, -counts[hubs]))[:2]]
    leading_slots = int(counts[leading_hubs].sum())
    result = {
        "spearman": float(rho.statistic) if rho is not None else None,
        "p_value": float(rho.pvalue) if rho is not None and n_items >= 3 else None,
        "top10_slots": slots,
        "item_coverage": int(np.count_nonzero(counts)),
        "hub_slots": hub_slots,
        "hub_share": hub_slots / slots if slots else None,
        "uniform_expected_slots_per_item": expected_per_item,
        "hubs_above_uniform_expected_slots": int(np.count_nonzero(counts[hubs] > expected_per_item)),
        "two_most_exposed_hubs": (leading_hubs + 1).tolist(),
        "two_most_exposed_hubs_slots": leading_slots,
        "two_most_exposed_hubs_share_of_hub_slots": leading_slots / hub_slots if hub_slots else None,
    }
    return result, counts


def analyze(config, processed_dir, splits_dir, *, artifacts_root=ROOT):
    verify_preprocessed(processed_dir, splits_dir)
    train_path = processed_dir / "train_sequences.jsonl"
    items_path = processed_dir / "items.jsonl"
    test_path = processed_dir / "test.jsonl"
    inputs = {
        "split": sha256_file(test_path), "manifest": sha256_file(splits_dir / "manifest.json"),
        "train": sha256_file(train_path), "items": sha256_file(items_path),
    }
    split = load_split(test_path)
    users = sorted(split)
    train = sorted((row for _, row in read_records(train_path)), key=lambda row: row["user_id"])
    context = build_evaluation_context(train, (row for _, row in read_records(items_path)))
    if [row["user_id"] for row in train] != users:
        raise ValueError("Tập user train và test không khớp")
    groups, profiles, method = segment_users([row["item_ids"] for row in train], context, **config["segments"])

    n_items = len(context.catalog)
    model_reports, user_scores, run_scores = {}, {}, {}
    for name, spec in config["models"].items():
        model, scores = load_model(spec["runs"], users, inputs, artifacts_root=artifacts_root)
        add_unseen_metrics(model, split, context.head_items, n_items, artifacts_root=artifacts_root)
        model_reports[name] = {"label": spec["label"], **model}
        if spec.get("in_figure", True) is False:
            model_reports[name]["in_figure"] = False
        user_scores[name] = scores
        per_run = [load_scores([artifacts_root / path], None)[0] for path in spec["runs"].values()]
        run_scores[name] = [np.array([values[user] for user in users]) for values in per_run]
    scores = {name: np.array([values[user] for user in users]) for name, values in user_scores.items()}
    reference = config["reference_model"]
    comparison = config.get("seed_comparison_model")

    pairs = group_comparison_pairs(config, model_reports)

    def annotate(group, mask):
        """Khoảng theo seed và các cặp so sánh trong nhóm (paired t-test theo user)."""
        spread = {name: seed_spread(values, mask) for name, values in run_scores.items()}
        group["ndcg@10_seed_range"] = {name: value for name, value in spread.items() if value is not None}
        if group["users"] >= 2:
            for left, right in pairs:
                group[f"{left}_vs_{right}"] = compare_in_group(mask, users, user_scores[left], user_scores[right])
        return group

    segments = [annotate({**profile, **group_scores(mask, scores)}, mask)
                for profile, mask in zip(profiles, groups, strict=True)]
    cold_start = cold_start_by_model(users, scores, split, context.train_counts)
    frequencies = np.array([context.train_counts[split[user]["target"]] for user in users])
    for group in cold_start["groups"]:
        upper = np.inf if group["max"] is None else group["max"]
        annotate(group, (frequencies >= group["min"]) & (frequencies <= upper))
    add_holm(pairs, [*cold_start["groups"], *segments])
    paired = {
        name: paired_t_test(values, user_scores[reference])
        for name, values in user_scores.items() if name != reference
    }

    graph = config["hub_exposure"]
    adjacency_path = artifacts_root / graph["adjacency"]
    indegree = graph_indegree(np.load(adjacency_path, allow_pickle=False), n_items)
    check_reference_graph(indegree, graph["reference"])
    hubs = top_hubs(indegree)
    correlations, exposure_counts = {}, {}
    for name, seed in graph["runs"].items():
        rankings = load_rankings(artifacts_root / config["models"][name]["runs"][seed] / "rankings.jsonl")
        if rankings.keys() != split.keys():
            raise ValueError(f"Ranking hub của {name} không khớp user test")
        result, counts = exposure(indegree, rankings)
        correlations[name] = {"seed": seed, **result}
        exposure_counts[name] = counts

    report = {
        "protocol": {"split": "test", "ks": [5, 10], "exclude_seen": False, "users": len(users),
                     "catalog_items": n_items, "inputs_sha256": inputs},
        "models": model_reports,
        "popularity_baseline": {
            "head_catalog_fraction": len(context.head_items) / n_items,
            "train_interaction_head_share": sum(context.train_counts[item] for item in context.head_items)
            / sum(context.train_counts.values()),
            "test_target_head_share": sum(row["target"] in context.head_items for row in split.values()) / len(users),
        },
        "cold_start": cold_start,
        "segmentation": {"method": method, "groups": segments},
        "paired_t_test": {"metric": "ndcg@10", "reference": reference, "comparisons": paired},
        "hub_exposure": {
            "adjacency": graph["adjacency"], "adjacency_sha256": sha256_file(adjacency_path),
            "indegree_sha256": indegree_sha256(indegree), "indegree_sum": int(indegree.sum()), "hubs": len(hubs),
            "hub_catalog_fraction": len(hubs) / n_items,
            "runs": correlations,
            "top_hubs": [{"item_id": int(i + 1), "in_degree": int(indegree[i]),
                          "top10_count": {name: int(values[i]) for name, values in exposure_counts.items()}} for i in hubs],
        },
    }
    if config.get("seed_comparison_model"):
        report["seed_welch_t_test"] = compare_training_seeds(model_reports, config["seed_comparison_model"], reference)
    if config.get("group_comparisons"):
        # Toàn tập cho từng cặp: theo user (điểm trung bình seed) và theo lần train (Welch, khi đủ seed).
        def seed_test(left, right):
            if min(len(model_reports[name]["runs"]) for name in (left, right)) < 2:
                return None
            return compare_training_seeds(model_reports, left, right)

        report["pair_comparisons"] = {
            f"{left}_vs_{right}": {
                "paired_t_test": paired_t_test(user_scores[left], user_scores[right]),
                "seed_welch_t_test": seed_test(left, right),
            }
            for left, right in pairs
        }
    return report, indegree, exposure_counts


def format_p_value(p_value):
    """Cùng cách ghi với báo cáo: ``0,0644`` hoặc ``1,11 × 10⁻⁹⁶``."""
    if p_value >= 1e-3:
        return f"{p_value:.3g}".replace(".", ",")
    mantissa, exponent = f"{p_value:.2e}".split("e")
    superscript = str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mantissa.replace('.', ',')} × 10{superscript}"


def plot_results(output, report, indegree, exposure_counts):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter

    output.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    cold = report["cold_start"]["groups"]
    segments = report["segmentation"]["groups"]
    models = report["models"]
    axes[0].set(xlabel="Tần suất tương tác train của item đích", ylabel="NDCG@10",
                title="Cold-start theo item")
    axes[1].set(xlabel="Phân khúc theo lịch sử train", ylabel="NDCG@10", title="NDCG theo phân khúc")
    cold_labels = [(f"{g['min']}–{g['max']}" if g["max"] is not None else f"> {g['min'] - 1}")
                   + f"\n(n={g['users']:,})".replace(",", ".") for g in cold]
    segment_labels = [f"Nhóm {g['segment']}\n(n={g['users']:,})".replace(",", ".") for g in segments]
    for axis, groups, labels in (
        (axes[0], cold, cold_labels),
        (axes[1], segments, segment_labels),
    ):
        for name, model in models.items():
            if model.get("in_figure", True) is False:
                continue
            axis.plot(range(len(groups)), [g["ndcg@10"][name] for g in groups], marker="o", label=model["label"])
        axis.set_xticks(range(len(groups)), labels)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:.1f}%".replace(".", ",")))
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=.22)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(output / "rq4_ndcg.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, len(exposure_counts), figsize=(10.5, 3.9), layout="constrained", squeeze=False)
    hubs = np.array([item["item_id"] - 1 for item in report["hub_exposure"]["top_hubs"]])
    for axis, (name, values) in zip(axes[0], exposure_counts.items(), strict=True):
        run = report["hub_exposure"]["runs"][name]
        rho = f"{run['spearman']:.3f}".replace(".", ",") if run["spearman"] is not None else "—"
        p_value = f" · p = {format_p_value(run['p_value'])}" if run["p_value"] is not None else ""
        axis.scatter(indegree, np.log10(1 + values), s=7, alpha=.22, color="#24639f", linewidths=0)
        axis.scatter(indegree[hubs], np.log10(1 + values[hubs]), s=22, color="#b74826", label="Hub top-20", zorder=3)
        axis.set(xlabel="Bậc vào đồ thị tham chiếu", ylabel="log₁₀(1 + số lần xuất hiện trong top-10)",
                 title=f"{models[name]['label']} seed {run['seed']}  ·  ρ = {rho}{p_value}")
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
        axis.legend(loc="upper right", frameon=False)
        axis.grid(axis="y", alpha=.22)
    figure.savefig(output / "rpg_hub_exposure.png", dpi=150)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "rq4_analysis.yaml")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data" / "splits")
    parser.add_argument("--artifacts-root", type=Path, default=ROOT, help="Thư mục gốc của ranking và adjacency")
    parser.add_argument("--output", type=Path, required=True, help="Báo cáo JSON")
    parser.add_argument("--figures-dir", type=Path, help="Thư mục biểu đồ")
    args = parser.parse_args(argv)
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        report, indegree, exposure_counts = analyze(
            config, args.processed_dir, args.splits_dir, artifacts_root=args.artifacts_root,
        )
        report["protocol"]["config_sha256"] = sha256_file(args.config)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)
        if args.figures_dir:
            plot_results(args.figures_dir, report, indegree, exposure_counts)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Lỗi: {error}\n")
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    main()
