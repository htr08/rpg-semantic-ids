"""So sánh k-means, phân cụm phân cấp (Ward) và DBSCAN trên embedding sản phẩm (RQ1, T3 tuần 2).

Phụ trách: C. Dùng lại hàm của src/clustering.py; quy ước đầu vào giống file đó (hàng j ứng với item_id j + 1).

Quy trình:
- Chuẩn hóa L2, PCA xuống 50 chiều trên toàn bộ item (cả khi dùng mẫu, để cùng không gian với k-means thử ở T3 tuần 1).
- Phân cụm phân cấp (Ward) và k-means trên cùng mẫu 5.000 item, cùng k ∈ {64, 256, 1024}, vì mọi độ đo phụ thuộc số cụm.
- DBSCAN (cosine) trên toàn bộ item: eps lấy tại điểm gãy của đường k-distance và tại vài phân vị của k-distance để
  thấy độ nhạy; MinPts ∈ {5, 10, 20} (theo quy ước scikit-learn, MinPts tính cả điểm đang xét); chạy trên PCA-50 và PCA-20.
- Silhouette (cosine, tối đa 5.000 điểm) và Davies-Bouldin chỉ tính trên điểm không bị gán nhiễu; tỉ lệ nhiễu ghi riêng.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn import config_context
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors

from src.clustering import (
    DEFAULT_EMBEDDINGS,
    ROOT,
    cluster_size_summary,
    fit_pca,
    l2_normalize,
    load_embeddings,
    run_kmeans,
    sample_indices,
    silhouette_on_sample,
)
from src.semantic_alignment import DEFAULT_IDS, load_semantic_ids

DEFAULT_OUTPUT = ROOT / "reports" / "clustering_hier_dbscan.json"
DEFAULT_MARKDOWN = ROOT / "reports" / "clustering_hier_dbscan.md"
DEFAULT_FIGURE = ROOT / "reports" / "figures" / "dbscan_kdistance.png"
DEFAULT_MAP_FIGURE = ROOT / "reports" / "figures" / "embedding_map_clusters_tokens.png"
NOISE = -1
# Khoảng cách cosine giữa hai bản sao float32 giống hệt có thể lệch ~1e-7 do sai số làm tròn; coi eps dưới ngưỡng này là 0.
EPS_TOLERANCE = 1e-6
# SHA-256 của item_emb_sentence_t5.npy trong gói chia sẻ của nhóm A; chỉ file có checksum này mới được gắn nguồn của gói.
GROUP_A_EMBEDDING_SHA256 = "a2b542bdf8f34b1f6c81695b5cff7f3c3b98d75d06bab51721bd10b54628a836"


def k_distances(matrix, min_samples, metric="cosine"):
    """Khoảng cách tới láng giềng thứ min_samples (tính cả điểm đang xét, như DBSCAN), sắp tăng dần."""
    if not 2 <= min_samples <= matrix.shape[0]:
        raise ValueError(f"min_samples phải trong khoảng 2..{matrix.shape[0]}, nhận được {min_samples}")
    neighbors = NearestNeighbors(n_neighbors=min_samples, metric=metric).fit(matrix)
    # Truy vấn theo khối: một lần gọi cho toàn bộ item cấp phát ~1 GiB (mảng chỉ số 11.000 × 12.101) và gây MemoryError.
    values = [neighbors.kneighbors(matrix[start:start + 1000], return_distance=True)[0][:, min_samples - 1]
              for start in range(0, matrix.shape[0], 1000)]
    return np.sort(np.concatenate(values))


def knee_index(sorted_values):
    """Chỉ số điểm gãy của đường cong tăng dần: điểm xa đường nối hai đầu nhất, sau khi chuẩn hóa hai trục về [0, 1].

    Với đường cong lồi (phẳng rồi dốc dần), điểm gãy là chỗ x - y lớn nhất.
    """
    values = np.asarray(sorted_values, dtype=float)
    if len(values) < 3:
        raise ValueError("cần ít nhất 3 giá trị để tìm điểm gãy")
    span = values[-1] - values[0]
    if span <= 0:
        raise ValueError("đường k-distance phẳng, không có điểm gãy")
    x = np.linspace(0.0, 1.0, len(values))
    y = (values - values[0]) / span
    return int(np.argmax(x - y))


def evaluate_labels(matrix, labels, sample_size=5000, seed=42):
    """Số cụm, tỉ lệ nhiễu, cụm lớn nhất, silhouette (cosine) và Davies-Bouldin trên các điểm không phải nhiễu.

    Davies-Bouldin tính trên mọi điểm không nhiễu; silhouette tính trên mẫu tối đa sample_size điểm không nhiễu nên
    cụm rất nhỏ có thể không vào mẫu. Cả hai là None khi số cụm không nằm trong 2..(số điểm không nhiễu - 1);
    silhouette còn là None khi mẫu chứa dưới 2 cụm.
    Tỉ lệ cụm lớn nhất tính trên toàn bộ điểm, kể cả nhiễu.
    """
    labels = np.asarray(labels)
    keep = labels != NOISE
    kept_labels = labels[keep]
    result = {"noise_ratio": round(float(1.0 - keep.mean()), 6)}
    if kept_labels.size == 0:
        return {**result, "n_clusters": 0, "size_min": None, "size_median": None, "size_max": None, "n_singletons": None,
                "largest_cluster_fraction": 0.0, "silhouette": None, "davies_bouldin": None}
    kept = matrix[keep]
    summary = cluster_size_summary(kept_labels)
    result.update(summary)
    result["largest_cluster_fraction"] = round(summary["size_max"] / len(labels), 6)
    result["silhouette"] = None
    result["davies_bouldin"] = None
    if 2 <= summary["n_clusters"] <= len(kept) - 1:
        indices = sample_indices(len(kept), sample_size, seed)
        try:
            result["silhouette"] = round(silhouette_on_sample(kept, kept_labels, indices), 6)
        except ValueError:  # mẫu rơi vào dưới 2 cụm
            pass
        result["davies_bouldin"] = round(float(davies_bouldin_score(kept, kept_labels)), 6)
    return result


def _pairs(counts):
    """Số cặp không có thứ tự trong từng nhóm kích thước counts."""
    counts = np.asarray(counts, dtype=np.float64)
    return counts * (counts - 1) / 2


def token_alignment(ids, labels):
    """Đối chiếu một phân hoạch với semantic ID, bỏ điểm nhiễu (nhãn -1).

    - ARI giữa nhãn cụm và token đầu (vị trí 0).
    - Số token chung trung bình (cùng mã ở cùng vị trí) của cặp cùng cụm, của cặp khác cụm và của mọi cặp, tính chính xác
      trên mọi cặp: với mỗi vị trí, số cặp cùng mã trong một nhóm kích thước n là n(n - 1)/2.
    Trả về None cho trung bình mà mẫu số bằng 0 (không có cặp cùng cụm hoặc không có cặp khác cụm).
    """
    ids, labels = np.asarray(ids), np.asarray(labels)
    if ids.shape[0] != labels.shape[0]:
        raise ValueError(f"số hàng semantic ID {ids.shape[0]} khác số nhãn {labels.shape[0]}")
    keep = labels != NOISE
    ids, labels = ids[keep], labels[keep]
    n = len(labels)
    if n < 2:
        return {"ari_first_token": None, "shared_within": None, "shared_between": None, "shared_all": None,
                "pairs_within": 0, "pairs_between": 0}
    _, dense = np.unique(labels, return_inverse=True)
    n_positions, n_tokens = ids.shape[1], int(ids.max()) + 1
    positions = np.arange(n_positions)[None, :]
    all_keys = (positions * n_tokens + ids).ravel()
    within_keys = ((dense[:, None] * n_positions + positions) * n_tokens + ids).ravel()
    shared_all = _pairs(np.unique(all_keys, return_counts=True)[1]).sum()
    shared_within = _pairs(np.unique(within_keys, return_counts=True)[1]).sum()
    pairs_all = n * (n - 1) / 2
    pairs_within = _pairs(np.bincount(dense)).sum()
    pairs_between = pairs_all - pairs_within
    return {
        "ari_first_token": float(adjusted_rand_score(ids[:, 0], labels)),
        "shared_within": float(shared_within / pairs_within) if pairs_within else None,
        "shared_between": float((shared_all - shared_within) / pairs_between) if pairs_between else None,
        "shared_all": float(shared_all / pairs_all),
        "pairs_within": int(pairs_within),
        "pairs_between": int(pairs_between),
    }


def run_hierarchical(matrix, k):
    """Phân cụm phân cấp Ward (Euclid) cắt ở k cụm; trả về (nhãn, giây)."""
    if not 2 <= k <= matrix.shape[0]:
        raise ValueError(f"k phải trong khoảng 2..{matrix.shape[0]}, nhận được {k}")
    start = time.perf_counter()
    labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(matrix)
    return labels, time.perf_counter() - start


def run_dbscan(matrix, eps, min_samples, metric="cosine"):
    """DBSCAN; trả về (nhãn với -1 là nhiễu, giây)."""
    start = time.perf_counter()
    # working_memory nhỏ buộc scikit-learn truy vấn láng giềng theo khối ~64 MiB thay vì ~1 GiB mỗi khối.
    with config_context(working_memory=64):
        labels = DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit_predict(matrix)
    return labels, time.perf_counter() - start


def eps_candidates(curve, quantiles):
    """eps tại điểm gãy và tại các phân vị của đường k-distance; trả về danh sách (tên quy tắc, eps).

    eps của điểm gãy là None khi đường k-distance phẳng hoặc có dưới 3 điểm (không xác định được điểm gãy);
    các phân vị vẫn được tính.
    """
    knee = None
    if len(curve) >= 3 and float(curve[-1] - curve[0]) > 0:
        knee = float(curve[knee_index(curve)])
    return [("knee", knee)] + [(f"q{q:.2f}", float(np.quantile(curve, q))) for q in quantiles]


def skip_reason(eps):
    """Lý do không chạy DBSCAN với eps này (None nếu chạy được); scikit-learn yêu cầu eps > 0."""
    if eps is None:
        return "không xác định được điểm gãy: đường k-distance phẳng hoặc có dưới 3 điểm"
    if eps <= EPS_TOLERANCE:
        return "eps xấp xỉ 0: có ít nhất MinPts item trùng embedding"
    return None


def run_comparison(embeddings, n_components=50, ks=(64, 256, 1024), min_samples_list=(5, 10, 20),
                   eps_quantiles=(0.5, 0.75, 0.9), extra_dbscan_dims=(20,), sample_size=5000, n_init=5, seed=42,
                   ids=None, full_dim=False):
    """Chạy toàn bộ so sánh; trả về dict kết quả (có thể ghi JSON) và các đường k-distance (cho hình).

    ids: ma trận semantic ID (n_items, số vị trí), cùng thứ tự hàng với embedding; khi có, mỗi dòng thêm ARI với token đầu
    và số token chung trong/ngoài cụm (token_alignment). full_dim: chạy thêm k-means trên không gian chuẩn hóa L2 gốc
    (trước PCA) cùng mẫu, để đối chiếu với PCA.
    """
    if ids is not None and ids.shape[0] != embeddings.shape[0]:
        raise ValueError(f"số hàng semantic ID {ids.shape[0]} khác số item {embeddings.shape[0]}")
    normalized = l2_normalize(embeddings)
    reduced, variance_kept = fit_pca(normalized, n_components, seed)
    indices = sample_indices(len(normalized), sample_size, seed)
    sample = reduced[indices]
    sample_ids = None if ids is None else ids[indices]

    def aligned(labels, rows_ids):
        return {} if rows_ids is None else {"token_alignment": token_alignment(rows_ids, labels)}

    result = {
        "n_items": int(embeddings.shape[0]),
        "input_dim": int(embeddings.shape[1]),
        "pca_dim": int(n_components),
        "pca_explained_variance_ratio": round(variance_kept, 6),
        "seed": int(seed),
        "sample_size": int(len(indices)),
        "silhouette_metric": "cosine",
        "hierarchical_linkage": "ward",
        "kmeans_n_init": int(n_init),
        "sample_algorithms": [],
        "dbscan": [],
    }
    full_sample = normalized[indices] if full_dim else None
    for k in ks:
        labels, seconds = run_hierarchical(sample, k)
        result["sample_algorithms"].append(
            {"algorithm": "ward", "dim": int(sample.shape[1]), "k": int(k), "seconds": round(seconds, 3),
             **evaluate_labels(sample, labels, sample_size, seed), **aligned(labels, sample_ids)})
        labels, _, seconds = run_kmeans(sample, k, n_init, seed)
        result["sample_algorithms"].append(
            {"algorithm": "kmeans", "dim": int(sample.shape[1]), "k": int(k), "seconds": round(seconds, 3),
             **evaluate_labels(sample, labels, sample_size, seed), **aligned(labels, sample_ids)})
        if full_sample is not None:
            labels, _, seconds = run_kmeans(full_sample, k, n_init, seed)
            result["sample_algorithms"].append(
                {"algorithm": "kmeans", "dim": int(full_sample.shape[1]), "k": int(k), "seconds": round(seconds, 3),
                 **evaluate_labels(full_sample, labels, sample_size, seed), **aligned(labels, sample_ids)})

    curves = {}
    for dim in dict.fromkeys((n_components, *extra_dbscan_dims)):
        matrix = reduced if dim == n_components else fit_pca(normalized, dim, seed)[0]
        for min_samples in min_samples_list:
            curve = k_distances(matrix, min_samples)
            curves[(dim, min_samples)] = curve
            for rule, eps in eps_candidates(curve, eps_quantiles):
                row = {"pca_dim": int(dim), "min_samples": int(min_samples), "eps_rule": rule,
                       "eps": None if eps is None else round(eps, 6)}
                reason = skip_reason(eps)
                if reason is not None:  # bỏ qua riêng cấu hình này, các cấu hình khác vẫn chạy
                    result["dbscan"].append({**row, "skipped": reason})
                    continue
                labels, seconds = run_dbscan(matrix, eps, min_samples)
                result["dbscan"].append({**row, "skipped": None, "seconds": round(seconds, 3),
                                         **evaluate_labels(matrix, labels, sample_size, seed), **aligned(labels, ids)})
    return result, curves


def file_sha256(path):
    """SHA-256 (hex) của file, đọc theo khối."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def _alignment_cells(info):
    if not info:
        return "— | — | — | —"
    return (f"{_fmt(info['ari_first_token'])} | {_fmt(info['shared_within'], 3)} | {_fmt(info['shared_between'], 3)} "
            f"| {_fmt(info['shared_all'], 3)}")


def format_markdown(result):
    """Bảng Markdown từ kết quả run_comparison."""
    lines = [
        "# So sánh phân cụm: Ward, k-means và DBSCAN trên embedding",
        "",
        f"Embedding {result['n_items']} item × {result['input_dim']} chiều, chuẩn hóa L2, PCA {result['pca_dim']} chiều "
        f"(giữ {result['pca_explained_variance_ratio']:.4f} phương sai), seed {result['seed']}. "
        "Silhouette dùng khoảng cách cosine; Davies–Bouldin dùng khoảng cách Euclid. "
        "Sinh bởi `python -m src.clustering_compare`.",
        "",
    ]
    if result.get("embedding_sha256"):
        lines += [f"Nguồn embedding: `{result['embedding_file']}`, SHA-256 `{result['embedding_sha256']}`. "
                  "File không nằm trong repo (`*.npy` bị `.gitignore`).", ""]
        if result["embedding_sha256"] == GROUP_A_EMBEDDING_SHA256:
            lines += [
                "Checksum khớp `item_emb_sentence_t5.npy` trong gói chia sẻ do nhóm A gửi (`share-20261125T050341Z-1-001.zip`). "
                "Theo `README.txt` của gói, file này là embedding từ code gốc `RPG_KDD2025` commit `7dcf95c`, "
                "`sentence-t5-base`, 12101 × 768 float32 trước PCA, hàng i ứng với `item_id` i + 1 (đã đối chiếu với `items.jsonl`). "
                "Repo chưa có script tạo lại file (`scripts/build_semantic_ids.py` mới là khung rỗng) và chưa có liên kết tải cố định; "
                "người tái lập cần nhận gói từ nhóm A, chép file vào đường dẫn mặc định (hoặc truyền `--embeddings`) và đối chiếu SHA-256.",
                "",
            ]
        else:
            lines += ["Checksum không khớp file embedding trong gói của nhóm A nên báo cáo không gắn nguồn của gói cho file này.", ""]
    if result.get("semantic_ids_sha256"):
        lines += [f"Semantic ID: `{result['semantic_ids_file']}`, SHA-256 `{result['semantic_ids_sha256']}` (OPQ 32 × 256 của code gốc; "
                  "theo quy ước hàng i ứng với `item_id` i + 1; thứ tự hàng không kiểm được từ nội dung file).", ""]
    lines += [
        f"## Ward và k-means trên cùng mẫu {result['sample_size']} item",
        "",
        "Cột \"Chiều\" là số chiều của không gian chạy thuật toán (50 = sau PCA, 768 = chuẩn hóa L2 trước PCA); "
        "silhouette và Davies–Bouldin của dòng 768 chiều đo trong không gian 768 chiều nên không so trực tiếp với dòng 50 chiều.",
        "",
    ]
    aligned = any("token_alignment" in r for r in result["sample_algorithms"])
    head = "| Thuật toán | Chiều | k | Silhouette | Davies–Bouldin | Kích thước cụm nhỏ nhất | Cụm đơn lẻ | Giây |"
    rule = "|---|---:|---:|---:|---:|---:|---:|---:|"
    if aligned:
        head += " ARI với token đầu | Token chung: cùng cụm | khác cụm | mọi cặp |"
        rule += "---:|---:|---:|---:|"
    lines += [head, rule]
    for row in result["sample_algorithms"]:
        line = (f"| {row['algorithm']} | {row.get('dim', result['pca_dim'])} | {row['k']} | {_fmt(row['silhouette'])} "
                f"| {_fmt(row['davies_bouldin'])} | {row['size_min']} | {row['n_singletons']} | {row['seconds']:.2f} |")
        if aligned:
            line += " " + _alignment_cells(row.get("token_alignment")) + " |"
        lines.append(line)
    if aligned:
        lines += [
            "",
            "ARI giữa nhãn cụm và token đầu của semantic ID OPQ; \"Token chung\" là số vị trí (trong 32) có cùng mã của cặp item, "
            "trung bình trên mọi cặp cùng cụm, mọi cặp khác cụm và mọi cặp trong mẫu. Mỗi token OPQ mã hóa một không gian con "
            "riêng của vector nên không có lý do để một cụm trên toàn vector trùng với token đầu; mốc so sánh là cột \"mọi cặp\".",
        ]
    lines += [
        "",
        "## DBSCAN (cosine) trên toàn bộ item",
        "",
        "eps `knee` lấy tại điểm gãy của đường k-distance; `qX` là phân vị X của đường đó. "
        "Silhouette và Davies–Bouldin chỉ tính trên điểm không nhiễu (— khi dưới 2 cụm). Silhouette tính trên mẫu tối đa "
        f"{result['sample_size']} điểm không nhiễu nên các cụm rất nhỏ có thể không vào mẫu; giá trị giữa các dòng chỉ so sánh được một cách tương đối.",
        "",
    ]
    ran = [r for r in result["dbscan"] if not r["skipped"]]
    skipped = [r for r in result["dbscan"] if r["skipped"]]
    aligned_db = any("token_alignment" in r for r in ran)
    head = ("| PCA | MinPts | eps (quy tắc) | eps | Số cụm | Tỉ lệ nhiễu | Cụm lớn nhất / mọi item | Silhouette | Davies–Bouldin |")
    rule = "|---:|---:|---|---:|---:|---:|---:|---:|---:|"
    if aligned_db:
        head += " ARI với token đầu | Token chung: cùng cụm | khác cụm | mọi cặp |"
        rule += "---:|---:|---:|---:|"
    lines += [head, rule]
    for row in ran:
        line = (f"| {row['pca_dim']} | {row['min_samples']} | {row['eps_rule']} | {row['eps']:.4f} | {row['n_clusters']} "
                f"| {row['noise_ratio']:.4f} | {row['largest_cluster_fraction']:.4f} "
                f"| {_fmt(row['silhouette'])} | {_fmt(row['davies_bouldin'])} |")
        if aligned_db:
            line += " " + _alignment_cells(row.get("token_alignment")) + " |"
        lines.append(line)
    if aligned_db:
        lines += ["", "Cột ARI và token chung của DBSCAN bỏ điểm nhiễu; \"mọi cặp\" tính trên các điểm không nhiễu."]
    knee_rows = [r for r in ran if r["eps_rule"] == "knee"]
    useful = [r for r in ran if r["n_clusters"] >= 2 and r["largest_cluster_fraction"] < 0.5]
    lines += ["", "## Tóm tắt DBSCAN", ""]
    if knee_rows:
        lines.append(
            f"- Tại eps ở điểm gãy ({len(knee_rows)} cấu hình): số cụm {min(r['n_clusters'] for r in knee_rows)}–"
            f"{max(r['n_clusters'] for r in knee_rows)}, cụm lớn nhất chiếm "
            f"{min(r['largest_cluster_fraction'] for r in knee_rows):.1%}–{max(r['largest_cluster_fraction'] for r in knee_rows):.1%} "
            f"số item, nhiễu {min(r['noise_ratio'] for r in knee_rows):.1%}–{max(r['noise_ratio'] for r in knee_rows):.1%}.")
    else:
        lines.append("- Không cấu hình nào có eps ở điểm gãy chạy được.")
    lines.append(f"- Số cấu hình có ít nhất 2 cụm và cụm lớn nhất dưới 50% số item: {len(useful)} / {len(ran)} cấu hình đã chạy.")
    if skipped:
        lines += ["", "Cấu hình bị bỏ qua (không chạy DBSCAN):", ""]
        lines += [f"- PCA {r['pca_dim']}, MinPts {r['min_samples']}, eps `{r['eps_rule']}`: {r['skipped']}." for r in skipped]
    lines.append("")
    return "\n".join(lines)


def plot_kdistance(curves, rows, path, dim=50):
    """Vẽ đường k-distance (đã sắp tăng dần) cho mọi MinPts ở PCA `dim` chiều, đánh dấu eps tại điểm gãy."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4.5))
    for (curve_dim, min_samples), curve in sorted(curves.items()):
        if curve_dim != dim:
            continue
        line, = axis.plot(np.arange(len(curve)), curve, label=f"MinPts = {min_samples}")
        knee = next(r for r in rows if r["pca_dim"] == dim and r["min_samples"] == min_samples and r["eps_rule"] == "knee")
        if knee["eps"] is not None:  # đường phẳng: không có điểm gãy để đánh dấu
            axis.scatter([knee_index(curve)], [knee["eps"]], color=line.get_color(), zorder=3)
    axis.set_xlabel("Item (sắp theo k-distance tăng dần)")
    axis.set_ylabel("Khoảng cách cosine tới điểm thứ MinPts (tính cả chính nó)")
    axis.set_title(f"Đường k-distance, PCA {dim} chiều (chấm: điểm gãy)")
    axis.legend()
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


# Okabe-Ito (an toàn với mù màu); nhóm thứ 9 trở đi gộp vào "khác" màu xám, không sinh thêm màu.
MAP_COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000")
MAP_OTHER = "#B8B8B8"


def plot_embedding_map(points, cluster_labels, first_token, path, k, top=len(MAP_COLORS), variance=None, pca_dim=50):
    """Bản đồ PCA 2 chiều của mọi item, hai panel: tô theo cụm k-means và theo token đầu của semantic ID.

    Mỗi panel chỉ tô màu `top` nhóm lớn nhất (tối đa len(MAP_COLORS)), các nhóm còn lại màu xám vẽ trước để không che
    điểm màu; màu gán theo thứ tự kích thước giảm dần.
    """
    top = min(top, len(MAP_COLORS))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
    panels = ((cluster_labels, f"Cụm k-means (k = {k}, PCA {pca_dim} chiều)"), (first_token, "Token đầu của semantic ID OPQ"))
    for axis, (labels, title) in zip(axes, panels):
        values, counts = np.unique(labels, return_counts=True)
        order = values[np.argsort(-counts, kind="stable")]
        rank_of = {value: rank for rank, value in enumerate(order[:top])}
        ranks = np.array([rank_of.get(value, -1) for value in labels])
        gray = ranks < 0
        axis.scatter(points[gray, 0], points[gray, 1], c=MAP_OTHER, s=3, linewidths=0, alpha=0.8)
        axis.scatter(points[~gray, 0], points[~gray, 1], c=[MAP_COLORS[r] for r in ranks[~gray]], s=3, linewidths=0, alpha=0.9)
        share = counts[np.argsort(-counts, kind="stable")][:top].sum() / len(labels)
        axis.set_title(f"{title}\n{top} nhóm lớn nhất tô màu ({share:.0%} item), còn lại xám", fontsize=10)
        axis.set_xlabel("PC1" if variance is None else f"PC1 ({variance[0]:.1%} phương sai)")
    axes[0].set_ylabel("PC2" if variance is None else f"PC2 ({variance[1]:.1%} phương sai)")
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description="So sánh Ward, k-means và DBSCAN trên embedding sản phẩm (T3 tuần 2).")
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--components", type=int, default=50)
    parser.add_argument("--ks", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--min-samples", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--extra-dbscan-dims", type=int, nargs="*", default=[20], help="số chiều PCA khác để chạy thêm DBSCAN")
    parser.add_argument("--sample-size", type=int, default=5000)
    parser.add_argument("--n-init", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--figure", type=lambda value: Path(value) if value else None, default=DEFAULT_FIGURE, help="đặt rỗng ('') để bỏ qua hình")
    parser.add_argument("--semantic-ids", type=Path, default=None,
                        help="semantic ID (n_items, số vị trí) để đối chiếu cụm với token; mặc định dùng semantic_ids.npy "
                             "khi --embeddings là file mặc định và semantic_ids.npy tồn tại, không thì bỏ qua phần này")
    parser.add_argument("--map-figure", type=lambda value: Path(value) if value else None, default=DEFAULT_MAP_FIGURE,
                        help="hình PCA 2 chiều tô theo cụm và token đầu (cần semantic ID); đặt rỗng để bỏ qua")
    parser.add_argument("--full-dim", action=argparse.BooleanOptionalAction, default=True,
                        help="chạy thêm k-means trên không gian 768 chiều (trước PCA) cùng mẫu")
    args = parser.parse_args(argv)
    try:
        embeddings = load_embeddings(args.embeddings)
        checksum = file_sha256(args.embeddings)
        ids_path = args.semantic_ids
        if ids_path is None and args.embeddings.resolve() == DEFAULT_EMBEDDINGS.resolve() and DEFAULT_IDS.exists():
            ids_path = DEFAULT_IDS
        if ids_path is None:
            print("Note: không có semantic ID (truyền --semantic-ids); bỏ cột đối chiếu token và hình bản đồ.", file=sys.stderr)
        ids = None if ids_path is None else load_semantic_ids(ids_path, embeddings.shape[0])
        result, curves = run_comparison(embeddings, args.components, tuple(args.ks), tuple(args.min_samples),
                                        extra_dbscan_dims=tuple(args.extra_dbscan_dims), sample_size=args.sample_size,
                                        n_init=args.n_init, seed=args.seed, ids=ids, full_dim=args.full_dim)
        if ids is not None:
            result["semantic_ids_file"] = ids_path.name
            result["semantic_ids_sha256"] = file_sha256(ids_path)
        resolved = args.embeddings.resolve()
        result["embedding_file"] = resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else resolved.name
        result["embedding_sha256"] = checksum
        if args.figure is not None:
            plot_kdistance(curves, result["dbscan"], args.figure, dim=args.components)
        if ids is not None and args.map_figure is not None:
            normalized = l2_normalize(embeddings)
            map_k = min(64, len(embeddings))
            labels, _, _ = run_kmeans(fit_pca(normalized, args.components, args.seed)[0], map_k, args.n_init, args.seed)
            pca2 = PCA(n_components=2, random_state=args.seed).fit(normalized)
            plot_embedding_map(pca2.transform(normalized), labels, ids[:, 0], args.map_figure, map_k,
                               variance=pca2.explained_variance_ratio_, pca_dim=args.components)
    except (OSError, ValueError, ImportError, MemoryError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    for path, text in ((args.output, json.dumps(result, ensure_ascii=False, indent=2) + "\n"),
                       (args.markdown, format_markdown(result))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    # Chỉ in đường dẫn: bảng mã cp1252 của console Windows không in được tiếng Việt (UnicodeEncodeError).
    print(f"wrote {args.output} {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
