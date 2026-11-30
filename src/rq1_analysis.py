"""Phân tích thêm cho RQ1: hình phân tán độ đo cụm ↔ NDCG@10, kiểm tra theo tầng (vì sao RQ thua), ID va chạm, hình 2D.

Bốn phần, đều chạy trên CPU, không train:

- ``scatter``: từ ``reports/rq1/rq1_cluster_summary.csv`` và ``reports/rq1/rq1_runs.csv`` vẽ NDCG@10 (trung bình ± độ
  lệch chuẩn qua các seed) theo từng độ đo cụm, kèm Spearman và p hoán vị chính xác. Chỉ để mô tả: với 4 biến thể, p
  hai phía nhỏ nhất có thể là 2/24 ≈ 0,083. Không cần dữ liệu nào khác.
- ``levels``: theo từng vị trí mã j của mỗi biến thể: entropy codebook, AMI với danh mục lá, mức phụ thuộc vào các vị
  trí trước (AMI với vị trí j − 1, với vị trí 0 và với tổ hợp mọi mã 0..j − 1), và độ thuần láng giềng @k khi chỉ dùng
  L mã đầu. Câu hỏi: mã RQ tầng sau có phụ thuộc tầng trước và có mang thông tin danh mục không. Các số này chỉ mô tả,
  không chứng minh nguyên nhân RQ thua.
- ``collisions``: các nhóm item trùng nguyên ID, kèm tên, thương hiệu, danh mục, độ dài mô tả, cosine embedding với
  item đầu nhóm và các trường văn bản khác nhau trong nhóm, để tìm nguyên nhân.
- ``project``: hình 2D tô màu theo danh mục lá và theo mã ở vị trí đầu của từng biến thể. PCA chạy trên embedding gốc
  768 chiều chưa whiten (PC1–2, chưa xoay); UMAP (nếu cài ``umap-learn``) chạy trên embedding PCA 128 chiều có whiten.
  Hai hình chỉ để minh họa, không dùng để so chất lượng gom cụm giữa các biến thể.

Quy ước như ``src/cluster_metrics.py``: mảng ID (N, 32), hàng i ↔ item_id i + 1. Dòng lệnh::

    python -m src.rq1_analysis scatter --cluster-csv reports/rq1/rq1_cluster_summary.csv \\
        --runs-csv reports/rq1/rq1_runs.csv --out-dir reports/rq1/figures
    python -m src.rq1_analysis all --processed-dir <cache>/processed --items <items.jsonl> \\
        --ids opq=opq.npy pq=pq.npy rq=rq.npy random=random.npy --out-dir <thư mục>
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

from src import cluster_metrics as M

VARIANT_ORDER = ("opq", "pq", "rq", "random")
VARIANT_NAME = {"opq": "OPQ", "pq": "PQ", "rq": "RQ", "random": "Ngẫu nhiên"}
SCATTER_METRICS = (
    ("leaf_ami_pos_mean", "AMI danh mục lá"),
    ("leaf_neighbor_purity@10", "Độ thuần láng giềng @10, danh mục lá"),
    ("brand_neighbor_purity@10", "Độ thuần láng giềng @10, thương hiệu"),
)
PREFIX_LENGTHS = (1, 2, 4, 8, 16, 32)


def _utf8_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError, OSError):
        pass


def _read_csv(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["empty"])
        writer.writeheader()
        writer.writerows(rows)


# --- 1. Hình phân tán độ đo cụm ↔ NDCG@10 ---

def _ranks(values: Sequence[float]) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(np.asarray(values, dtype=float))


def spearman_exact(x: Sequence[float], y: Sequence[float], max_n: int = 8) -> tuple[float, float]:
    """(ρ Spearman, p hai phía bằng hoán vị chính xác) cho n nhỏ.

    p = tỉ lệ hoán vị của ``y`` có |ρ| ≥ |ρ quan sát|. Với n = 4 chỉ có 24 hoán vị: ρ = 0,8 cho p = 8/24 ≈ 0,33 và
    p nhỏ nhất có thể là 2/24 ≈ 0,083 (xấp xỉ t của ``scipy.stats.spearmanr`` cho 0,20, quá lạc quan với n này).
    Báo lỗi khi n < 3 hoặc n > ``max_n`` (n! hoán vị).
    """
    rx, ry = _ranks(x), _ranks(y)
    n = len(rx)
    if n != len(ry) or n < 3:
        raise ValueError(f"cần cùng độ dài và ít nhất 3 điểm, nhận {len(rx)} và {len(ry)}")
    if n > max_n:
        raise ValueError(f"n = {n} > {max_n}: quá nhiều hoán vị để tính chính xác")

    def rho(a, b):
        a, b = a - a.mean(), b - b.mean()
        den = math.sqrt(float((a * a).sum() * (b * b).sum()))
        return float((a * b).sum() / den) if den else float("nan")

    observed = rho(rx, ry)
    perms = list(itertools.permutations(ry))
    hits = sum(abs(rho(rx, np.array(p))) >= abs(observed) - 1e-12 for p in perms)
    return observed, hits / len(perms)


def scatter_table(cluster_rows: list[dict], run_rows: list[dict],
                  metrics: Sequence[tuple[str, str]] = SCATTER_METRICS) -> tuple[list[dict], dict]:
    """Ghép độ đo cụm với NDCG@10 theo biến thể. Trả về (bảng, {độ đo: {"rho", "p", "n"}}).

    Bảng: một dòng mỗi biến thể có cả hai loại số, gồm ndcg_mean, ndcg_std (ddof = 1), n_seed, platform (nếu
    ``run_rows`` có cột này), n_visited_mean (nếu có cột ``n_visited_items``) và các cột độ đo. Báo lỗi nếu một cặp
    (variant, seed) xuất hiện hai lần, hoặc số seed giữa các biến thể khác nhau hay nhỏ hơn 2.
    """
    by_variant, seen = defaultdict(list), set()
    for r in run_rows:
        key = (r["variant"], str(r.get("seed", "")))
        if key in seen:
            raise ValueError(f"(variant, seed) = {key} xuất hiện hơn một lần trong file run")
        seen.add(key)
        by_variant[r["variant"]].append(r)
    cluster = {r["variant"]: r for r in cluster_rows}
    order = [x for x in VARIANT_ORDER if x in cluster and x in by_variant] + \
        sorted(set(cluster) & set(by_variant) - set(VARIANT_ORDER))
    n_seeds = {v: len(by_variant[v]) for v in order}
    if len(set(n_seeds.values())) > 1 or min(n_seeds.values(), default=0) < 2:
        raise ValueError(f"số seed mỗi biến thể phải bằng nhau và ≥ 2, nhận {n_seeds}")
    table = []
    for v in order:
        runs = by_variant[v]
        vals = np.array([float(r["test_ndcg10"]) for r in runs])
        row = {"variant": v, "ndcg_mean": float(vals.mean()), "ndcg_std": float(vals.std(ddof=1)),
               "n_seed": len(vals), "platform": "/".join(sorted({r.get("platform") or "" for r in runs})).strip("/")}
        if all(r.get("n_visited_items") not in (None, "") for r in runs):
            row["n_visited_mean"] = float(np.mean([float(r["n_visited_items"]) for r in runs]))
        for col, _ in metrics:
            row[col] = float(cluster[v][col])
        table.append(row)
    stats = {}
    for col, _ in metrics:
        if len(table) >= 3:
            r_, p_ = spearman_exact([r[col] for r in table], [r["ndcg_mean"] for r in table])
        else:
            r_, p_ = float("nan"), float("nan")
        stats[col] = {"rho": r_, "p": p_, "n": len(table)}
    return table, stats


def _same_ranking(table: list[dict], metrics: Sequence[tuple[str, str]]) -> bool:
    orders = {tuple(np.argsort([-r[col] for r in table], kind="stable")) for col, _ in metrics}
    return len(orders) == 1


def plot_scatter(table: list[dict], stats: dict, out_png: Path,
                 metrics: Sequence[tuple[str, str]] = SCATTER_METRICS) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (col, label) in zip(axes, metrics):
        for r in table:
            ax.errorbar(r[col], r["ndcg_mean"], yerr=r["ndcg_std"], fmt="o", capsize=3, color="#5F5E5A", ms=6)
            ax.annotate(VARIANT_NAME.get(r["variant"], r["variant"]), (r[col], r["ndcg_mean"]),
                        textcoords="offset points", xytext=(6, 4), fontsize=9)
        ax.margins(x=0.15, y=0.12)
        ax.set_xlabel(label, fontsize=9)
        s = stats[col]
        ax.set_title(f"Spearman ρ = {s['rho']:+.2f}, p = {s['p']:.2f} (hoán vị chính xác, n = {s['n']})", fontsize=9)
        ax.grid(alpha=0.3)
    n_seed = table[0]["n_seed"] if table else 0
    axes[0].set_ylabel(f"NDCG@10 test (trung bình ± độ lệch chuẩn, {n_seed} seed)", fontsize=9)
    fig.suptitle(f"NDCG@10 theo độ đo cụm (n = {len(table)} biến thể, chỉ mô tả)", fontsize=11)
    notes = []
    if table and _same_ranking(table, metrics):
        notes.append("Ba độ đo xếp các biến thể cùng một thứ tự nên ba hệ số là một bằng chứng, không phải ba.")
    platforms = defaultdict(list)
    for r in table:
        platforms[r.get("platform") or "?"].append(VARIANT_NAME.get(r["variant"], r["variant"]))
    if len(platforms) > 1:
        notes.append("Nền tảng train: " + "; ".join(f"{', '.join(v)}: {k}" for k, v in sorted(platforms.items())) + ".")
    if notes:
        fig.text(0.01, 0.01, " ".join(notes), fontsize=8, color="#5F5E5A", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.06 if notes else 0, 1, 1))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


# --- 2. Kiểm tra theo tầng ---

def position_dependence(ids) -> np.ndarray:
    """AMI giữa mã ở vị trí j − 1 và j, j = 1..m − 1 (phần tử 0 là NaN). Cao = vị trí sau phụ thuộc vị trí trước."""
    arr = np.asarray(ids)
    out = np.full(arr.shape[1], np.nan)
    for j in range(1, arr.shape[1]):
        out[j] = M.ami(arr[:, j - 1].astype(str), arr[:, j])
    return out


def prefix_dependence(ids) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(AMI với vị trí 0, AMI với tổ hợp mã 0..j − 1, số tổ hợp khác nhau) theo vị trí j; phần tử 0 là NaN.

    Mã RQ tầng j được tính từ phần dư sau mọi tầng trước, nên phụ thuộc cả tiền tố chứ không chỉ vị trí liền trước.
    AMI đã trừ mức may rủi, nên khi tiền tố gần như riêng cho từng item (số tổ hợp ≈ số item) thì AMI về 0 với mọi
    loại ID: cột số tổ hợp cho biết từ vị trí nào con số không còn đọc được.
    """
    arr = np.asarray(ids)
    m = arr.shape[1]
    first, prefix, groups = np.full(m, np.nan), np.full(m, np.nan), np.full(m, np.nan)
    for j in range(1, m):
        first[j] = M.ami(arr[:, 0].astype(str), arr[:, j])
        _, inverse = np.unique(arr[:, :j], axis=0, return_inverse=True)
        inverse = inverse.ravel()
        groups[j] = int(inverse.max()) + 1
        prefix[j] = M.ami(inverse.astype(str), arr[:, j])
    return first, prefix, groups


def level_diagnostics(ids_by_variant: dict, labels: Sequence, codebook_size: int = M.CODEBOOK_SIZE,
                      k: int = M.K_NEIGHBORS, prefix_lengths: Sequence[int] = PREFIX_LENGTHS,
                      seed: int = 0) -> tuple[list[dict], list[dict]]:
    """(theo vị trí, theo số mã đầu) cho mỗi biến thể.

    Theo vị trí: entropy codebook chuẩn hóa, AMI với ``labels``, AMI với vị trí liền trước, với vị trí 0, với tổ hợp
    mọi mã trước (kèm số tổ hợp, xem ``prefix_dependence``).
    Theo số mã đầu L: độ thuần láng giềng @k khi chỉ dùng L mã đầu (bỏ qua L lớn hơn số vị trí).
    """
    per_pos, per_prefix = [], []
    chance = M.chance_neighbor_purity(labels)
    for name, ids in ids_by_variant.items():
        arr = np.asarray(ids)
        entropy = M.codebook_entropy(arr, codebook_size)
        dep = position_dependence(arr)
        first, prefix, groups = prefix_dependence(arr)
        for j in range(arr.shape[1]):
            per_pos.append({"variant": name, "position": j, "entropy": float(entropy[j]),
                            "label_ami": M.ami(labels, arr[:, j]), "ami_with_previous": float(dep[j]),
                            "ami_with_first": float(first[j]), "ami_with_prefix": float(prefix[j]),
                            "n_prefix_groups": "" if j == 0 else int(groups[j])})
        for length in prefix_lengths:
            if length > arr.shape[1]:
                continue
            nb = M.nearest_by_shared_codes(arr[:, :length], k=k, seed=seed)
            per_prefix.append({"variant": name, "n_codes": length,
                               "neighbor_purity": M.neighbor_purity(nb, labels), "chance": chance})
    return per_pos, per_prefix


def plot_levels(per_pos: list[dict], per_prefix: list[dict], out_png: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"opq": "#888780", "pq": "#5F5E5A", "rq": "#185FA5", "random": "#B4B2A9"}
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    panels = [("entropy", "Entropy codebook (chuẩn hóa)"), ("label_ami", "AMI với danh mục lá"),
              ("ami_with_previous", "AMI với vị trí liền trước (liền), với vị trí 0 (đứt)")]
    variants = list(dict.fromkeys(r["variant"] for r in per_pos))
    for ax, (col, title) in zip(axes, panels):
        for v in variants:
            rows = [r for r in per_pos if r["variant"] == v]
            ax.plot([r["position"] for r in rows], [r[col] for r in rows], marker=".", lw=1.5 if v == "rq" else 1,
                    color=colors.get(v), label=VARIANT_NAME.get(v, v))
            if col == "ami_with_previous" and all("ami_with_first" in r for r in rows):
                ax.plot([r["position"] for r in rows], [r["ami_with_first"] for r in rows], ls="--",
                        lw=1.5 if v == "rq" else 1, color=colors.get(v))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Vị trí mã (0–31)", fontsize=9)
        ax.grid(alpha=0.3)
    ax = axes[3]
    for v in variants:
        rows = [r for r in per_prefix if r["variant"] == v]
        ax.plot([r["n_codes"] for r in rows], [r["neighbor_purity"] for r in rows], marker="o",
                color=colors.get(v), lw=1.5 if v == "rq" else 1, label=VARIANT_NAME.get(v, v))
    if per_prefix:
        ax.axhline(per_prefix[0]["chance"], color="#B4B2A9", ls="--", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_title("Độ thuần láng giềng @10 khi dùng L mã đầu", fontsize=10)
    ax.set_xlabel("Số mã đầu L", fontsize=9)
    ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


# --- 3. ID va chạm ---

def load_items(items_path) -> list[dict]:
    rows = []
    with open(items_path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    if [int(r["item_id"]) for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("items.jsonl phải có item_id liên tục 1..N theo thứ tự tăng dần")
    return rows


def _text(value) -> str:
    if isinstance(value, (list, tuple)):
        return " ".join(_text(v) for v in value)
    return "" if value is None else str(value).strip()


def _cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / den) if den else float("nan")


def _differing_fields(metas: list[dict]) -> str:
    """Các trường metadata có giá trị văn bản khác nhau giữa các item trong nhóm, ngăn bởi ``;``."""
    keys = sorted({k for m in metas for k in m})
    return ";".join(k for k in keys if len({_text(m.get(k)) for m in metas}) > 1)


def collision_groups(ids_by_variant: dict, items: list[dict], emb=None) -> list[dict]:
    """Một dòng mỗi item nằm trong nhóm trùng nguyên ID, kèm thông tin để tìm nguyên nhân.

    ``same_embedding`` = mọi item trong nhóm có embedding (trước PCA) giống hệt nhau; ``cosine_to_first`` = cosine
    embedding với item đầu nhóm; cả hai để trống khi không có ``emb``. ``same_title`` tương tự cho tiêu đề;
    ``differing_fields`` = các trường metadata khác nhau trong nhóm.
    """
    out = []
    for name, ids in ids_by_variant.items():
        arr = np.asarray(ids)
        if arr.shape[0] != len(items):
            raise ValueError(f"{name}: {arr.shape[0]} hàng ID nhưng items.jsonl có {len(items)} item")
        _, inverse, counts = np.unique(arr, axis=0, return_inverse=True, return_counts=True)
        inverse = inverse.ravel()
        group_no = 0
        for g in np.flatnonzero(counts > 1):
            members = np.flatnonzero(inverse == g)
            group_no += 1
            metas = [items[i].get("metadata") or {} for i in members]
            titles = [_text(m.get("title")) for m in metas]
            diff = _differing_fields(metas)
            same_emb = "" if emb is None else all(np.array_equal(emb[members[0]], emb[i]) for i in members[1:])
            for i in members:
                meta = items[i].get("metadata") or {}
                paths = [p for p in (meta.get("categories") or []) if isinstance(p, (list, tuple)) and p]
                leaf, _ = M.category_labels(paths)
                out.append({"variant": name, "group": group_no, "item_id": i + 1, "asin": items[i].get("asin", ""),
                            "title": _text(meta.get("title"))[:120], "brand": _text(meta.get("brand")),
                            "leaf": leaf or "", "description_chars": len(_text(meta.get("description"))),
                            "metadata_missing": bool(items[i].get("metadata_missing", False)),
                            "same_title": len(set(titles)) == 1, "same_embedding": same_emb,
                            "cosine_to_first": "" if emb is None else round(_cosine(emb[members[0]], emb[i]), 6),
                            "differing_fields": diff})
    return out


def collision_counts(rows: list[dict], variants: Sequence[str]) -> dict:
    """Số item nằm trong nhóm va chạm, theo biến thể (0 cho biến thể không có dòng nào)."""
    counts = Counter(r["variant"] for r in rows)
    return {v: counts.get(v, 0) for v in variants}


# --- 4. Hình 2D ---

def top_categories(values: Sequence, n: int) -> list:
    """n giá trị thường gặp nhất (bỏ None), thứ tự giảm dần theo tần suất, hòa thì theo giá trị."""
    counts = Counter(v for v in values if v is not None)
    return [v for v, _ in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))[:n]]


def pca_2d(x) -> tuple[np.ndarray, np.ndarray]:
    """(tọa độ trên hai thành phần chính đầu của ``x``, tỉ lệ phương sai của PC1 và PC2)."""
    x = np.asarray(x, dtype=np.float32)
    centered = x - x.mean(0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    var = s.astype(np.float64) ** 2
    return centered @ vt[:2].T, var[:2] / var.sum()


def project_2d(x, method: str = "pca", seed: int = 0) -> np.ndarray:
    """Tọa độ 2D. ``pca``: hai thành phần chính đầu của ``x``; ``umap``: UMAP (cần umap-learn)."""
    if method == "pca":
        return pca_2d(x)[0]
    x = np.asarray(x, dtype=np.float32)
    if method == "umap":
        import umap  # noqa: PLC0415  (chỉ cần khi vẽ UMAP)
        return umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=seed).fit_transform(x)
    raise ValueError(f"method phải là 'pca' hoặc 'umap', nhận {method!r}")


def plot_projection(coords: np.ndarray, leaf: Sequence, first_codes: dict, out_png: Path, title: str,
                    n_top: int = 8, caption: str = "") -> Path:
    """Panel 1 tô theo danh mục lá (bảng màu tab10); mỗi panel sau tô theo mã đầu của một biến thể (bảng màu Dark2,
    ``n_top`` mã dùng nhiều nhất xếp theo tần suất, còn lại xám). Màu chỉ có nghĩa trong từng panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("Danh mục lá", list(leaf), False)] + [(f"Mã đầu của {VARIANT_NAME.get(v, v)}", list(c), True)
                                                     for v, c in first_codes.items()]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.6))
    for ax, (name, values, is_code) in zip(np.atleast_1d(axes), panels):
        cmap = plt.get_cmap("Dark2" if is_code else "tab10")
        top = top_categories(values, n_top)
        rank = {v: i for i, v in enumerate(top)}
        other = np.array([v not in rank for v in values])
        ax.scatter(coords[other, 0], coords[other, 1], s=2, color="#D3D1C7", alpha=0.5, linewidths=0)
        for v in top:
            mask = np.array([u == v for u in values])
            ax.scatter(coords[mask, 0], coords[mask, 1], s=3, color=cmap(rank[v] % cmap.N), alpha=0.8, linewidths=0,
                       label=f"mã {v}" if is_code else str(v)[:22])
        n_all = len(set(values) - {None})
        what = f"{len(top)}/{n_all} mã dùng nhiều nhất" if is_code else f"{len(top)} danh mục lớn nhất"
        ax.set_title(f"{name} ({what}, còn lại xám)", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(fontsize=6, markerscale=3, frameon=False, loc="lower left")
    fig.suptitle(title, fontsize=11)
    if caption:
        fig.text(0.01, 0.01, caption, fontsize=8, color="#5F5E5A", ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.07 if caption else 0, 1, 1))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


# --- CLI ---

def _parse_ids(specs: Sequence[str]) -> dict:
    out = {}
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"--ids cần dạng tên=đường_dẫn.npy, nhận {spec!r}")
        name, path = spec.split("=", 1)
        out[name] = np.load(path)
    return out


def run_scatter(cluster_csv, runs_csv, out_dir: Path) -> dict:
    table, stats = scatter_table(_read_csv(cluster_csv), _read_csv(runs_csv))
    _write_csv(out_dir / "rq1_scatter_table.csv", table)
    png = plot_scatter(table, stats, out_dir / "rq1_scatter_cluster_ndcg.png")
    print(f"Đã ghi {png}; Spearman (n = {len(table)}, chỉ mô tả): "
          + ", ".join(f"{k} ρ = {s['rho']:+.2f}, p = {s['p']:.3f}" for k, s in stats.items()))
    for r in table:
        extra = f", đồ thị thăm trung bình {r['n_visited_mean']:.0f} item" if "n_visited_mean" in r else ""
        print(f"  {r['variant']}: {r['n_seed']} seed, nền tảng {r['platform'] or '?'}{extra}")
    return stats


def main(argv: Sequence[str] | None = None) -> int:
    _utf8_stdout()
    parser = argparse.ArgumentParser(prog="python -m src.rq1_analysis", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_sc = sub.add_parser("scatter", help="hình phân tán độ đo cụm ↔ NDCG@10 (chỉ cần 2 file CSV)")
    p_all = sub.add_parser("all", help="cả bốn phần (cần cache code gốc, items.jsonl và các file ID .npy)")
    for p in (p_sc, p_all):
        p.add_argument("--cluster-csv", default="reports/rq1/rq1_cluster_summary.csv")
        p.add_argument("--runs-csv", default="reports/rq1/rq1_runs.csv")
        p.add_argument("--out-dir", required=True)
    p_all.add_argument("--processed-dir", required=True, help="<cache>/AmazonReviews2014/Beauty/processed")
    p_all.add_argument("--items", required=True, help="items.jsonl của pipeline B")
    p_all.add_argument("--ids", nargs="+", required=True, metavar="TÊN=FILE.npy")
    p_all.add_argument("--emb-name", default="sentence-t5-base")
    p_all.add_argument("--emb-dim", type=int, default=768)
    p_all.add_argument("--k", type=int, default=M.K_NEIGHBORS)
    p_all.add_argument("--seed", type=int, default=0)
    p_all.add_argument("--no-umap", action="store_true", help="bỏ hình UMAP (không cần umap-learn)")
    args = parser.parse_args(argv)
    out = Path(args.out_dir)

    run_scatter(args.cluster_csv, args.runs_csv, out)
    if args.cmd == "scatter":
        return 0

    from src.tokenizer import load_embeddings, pca_whiten

    ids = _parse_ids(args.ids)
    items = load_items(args.items)
    labels, _ = M.load_item_labels(args.items)
    leaf = labels["leaf"]

    semantic = {k: v for k, v in ids.items() if k != "random"}
    per_pos, per_prefix = level_diagnostics(ids, leaf, k=args.k, seed=args.seed)
    _write_csv(out / "rq1_levels_per_position.csv", per_pos)
    _write_csv(out / "rq1_levels_prefix.csv", per_prefix)
    print(f"Đã ghi {plot_levels(per_pos, per_prefix, out / 'rq1_levels.png')}")
    for v in ids:
        rows_v = [r for r in per_pos if r["variant"] == v]
        dep = [r["ami_with_previous"] for r in rows_v if r["position"] >= 10]
        amis = np.array([r["label_ami"] for r in rows_v])
        pos = np.clip(amis, 0, None)  # AMI âm (dưới mức may rủi) tính là 0 khi chia tỉ lệ
        share = float(pos[:3].sum() / pos.sum()) if pos.sum() > 0 else float("nan")
        print(f"  {v}: AMI với vị trí liền trước, trung bình vị trí 10–31 {np.mean(dep):.4f}; AMI danh mục lá vị trí 0 "
              f"{amis[0]:.4f}, trung bình vị trí 8–31 {amis[8:].mean():.4f}, 3 vị trí đầu chiếm {share:.0%} tổng AMI")

    proc = Path(args.processed_dir)
    emb = load_embeddings(proc, args.emb_name, args.emb_dim)
    rows = collision_groups(ids, items, emb)
    _write_csv(out / "rq1_collisions.csv", rows)
    counts = collision_counts(rows, list(ids))
    print(f"Đã ghi {out / 'rq1_collisions.csv'}: số item va chạm " + ", ".join(f"{v} {n}" for v, n in counts.items()))
    for r in rows:
        if r["cosine_to_first"] != "" and r["cosine_to_first"] < 1.0 - 1e-6:
            print(f"  {r['variant']} nhóm {r['group']}: item {r['item_id']} cosine {r['cosine_to_first']:.6f}, "
                  f"trường khác nhau: {r['differing_fields'] or '(không)'}")

    x = pca_whiten(emb)
    first = {v: np.asarray(a)[:, 0] for v, a in semantic.items()}
    methods = ["pca"] if args.no_umap else ["pca", "umap"]
    for method in methods:
        try:
            if method == "pca":
                # PCA trên embedding gốc 768 chiều (chưa whiten): sau whiten mọi hướng có cùng phương sai nên PCA lần
                # hai vô nghĩa. UMAP chạy trên x (PCA 128 chiều có whiten).
                coords, ratio = pca_2d(emb)
            else:
                coords = project_2d(x, method, seed=args.seed)
        except ImportError:
            print("Bỏ qua UMAP: chưa cài umap-learn (pip install umap-learn)")
            continue
        np.save(out / f"rq1_coords_{method}.npy", coords.astype(np.float32))
        if method == "pca":
            title = "PC1–2 của embedding sentence-t5 gốc (768 chiều, chưa xoay, chưa whiten)"
            caption = (f"PC1 giải thích {ratio[0]:.1%}, PC2 {ratio[1]:.1%} phương sai. Mã đầu của PQ là hàm của vài "
                       "thành phần chính đầu, còn OPQ xoay trước khi lượng tử hóa nên mã đầu không gắn với PC1–2: "
                       "khác biệt giữa các panel là do trục chiếu, không dùng hình này để so chất lượng gom cụm.")
        else:
            title = "UMAP trên embedding PCA 128 chiều có whiten"
            caption = ("UMAP giữ cấu trúc cục bộ, không giữ khoảng cách toàn cục. Màu mã đầu chỉ cho biết mã đầu gắn với "
                       "vùng nào; so chất lượng gom cụm bằng AMI và độ thuần láng giềng (rq1_cluster_summary.csv).")
        png = plot_projection(coords, leaf, first, out / f"rq1_{method}_2d.png", title, caption=caption)
        print(f"Đã ghi {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
