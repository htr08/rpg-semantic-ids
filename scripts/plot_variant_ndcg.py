"""Tự viết (A): vẽ NDCG@10 trên test của 5 bộ ID (OPQ, PQ, text24, hybshuf, hyb), mỗi bộ 3 seed.

Đọc reports/rq1/rq1_runs.csv, ghi reports/figures/hyb_variants_ndcg10.png (Hình 5.3 của báo cáo).
Mỗi điểm là một seed; vạch ngang là trung bình, thanh lỗi là ± 1 độ lệch chuẩn mẫu (n = 3).

    python scripts/plot_variant_ndcg.py [--runs-csv ...] [--out ...]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["opq", "pq", "text24", "hybshuf", "hyb"]
LABELS = {
    "opq": "OPQ\n(code gốc)",
    "pq": "PQ",
    "text24": "text24\n(chỉ 24 mã văn bản)",
    "hybshuf": "hybshuf\n(8 mã hành vi\nxáo giữa item)",
    "hyb": "hyb\n(24 mã văn bản\n+ 8 mã hành vi)",
}
FOCAL, OTHER = "#1D4ED8", "#8C8C8C"


def load(runs_csv: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(runs_csv, encoding="utf-8", newline="")))
    out = {}
    for v in ORDER:
        r = sorted((x for x in rows if x["variant"] == v), key=lambda x: int(x["seed"]))
        if len(r) != 3:
            raise SystemExit(f"{v}: cần 3 seed trong {runs_csv}, có {len(r)}")
        out[v] = np.array([float(x["test_ndcg10"]) for x in r])
    return out


def plot(vals: dict[str, np.ndarray], out: Path) -> None:
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    rng = np.random.default_rng(0)
    for i, v in enumerate(ORDER):
        y, c = vals[v], FOCAL if v == "hyb" else OTHER
        ax.scatter(i + rng.uniform(-0.07, 0.07, len(y)), y, s=22, color=c, alpha=0.75 if v == "hyb" else 0.6,
                   zorder=3, linewidths=0)
        m, s = y.mean(), y.std(ddof=1)
        ax.errorbar(i + 0.22, m, yerr=s, fmt="none", ecolor=c, elinewidth=1.2, capsize=3, zorder=2)
        ax.plot([i + 0.14, i + 0.30], [m, m], color=c, lw=2.2 if v == "hyb" else 1.6, zorder=4)
    ax.set_xticks(range(len(ORDER)), [LABELS[v] for v in ORDER])
    ax.set_ylabel("NDCG@10 (test)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:.3f}".replace(".", ",")))
    hm = vals["hyb"].mean()
    ax.annotate(f"{hm:.4f}".replace(".", ","), (4.30, hm), xytext=(4, 0), textcoords="offset points",
                va="center", ha="left", fontsize=8, color=FOCAL)
    ax.set_xlim(-0.4, 4.75)
    ax.margins(y=0.08)
    ax.set_title("ID lai hyb có NDCG@10 trung bình cao nhất trong năm bộ ID")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs-csv", type=Path, default=ROOT / "reports" / "rq1" / "rq1_runs.csv")
    p.add_argument("--out", type=Path, default=ROOT / "reports" / "figures" / "hyb_variants_ndcg10.png")
    a = p.parse_args(argv)
    vals = load(a.runs_csv)
    for v in ORDER:
        print(f"{v}: NDCG@10 {vals[v].mean():.4f} ± {vals[v].std(ddof=1):.4f} (n = 3)")
    plot(vals, a.out)
    print(f"Đã ghi {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
