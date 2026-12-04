"""Hình cho mục RQ2 của báo cáo, vẽ từ file JSON đã sinh (không tính lại số liệu).

Phụ trách: C. Hai hình:
- Hình 5.1: tỉ lệ cặp trong luật lift cao nhất có ≥ t token chung, so với cặp ngẫu nhiên và hoán vị
  (reports/semantic_alignment.json, sinh bởi src/semantic_alignment.py).
- Hình 5.2: NDCG@10 trên validation của AR-Rec không thứ tự, thuận, thuận chặt và ngược (đếm tối thiểu 3), tách theo
  nhãn validation trùng ngày hoặc muộn hơn item cuối (reports/sequence_order.json, sinh bởi src/sequence_order.py).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ALIGNMENT = ROOT / "reports" / "semantic_alignment.json"
DEFAULT_ORDER = ROOT / "reports" / "sequence_order.json"
DEFAULT_FIG_ALIGNMENT = ROOT / "reports" / "figures" / "rq2_rules_vs_tokens.png"
DEFAULT_FIG_ORDER = ROOT / "reports" / "figures" / "rq2_order_prediction.png"

# Okabe-Ito (an toàn với mù màu), gán theo thứ tự cố định.
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")
VARIANTS = (("unordered", "không thứ tự"), ("forward", "thuận (theo chuỗi)"),
            ("forward_strict", "thuận (chặt)"), ("reverse", "ngược"))
GROUPS = (("ndcg@10", "tất cả user"), ("ndcg@10[nhãn trùng ngày]", "nhãn trùng ngày"),
          ("ndcg@10[nhãn muộn hơn]", "nhãn muộn hơn"))


def alignment_series(result):
    """Với mỗi min_support: (nhãn, tỉ lệ ≥ t của luật, của hoán vị, của ngẫu nhiên, t). Bỏ mức không có cặp."""
    rows = []
    for level in result["rules"]:
        if "vs_random_catalog" not in level:
            continue
        summary = level["vs_random_catalog"]
        rows.append((f"min_support {level['min_support']}\n({level['n_pairs_used']} cặp)", summary["rate_at_threshold"],
                     level["permutation"]["permuted_rate_at_threshold"], summary["null_rate_at_threshold"],
                     summary["threshold"]))
    if not rows:
        raise ValueError("không mức min_support nào có cặp luật")
    return rows


def order_series(result, min_count="3"):
    """{biến thể: [NDCG@10 theo từng nhóm trong GROUPS]} cho ngưỡng đếm tối thiểu min_count."""
    models = result["prediction"][str(min_count)]["models"]
    return {name: [models[name][key] for key, _ in GROUPS] for name, _ in VARIANTS}


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#E0E0E0", linewidth=0.6)
    axis.set_axisbelow(True)


def plot_alignment(rows, path):
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(7.5, 4.2))
    width = 0.26
    names = ("Luật lift cao nhất", "Hoán vị hàng ID", "Cặp ngẫu nhiên")
    for j, name in enumerate(names):
        positions = [i + (j - 1) * width for i in range(len(rows))]
        axis.bar(positions, [row[1 + j] for row in rows], width=width * 0.9, color=COLORS[j], label=name)
    axis.set_xticks(range(len(rows)), [row[0] for row in rows])
    threshold = rows[0][4]
    axis.set_ylabel(f"Tỉ lệ cặp có ≥ {threshold} token chung (trong 32)")
    axis.set_title("Cặp mua kèm mạnh nhất chia sẻ token OPQ nhiều hơn ngẫu nhiên, nhưng đa số vẫn dưới ngưỡng")
    axis.title.set_fontsize(9.5)
    _style(axis)
    axis.legend(frameon=False)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_order(series, path):
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(8, 4.4))
    width = 0.2
    for j, (name, label) in enumerate(VARIANTS):
        positions = [i + (j - 1.5) * width for i in range(len(GROUPS))]
        axis.bar(positions, series[name], width=width * 0.9, color=COLORS[j], label=label)
    axis.set_xticks(range(len(GROUPS)), [label for _, label in GROUPS])
    axis.set_ylabel("NDCG@10 (validation, đếm tối thiểu 3)")
    axis.set_title("Luật thuận hơn luật không thứ tự chủ yếu ở user có nhãn trùng ngày với item cuối")
    axis.title.set_fontsize(9.5)
    _style(axis)
    axis.legend(frameon=False)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Vẽ hình RQ2 từ semantic_alignment.json và sequence_order.json.")
    parser.add_argument("--alignment", type=Path, default=DEFAULT_ALIGNMENT)
    parser.add_argument("--order", type=Path, default=DEFAULT_ORDER)
    parser.add_argument("--alignment-figure", type=Path, default=DEFAULT_FIG_ALIGNMENT)
    parser.add_argument("--order-figure", type=Path, default=DEFAULT_FIG_ORDER)
    args = parser.parse_args(argv)
    try:
        alignment = json.loads(args.alignment.read_text(encoding="utf-8"))
        order = json.loads(args.order.read_text(encoding="utf-8"))
        plot_alignment(alignment_series(alignment), args.alignment_figure)
        plot_order(order_series(order), args.order_figure)
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f"Error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(f"wrote {args.alignment_figure} {args.order_figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
