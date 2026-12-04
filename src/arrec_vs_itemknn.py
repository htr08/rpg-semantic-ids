"""So AR-Rec với ItemKNN trên cùng bộ chia, cùng bộ chấm và cùng quy tắc giữ item đã xem.

Phụ trách: C (RQ2, T2 23/11).

- AR-Rec: cấu hình đã chọn trên validation (max_len 2, min_support 0,0001, min_confidence 0,05; reports/ar_rec_sweep.md),
  chạy lại trên validation và test bằng src/ar_rec.py.
- ItemKNN: cosine item–item trên ma trận user–item nhị phân của train, điểm = lịch sử đầu vào × W, cài lại theo RecBole 1.2.0
  (ComputeSimilarity) để lấy được ranking từng user; xếp hạng dùng chung src/baselines.rank_itemknn. Máy chạy không cần PyTorch/RecBole.
  Hai bản: (1) cấu hình mặc định của baseline (k = 100, shrink = 0), đối chiếu với reports/baselines_cpu_no_seen.json (RecBole) và dừng
  nếu lệch quá dung sai; (2) cấu hình chọn trên validation từ lưới k × shrink theo cùng tiêu chí của AR-Rec (NDCG@10 giữ item đã xem),
  vì AR-Rec đã được chọn trong lưới 105 cấu hình còn bản mặc định thì chưa được chọn.
- So sánh ghép cặp (t-test một mẫu trên hiệu NDCG@10 theo user) chỉ báo cáo kèm p-value trên test: AR-Rec và ItemKNN (bản chọn) đều
  được chọn trên validation nên kiểm định trên validation bị thiên lệch có chọn lọc.
- Lịch sử đầu vào khác nhau theo thiết kế của hai mô hình: ItemKNN dùng `history` (tối đa 50 item gần nhất, như baseline của B), AR-Rec dùng
  `seen_item_ids` (đầy đủ).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import ttest_1samp

from src.ar_rec import build_recommender, check_split_file, rank_users
from src.baselines import rank_itemknn
from src.evaluate import COLD_START_GROUPS, build_evaluation_context, evaluate, load_split, per_user_metrics
from src.patterns import DEFAULT_SPLITS

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
DEFAULT_BASELINES = ROOT / "reports" / "baselines_cpu_no_seen.json"
DEFAULT_OUTPUT = ROOT / "reports" / "arrec_vs_itemknn.json"
DEFAULT_MARKDOWN = ROOT / "reports" / "arrec_vs_itemknn.md"
AR_REC_CONFIG = {"min_support": 0.0001, "min_confidence": 0.05, "max_len": 2}
ITEMKNN_DEFAULT = (100, 0.0)  # (k, shrink) của configs/baselines_recbole.yaml
ITEMKNN_GRID_K = (10, 20, 30, 50, 100, 200)
ITEMKNN_GRID_SHRINK = (0.0, 10.0, 50.0, 100.0, 200.0)
KS = (5, 10)
TOLERANCE = 1e-4  # docs/evaluation.md: ItemKNN chạy ở môi trường khác lệch tối đa 4,5e-5


def itemknn_weights_multi(user_item, configs, block=500):
    """Ma trận W thưa cho nhiều cấu hình (k, shrink), dùng chung phép nhân ma trận; trả về dict (k, shrink) -> csr.

    Giống RecBole ComputeSimilarity('item'): cosine, giữ top-k theo từng item, bỏ giá trị 0, đường chéo bỏ. W[j, i] là độ tương tự
    giữa item j và item i với j nằm trong top-k láng giềng của i (cột i giữ các láng giềng của i), nên điểm của ứng viên i là tổng
    độ tương tự giữa i và các item của lịch sử thuộc top-k láng giềng của i. Mẫu số = ‖i‖‖j‖ + shrink + 1e-6 như RecBole.
    Hướng này được chọn vì khớp số RecBole đã lưu đến 6 chữ số; hướng ngược lại (top-k theo hàng) lệch 4e-4 NDCG@10 trên validation.
    user_item: ma trận thưa nhị phân (user × cột); cột 0 là padding (không có tương tác).
    """
    x = sparse.csr_matrix(user_item, dtype=np.float32)
    x.data[:] = 1
    n_cols = x.shape[1]
    norms = np.sqrt(np.asarray(x.power(2).sum(axis=0)).ravel())
    xt = x.T.tocsr()
    acc = {config: ([], [], []) for config in configs}
    for start in range(0, n_cols, block):
        stop = min(start + block, n_cols)
        dots = (xt[start:stop] @ x).toarray()  # (block, n_cols)
        for local in range(stop - start):
            index = start + local
            base = dots[local]
            base[index] = 0.0
            for (k, shrink), (rows, cols, values) in acc.items():
                line = base * (1.0 / (norms[index] * norms + shrink + 1e-6))
                kk = min(k, n_cols)
                top = np.argpartition(-line, kk - 1)[:kk]
                top = top[np.argsort(-line[top], kind="stable")]
                top = top[line[top] != 0.0]
                rows.append(np.full(len(top), index, dtype=np.int32))
                cols.append(top.astype(np.int32))
                values.append(line[top].astype(np.float32))
    return {config: sparse.csr_matrix((np.concatenate(values), (np.concatenate(cols), np.concatenate(rows))),
                                      shape=(n_cols, n_cols), dtype=np.float32)
            for config, (rows, cols, values) in acc.items()}


def itemknn_weights(user_item, k=100, shrink=0.0, block=500):
    return itemknn_weights_multi(user_item, [(k, shrink)], block)[(k, shrink)]


def read_split_rows(path):
    rows = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                rows[int(row["user_id"])] = row
    return rows


def train_user_item(train_path, n_items):
    """Ma trận user × (n_items + 1) nhị phân từ train_sequences.jsonl; cột = item_id."""
    rows, cols = [], []
    with open(train_path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                items = sorted(set(record["item_ids"]))
                rows.extend([int(record["user_id"])] * len(items))
                cols.extend(items)
    if cols and (min(cols) < 1 or max(cols) > n_items):
        raise ValueError("item_id trong train nằm ngoài catalog")
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(max(rows) + 1, n_items + 1))


def paired_summary(left, right):
    """Hiệu trung bình left − right, t-test ghép cặp hai phía và số user thắng/hòa/thua."""
    diff = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    if len(diff) < 2:
        raise ValueError("cần ít nhất hai user")
    if np.all(diff == diff[0]):
        statistic, p_value = None, (1.0 if diff[0] == 0 else None)
    else:
        result = ttest_1samp(diff, popmean=0.0)
        statistic, p_value = float(result.statistic), float(result.pvalue)
    half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
    return {"n_users": int(len(diff)), "mean_diff": float(diff.mean()), "ci95": [float(diff.mean() - half), float(diff.mean() + half)],
            "t": statistic, "p_value": p_value,
            "wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()), "losses": int((diff < 0).sum())}


def top_overlap(rankings_a, rankings_b, k):
    """Trung bình theo user của |top-k A ∩ top-k B| / k."""
    values = [len(set(rankings_a[u][:k]) & set(rankings_b[u][:k])) / k for u in sorted(rankings_a)]
    return float(np.mean(values))


def ndcg_by_target_frequency(scores, frequencies):
    """NDCG trung bình theo số lần item đích xuất hiện trong train: các nhóm của bộ chấm chung và nhóm trên mốc cuối.

    scores: dict tên mô hình -> mảng điểm theo user, cùng thứ tự với `frequencies`.
    """
    frequencies = np.asarray(frequencies)
    groups = []
    for low, high in (*COLD_START_GROUPS, (COLD_START_GROUPS[-1][1] + 1, None)):
        mask = (frequencies >= low) & (True if high is None else frequencies <= high)
        count = int(mask.sum())
        groups.append({"min": low, "max": high, "users": count,
                       "ndcg@10": {name: float(np.asarray(v)[mask].mean()) if count else None for name, v in scores.items()}})
    return groups


def check_against_recbole(metrics, reference, split_name):
    """Dừng nếu Recall/NDCG của ItemKNN cài lại lệch số RecBole đã lưu quá dung sai."""
    errors = {m: abs(metrics[m] - reference[m]) for m in ("recall@5", "recall@10", "ndcg@5", "ndcg@10")}
    if max(errors.values()) > TOLERANCE:
        raise ValueError(f"ItemKNN cài lại lệch RecBole trên {split_name}: {errors}")
    return {"max_abs_error": float(max(errors.values())), "errors": {m: float(v) for m, v in errors.items()}}


def load_recbole_reference(path, model):
    for entry in json.loads(Path(path).read_text(encoding="utf-8")):
        if entry["model"] == model:
            return {name: res["metrics"] for name, res in entry["results"].items()}
    raise ValueError(f"không thấy mô hình {model} trong {path}")


def select_itemknn(sweep):
    """Cấu hình (k, shrink) có NDCG@10 validation cao nhất; hòa thì k nhỏ hơn, rồi shrink nhỏ hơn."""
    return min(sweep, key=lambda config: (-sweep[config]["ndcg@10"], config[0], config[1]))


def run(processed, splits_path, baselines_path):
    interactions = processed / "interactions.csv"
    reference = load_recbole_reference(baselines_path, "ItemKNN")
    from src.preprocessing import read_records
    train = [row for _, row in read_records(processed / "train_sequences.jsonl")]
    items = [row for _, row in read_records(processed / "items.jsonl")]
    context = build_evaluation_context(train, items)
    catalog = context.catalog
    user_item = train_user_item(processed / "train_sequences.jsonl", len(catalog))
    configs = [(k, s) for k in ITEMKNN_GRID_K for s in ITEMKNN_GRID_SHRINK]
    if ITEMKNN_DEFAULT not in configs:
        configs.append(ITEMKNN_DEFAULT)
    weights = itemknn_weights_multi(user_item, configs)
    recommender, mining = build_recommender(interactions, splits_path, processed / "train_sequences.jsonl", **AR_REC_CONFIG)

    data = {}
    for name in ("validation", "test"):
        path = processed / f"{name}.jsonl"
        check_split_file(path, name, interactions, splits_path)
        data[name] = (read_split_rows(path), load_split(path))

    rows_val, split_val = data["validation"]
    sweep = {}
    for config in configs:
        scores = evaluate(rank_itemknn(weights[config], rows_val, catalog, max(KS)), split_val, ks=KS, exclude_seen=False)
        sweep[config] = {m: float(scores[m]) for m in ("recall@5", "recall@10", "ndcg@5", "ndcg@10")}
    chosen = select_itemknn(sweep)
    models = {"ItemKNN (mặc định)": ITEMKNN_DEFAULT, "ItemKNN (chọn trên validation)": chosen}

    out = {}
    for name, (rows, split) in data.items():
        rankings = {model: rank_itemknn(weights[config], rows, catalog, max(KS)) for model, config in models.items()}
        rankings["AR-Rec"], ar_stats = rank_users(recommender, split, max(KS))
        per_user, aggregate = {}, {}
        for model, ranked in rankings.items():
            _, per_user[model] = per_user_metrics(ranked, split, ks=KS, exclude_seen=False)
            aggregate[model] = dict(evaluate(ranked, split, ks=KS, exclude_seen=False, context=context))
        frequencies = [context.train_counts[split[user]["target"]] for user in sorted(split)]
        out[name] = {
            "models": aggregate,
            "ndcg@10_by_target_frequency": ndcg_by_target_frequency(
                {model: values["ndcg@10"] for model, values in per_user.items()}, frequencies),
            "itemknn_default_vs_recbole": check_against_recbole(aggregate["ItemKNN (mặc định)"], reference[name], name),
            "paired_ndcg@10": {f"AR-Rec − {m}": paired_summary(per_user["AR-Rec"]["ndcg@10"], per_user[m]["ndcg@10"]) for m in models},
            "paired_recall@10": {f"AR-Rec − {m}": paired_summary(per_user["AR-Rec"]["recall@10"], per_user[m]["recall@10"]) for m in models},
            "top10_overlap_with_ar_rec": {m: top_overlap(rankings["AR-Rec"], rankings[m], 10) for m in models},
            "ar_rec_ranking": ar_stats,
        }
    return {
        "ar_rec_config": AR_REC_CONFIG, "ar_rec_mining": mining,
        "itemknn_default": {"k": ITEMKNN_DEFAULT[0], "shrink": ITEMKNN_DEFAULT[1]},
        "itemknn_selected": {"k": chosen[0], "shrink": chosen[1]},
        "itemknn_sweep_validation": [{"k": k, "shrink": s, **metrics} for (k, s), metrics in sweep.items()],
        "splits": out,
    }


def format_markdown(p):
    default, chosen = p["itemknn_default"], p["itemknn_selected"]
    lines = [
        "# AR-Rec so với ItemKNN",
        "",
        "Cùng bộ chia leave-last-out, toàn catalog, giữ item đã xem (`exclude_seen = false`), cùng bộ chấm `src/evaluate.py`. "
        "Sinh bằng `python -m src.arrec_vs_itemknn`.",
        "",
        f"- AR-Rec: luật 1 item ⇒ 1 item, min_support = {AR_REC_CONFIG['min_support']}, min_confidence = {AR_REC_CONFIG['min_confidence']}; "
        "cấu hình chọn trên validation trong lưới 105 cấu hình (`reports/ar_rec_sweep.md`), điểm = max(confidence × lift), bổ sung Popularity.",
        f"- ItemKNN (mặc định): cosine item–item trên ma trận nhị phân của train, k = {default['k']}, shrink = {default['shrink']:g}, cài lại theo "
        "RecBole để có ranking từng user. Sai khác tối đa với số RecBole đã lưu: "
        + ", ".join(f"{s} {p['splits'][s]['itemknn_default_vs_recbole']['max_abs_error']:.1e}" for s in p["splits"]) + ".",
        f"- ItemKNN (chọn trên validation): lưới k ∈ {{{', '.join(map(str, ITEMKNN_GRID_K))}}} × shrink ∈ "
        f"{{{', '.join(f'{s:g}' for s in ITEMKNN_GRID_SHRINK)}}}, tiêu chí NDCG@10 giữ item đã xem như AR-Rec; chọn k = {chosen['k']}, "
        f"shrink = {chosen['shrink']:g}. Bản mặc định chưa được chọn, nên so AR-Rec với riêng bản này đặt một mô hình đã chọn cạnh một mô hình chưa chọn.",
        "- Lưới ban đầu chỉ có k ∈ {50, 100, 200} và cấu hình chọn nằm ở biên k = 50 (test NDCG@10 0,0285), nên được mở rộng thêm k ∈ {10, 20, 30} "
        "sau khi đã xem số test đó; việc chọn vẫn chỉ dùng validation.",
        "- ItemKNN dùng `history` (tối đa 50 item gần nhất, như baseline của B); AR-Rec dùng `seen_item_ids` đầy đủ (khác nhau ở 136 / 22.363 user validation).",
        "- Kiểm định: t-test một mẫu trên hiệu NDCG@10 theo user (AR-Rec − ItemKNN), hai phía, CI 95% theo xấp xỉ chuẩn. "
        "Chỉ kiểm định trên test được coi là ước lượng không thiên lệch; trên validation cả AR-Rec lẫn ItemKNN (chọn) đã được chọn bằng chính tập này.",
        "",
        "## Lưới ItemKNN trên validation",
        "",
        "| k | shrink | Recall@10 | NDCG@10 |",
        "|---:|---:|---:|---:|",
    ]
    for row in p["itemknn_sweep_validation"]:
        mark = " **(chọn)**" if (row["k"], row["shrink"]) == (chosen["k"], chosen["shrink"]) else ""
        lines.append(f"| {row['k']} | {row['shrink']:g} | {row['recall@10']:.4f} | {row['ndcg@10']:.4f}{mark} |")
    lines.append("")
    for name, res in p["splits"].items():
        lines += [
            f"## {name}",
            "",
            "| Mô hình | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | Coverage@10 | Long-tail@10 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for model, m in res["models"].items():
            lines.append(f"| {model} | {m['recall@5']:.4f} | {m['recall@10']:.4f} | {m['ndcg@5']:.4f} | {m['ndcg@10']:.4f} "
                         f"| {m['coverage@10']:.3f} | {m['long_tail_ratio@10']:.3f} |")
        if name == "test":
            lines += ["", "| Hiệu | Chỉ số | Trung bình | CI 95% | p | Thắng / hòa / thua |", "|---|---|---:|---|---:|---|"]
            for metric in ("ndcg@10", "recall@10"):
                for pair, s in res[f"paired_{metric}"].items():
                    p_text = "–" if s["p_value"] is None else f"{s['p_value']:.2e}"
                    lines.append(f"| {pair} | {metric} | {s['mean_diff']:+.4f} | [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] | {p_text} "
                                 f"| {s['wins']:,} / {s['ties']:,} / {s['losses']:,} |")
        groups = res["ndcg@10_by_target_frequency"]
        lines += ["", "NDCG@10 theo số lần item đích xuất hiện trong train:", "",
                  "| Tần suất | User | " + " | ".join(res["models"]) + " |",
                  "|---|---:|" + "---:|" * len(res["models"])]
        for g in groups:
            label = f"≥ {g['min']}" if g["max"] is None else f"{g['min']}–{g['max']}"
            cells = ["–" if g["ndcg@10"][m] is None else f"{g['ndcg@10'][m]:.4f}" for m in res["models"]]
            lines.append(f"| {label} | {g['users']:,} | " + " | ".join(cells) + " |")
        stats = res["ar_rec_ranking"]
        overlaps = ", ".join(f"{m} {v:.3f}" for m, v in res["top10_overlap_with_ar_rec"].items())
        lines += [
            "",
            f"Trùng top-10 với AR-Rec (trung bình theo user): {overlaps}. "
            f"AR-Rec có luật khớp cho {stats['users_with_rule_ratio']:.1%} user; trung bình {stats['mean_rule_items_in_top_k']:.2f} item từ luật trong top-10.",
            "",
        ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="So AR-Rec với ItemKNN (T2 23/11).")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--baselines", type=Path, default=DEFAULT_BASELINES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    args = parser.parse_args(argv)
    try:
        payload = run(args.processed_dir, args.splits, args.baselines)
        for path in (args.output, args.markdown):
            path.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        args.markdown.write_text(format_markdown(payload), encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        print(f"Error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {args.output} and {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
