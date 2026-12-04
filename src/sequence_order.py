"""Thứ tự mua có thêm thông tin so với tập item không thứ tự không (PrefixSpan, phân tích sâu).

Phụ trách: C (RQ2, T3 24/11). Hai phép đo, đều chỉ dùng phần train để khai phá:

1. Độ lệch hướng của cặp: với mỗi cặp {a, b}, số user có a trước b so với b trước a. Kiểm định nhị thức hai phía (p = 0,5),
   hiệu chỉnh Benjamini–Hochberg, và tỉ lệ cặp có hướng chiếm ≥ 80% so với kỳ vọng nếu hướng là ngẫu nhiên. Tính hai cách:
   thứ tự theo chuỗi (trùng ngày theo số dòng gốc; trong train Beauty thứ tự này trùng thứ tự ASIN) và thứ tự chặt (chỉ user có
   hai timestamp khác nhau). Phân tầng theo khoảng cách giữa hai mốc review trung vị của hai item, tính trên các user không có cả hai item
   (để mốc không phụ thuộc chính thứ tự mua của cặp): nếu độ lệch chỉ do item này được review sớm hơn item kia thì nó biến mất
   ở tầng hai item cùng thời kỳ.
2. Giá trị dự đoán: bộ gợi ý luật 1 item ⇒ 1 item (cùng cách chấm điểm với AR-Rec, src/ar_rec.py) với số đếm không thứ tự
   {a, b} so với số đếm có hướng a → b ("thuận"), hướng thuận chặt, và hướng ngược b → a làm đối chứng. Chấm trên validation;
   kiểm định ghép cặp theo user. Test không được đọc.

Quy ước: nhãn validation đứng sau mọi item trong lịch sử theo số dòng gốc, nên luật a → b (a trước b) là hướng đúng cho dự đoán
item kế tiếp. Nhãn có thể trùng timestamp với item train cuối; khi đó thứ tự giữa chúng do quy tắc phá hòa, vì vậy phần dự đoán
được chạy thêm với thứ tự trùng ngày bị hoán vị ngẫu nhiên và tách theo nhãn trùng ngày / muộn hơn.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

from src.ar_rec import ARRecommender, load_train_counts, popularity_order, rank_users
from src.arrec_vs_itemknn import paired_summary
from src.evaluate import load_split, per_user_metrics
from src.patterns import DEFAULT_INTERACTIONS, DEFAULT_SPLITS, count_ordered_pairs, load_train_sequences

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
DEFAULT_OUTPUT = ROOT / "reports" / "sequence_order.json"
DEFAULT_MARKDOWN = ROOT / "reports" / "sequence_order.md"
MIN_COUNTS = (12, 23, 45)  # ceil(min_support × 22.363) với min_support 0,0005 / 0,001 / 0,002
DIRECTION_SHARE = 0.8
FDR = 0.05
LIGHT_USER_MAX_LEN = 19  # p95 độ dài train (reports/eda_summary.json)
GAP_EDGES_DAYS = (0, 30, 90, 365, np.inf)
REC_MIN_COUNTS = (3, 12)
REC_MIN_CONFIDENCE = 0.05
KS = (5, 10)
MIN_GAP_USERS = 10  # số user tối thiểu còn lại của mỗi item để mốc review trung vị đủ tin cậy
SHUFFLE_SEEDS = (42, 43, 44)
SECONDS_PER_DAY = 86400
TOLERANCE = 1e-4  # sai khác cho phép giữa bản không thứ tự và AR-Rec (mlxtend tính lift bằng số thực, không bằng số đếm)


def undirected_pairs(pairs):
    """Bảng cặp không thứ tự (lo < hi): ab = số user có lo trước hi, ba = ngược lại; thêm bản chặt ab_strict, ba_strict."""
    forward = pairs[pairs["first"] < pairs["second"]].rename(
        columns={"first": "lo", "second": "hi", "count": "ab", "count_strict": "ab_strict"})
    backward = pairs[pairs["first"] > pairs["second"]].rename(
        columns={"first": "hi", "second": "lo", "count": "ba", "count_strict": "ba_strict"})
    table = forward.merge(backward, on=["lo", "hi"], how="outer").fillna(0)
    for column in ("ab", "ba", "ab_strict", "ba_strict"):
        table[column] = table[column].astype(np.int64)
    return table.sort_values(["lo", "hi"]).reset_index(drop=True)


def item_events(sequences, timestamps):
    """Dict item_id -> (chỉ số user, timestamp) của mọi tương tác train với item đó (mỗi user tối đa một lần)."""
    items = np.concatenate([np.asarray(x) for x in sequences])
    times = np.concatenate([np.asarray(t) for t in timestamps]).astype(np.float64)
    users = np.repeat(np.arange(len(sequences)), [len(x) for x in sequences])
    order = np.argsort(items, kind="stable")
    items, times, users = items[order], times[order], users[order]
    starts = np.flatnonzero(np.diff(items, prepend=items[0] - 1))
    stops = np.append(starts[1:], len(items))
    return {int(items[i]): (users[i:j], times[i:j]) for i, j in zip(starts, stops)}


def pair_review_medians(events, lo, hi, min_users=MIN_GAP_USERS):
    """Mốc review trung vị của lo và hi, tính trên các user không có cả hai item (để mốc không phụ thuộc chính thứ tự mua của cặp).

    Trả về (NaN, NaN) khi một trong hai item còn dưới `min_users` user sau khi loại.
    """
    users_lo, times_lo = events[lo]
    users_hi, times_hi = events[hi]
    shared = np.intersect1d(users_lo, users_hi, assume_unique=True)
    keep_lo, keep_hi = ~np.isin(users_lo, shared), ~np.isin(users_hi, shared)
    if keep_lo.sum() < min_users or keep_hi.sum() < min_users:
        return np.nan, np.nan
    return float(np.median(times_lo[keep_lo])), float(np.median(times_hi[keep_hi]))


def binomial_two_sided(major, total):
    """p hai phía của kiểm định nhị thức p = 0,5 khi hướng chiếm ưu thế có `major` / `total` user."""
    return np.minimum(1.0, 2.0 * binom.sf(major - 1, total, 0.5))


def benjamini_hochberg(p_values, q=FDR):
    """Mảng bool: giả thuyết bị bác bỏ ở mức FDR q."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.size == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    passed = ranked <= q * (np.arange(1, len(p) + 1) / len(p))
    cutoff = np.flatnonzero(passed).max() if passed.any() else -1
    reject = np.zeros(len(p), dtype=bool)
    reject[order[:cutoff + 1]] = True
    return reject


def expected_dominant_fraction(total, share=DIRECTION_SHARE):
    """Kỳ vọng tỉ lệ cặp có hướng chiếm ≥ share nếu mỗi user chọn thứ tự độc lập với xác suất 1/2."""
    total = np.asarray(total)
    need = np.ceil(share * total - 1e-9).astype(np.int64)
    upper = binom.sf(need - 1, total, 0.5)
    lower = binom.cdf(total - need, total, 0.5)
    return float(np.mean(np.minimum(1.0, upper + lower)))


def direction_stats(table, events, min_count, strict, cache=None):
    """Thống kê độ lệch hướng của các cặp có tổng số user ≥ min_count, kèm phân tầng theo khoảng cách mốc thời gian."""
    forward = table["ab_strict" if strict else "ab"].to_numpy()
    backward = table["ba_strict" if strict else "ba"].to_numpy()
    total = forward + backward
    keep = total >= min_count
    if not keep.any():
        return {"n_pairs": 0}
    forward, backward, total = forward[keep], backward[keep], total[keep]
    sub = table[keep]
    major = np.maximum(forward, backward)
    p_values = binomial_two_sided(major, total)
    significant = benjamini_hochberg(p_values)
    dominant_share = major / total
    lo_first = forward >= backward  # hướng chiếm ưu thế: lo trước hi (hòa tính là lo trước, không ảnh hưởng vì hòa không có ý nghĩa)
    cache = {} if cache is None else cache
    keys = list(zip(sub["lo"].to_numpy().tolist(), sub["hi"].to_numpy().tolist()))
    for key in keys:
        if key not in cache:
            cache[key] = pair_review_medians(events, *key)
    medians = np.array([cache[key] for key in keys]).reshape(-1, 2)
    lo_time, hi_time = medians[:, 0], medians[:, 1]
    known = ~np.isnan(lo_time)
    gap_days = np.abs(lo_time - hi_time) / SECONDS_PER_DAY
    time_agrees = np.where(lo_time <= hi_time, lo_first, ~lo_first)
    strata = []
    for low, high in zip(GAP_EDGES_DAYS[:-1], GAP_EDGES_DAYS[1:]):
        mask = known & (gap_days >= low) & (gap_days < high)
        n = int(mask.sum())
        strata.append({
            "gap_days": [float(low), None if np.isinf(high) else float(high)], "n_pairs": n,
            "share_ge_threshold": float((dominant_share[mask] >= DIRECTION_SHARE).mean()) if n else None,
            "expected_if_random": expected_dominant_fraction(total[mask]) if n else None,
            "significant": int(significant[mask].sum()),
            "significant_follow_item_time": float(time_agrees[mask & significant].mean()) if (mask & significant).any() else None,
        })
    return {
        "n_pairs": int(keep.sum()),
        "median_dominant_share": float(np.median(dominant_share)),
        "share_ge_threshold": float((dominant_share >= DIRECTION_SHARE).mean()),
        "expected_if_random": expected_dominant_fraction(total),
        "significant_bh": int(significant.sum()),
        "significant_fraction": float(significant.mean()),
        "gap_unknown_pairs": int((~known).sum()),
        "significant_follow_item_time": float(time_agrees[significant & known].mean()) if (significant & known).any() else None,
        "strata": strata,
    }


def directed_rules(table, train_counts, n_transactions, mode, min_count, min_confidence=REC_MIN_CONFIDENCE):
    """DataFrame luật 1 ⇒ 1 cho ARRecommender, dựng từ bảng cặp không thứ tự (undirected_pairs).

    Mọi chế độ dùng cùng tập luật ứng viên: luật h ⇒ y đủ điều kiện khi số user có cả hai item {h, y} ≥ min_count và
    tổng / (số user có h) ≥ min_confidence (đúng luật 1 ⇒ 1 của AR-Rec). Các chế độ chỉ khác trọng số, nên luật có trọng số 0 bị bỏ:
    "unordered": số đếm {h, y}; "forward": số user có h trước y (nhãn đến sau lịch sử nên h ⇒ y là hướng thuận);
    "reverse": số user có y trước h (đối chứng); "forward_strict": như forward, chỉ tính user có hai timestamp khác nhau.
    confidence = trọng số / số user có h; lift = confidence / (số user có y / N).
    """
    if mode not in ("unordered", "forward", "reverse", "forward_strict"):
        raise ValueError(f"mode không hợp lệ: {mode}")
    lo, hi = table["lo"].to_numpy(), table["hi"].to_numpy()
    total = (table["ab"] + table["ba"]).to_numpy()
    if mode == "unordered":
        w_lo_hi = w_hi_lo = total
    elif mode == "forward":
        w_lo_hi, w_hi_lo = table["ab"].to_numpy(), table["ba"].to_numpy()
    elif mode == "reverse":
        w_lo_hi, w_hi_lo = table["ba"].to_numpy(), table["ab"].to_numpy()
    else:
        w_lo_hi, w_hi_lo = table["ab_strict"].to_numpy(), table["ba_strict"].to_numpy()
    antecedent = np.concatenate([lo, hi])
    consequent = np.concatenate([hi, lo])
    weight = np.concatenate([w_lo_hi, w_hi_lo])
    total = np.concatenate([total, total])
    cnt_a, cnt_b = train_counts[antecedent], train_counts[consequent]
    eligible = (total >= min_count) & (total / cnt_a >= min_confidence - 1e-12)
    keep = eligible & (weight > 0)
    confidence = weight[keep] / cnt_a[keep]
    lift = confidence / (cnt_b[keep] / n_transactions)
    return pd.DataFrame({
        "antecedents": [frozenset((int(a),)) for a in antecedent[keep]],
        "consequents": [frozenset((int(b),)) for b in consequent[keep]],
        "confidence": confidence, "lift": lift,
    })


def recommend_and_score(rules, n_items, pop_order, split):
    recommender = ARRecommender(rules, n_items, pop_order)
    rankings, stats = rank_users(recommender, split, max(KS))
    _, scores = per_user_metrics(rankings, split, ks=KS, exclude_seen=False)
    return {name: np.asarray(values) for name, values in scores.items()}, len(rules), stats["users_with_rule_ratio"]


MODES = ("unordered", "forward", "forward_strict", "reverse")


def predictive_comparison(table, train_counts, n_transactions, n_items, pop_order, split, groups=None, modes=MODES):
    """NDCG/Recall của từng chế độ theo từng ngưỡng số đếm; groups: dict tên → mặt nạ bool theo thứ tự user tăng dần (nhóm con)."""
    out = {}
    for min_count in REC_MIN_COUNTS:
        scores, summary = {}, {}
        for mode in modes:
            rules = directed_rules(table, train_counts, n_transactions, mode, min_count)
            scores[mode], n_rules, with_rule = recommend_and_score(rules, n_items, pop_order, split)
            summary[mode] = {"n_rules": int(n_rules), "users_with_rule": float(with_rule),
                             **{m: float(v.mean()) for m, v in scores[mode].items()}}
            for name, mask in (groups or {}).items():
                summary[mode][f"ndcg@10[{name}]"] = float(scores[mode]["ndcg@10"][mask].mean())
        block = {"models": summary, "paired_ndcg@10": {}}
        if "unordered" in modes:
            for mode in modes:
                if mode != "unordered":
                    block["paired_ndcg@10"][f"{mode} − unordered"] = paired_summary(
                        scores[mode]["ndcg@10"], scores["unordered"]["ndcg@10"])
        if "forward" in modes and "reverse" in modes:
            block["paired_ndcg@10"]["forward − reverse"] = paired_summary(scores["forward"]["ndcg@10"], scores["reverse"]["ndcg@10"])
        if "unordered" in modes and "forward" in modes:
            for name, mask in (groups or {}).items():
                if mask.sum() >= 2:
                    block["paired_ndcg@10"][f"forward − unordered, {name}"] = paired_summary(
                        scores["forward"]["ndcg@10"][mask], scores["unordered"]["ndcg@10"][mask])
        out[str(min_count)] = block
    return out


def shuffled_tie_prediction(sequences, timestamps, n_items, train_counts, n_transactions, pop_order, split, groups=None,
                            seeds=SHUFFLE_SEEDS):
    """Thuận/ngược sau khi hoán vị ngẫu nhiên các item trùng timestamp trong từng chuỗi (bỏ quy tắc phá hòa theo ASIN)."""
    from src.patterns import shuffle_tied_order

    runs = {}
    for seed in seeds:
        shuffled, shuffled_times = shuffle_tied_order(sequences, timestamps, seed)
        table = undirected_pairs(count_ordered_pairs(shuffled, shuffled_times, n_items))
        runs[str(seed)] = predictive_comparison(table, train_counts, n_transactions, n_items, pop_order, split, groups,
                                                modes=("unordered", "forward", "reverse"))
    return runs


def label_same_day_mask(interactions_path, splits_path, users):
    """Mặt nạ bool theo `users`: nhãn validation có timestamp bằng timestamp của item train cuối của user."""
    times = pd.read_csv(interactions_path, usecols=["timestamp"])["timestamp"].to_numpy()
    splits = pd.read_csv(splits_path).set_index("user_id")
    index = splits.loc[list(users), "validation_index"].to_numpy(dtype=np.int64)
    return times[index] == times[index - 1]


def format_markdown(p):
    lines = [
        "# Thứ tự mua có thêm thông tin không (PrefixSpan, phân tích sâu)",
        "",
        f"{p['n_sequences']:,} chuỗi train có thứ tự, {p['n_items']:,} item. Sinh bằng `python -m src.sequence_order`.",
        "",
        "Ghi chú:",
        "",
        "- Cặp {a, b} có hai số đếm: số user có a trước b và số user có b trước a (mỗi user một lần). \"Theo chuỗi\": trùng ngày xếp theo "
        "số dòng gốc, trùng với thứ tự ASIN (xem `reports/prefixspan_patterns.md`). \"Chặt\": chỉ user có hai timestamp khác nhau.",
        f"- Hướng chiếm ưu thế ≥ {DIRECTION_SHARE:.0%} so với kỳ vọng nếu mỗi user chọn thứ tự độc lập với xác suất 1/2 (nhị thức theo số user của từng cặp). "
        f"Cặp có ý nghĩa: nhị thức hai phía, Benjamini–Hochberg ở FDR {FDR}.",
        "- Tầng theo khoảng cách giữa hai mốc review trung vị của hai item (ngày), mốc tính trên các user không có cả hai item của cặp; "
        "cặp mà một item hết user sau khi loại không xếp vào tầng nào. \"Theo thời gian item\" là tỉ lệ cặp có ý nghĩa mà hướng "
        "trùng với việc item có mốc trung vị sớm hơn đứng trước; gần 100% ở tầng xa nghĩa là thứ tự phản ánh item xuất hiện sớm hay muộn, "
        "chưa phải thói quen mua.",
        f"- Nhóm \"người dùng nhẹ\": chỉ user có độ dài train ≤ {LIGHT_USER_MAX_LEN} (p95), để giảm ảnh hưởng của vài user mua rất nhiều "
        "(1% user chiếm ~75% lượt đóng góp ở min_support 0,0005).",
        "",
    ]
    for group_name, group in p["direction"].items():
        for order_name, by_count in group.items():
            lines += [f"## Hướng của cặp — {group_name}, thứ tự {order_name}", "",
                      "| Tổng user tối thiểu | Số cặp | Tỉ lệ hướng ≥ 80% | Kỳ vọng nếu ngẫu nhiên | Cặp có ý nghĩa (BH) | Theo thời gian item |",
                      "|---:|---:|---:|---:|---:|---:|"]
            for count, s in by_count.items():
                if s["n_pairs"] == 0:
                    lines.append(f"| {count} | 0 | – | – | – | – |")
                    continue
                follow = "–" if s["significant_follow_item_time"] is None else f"{s['significant_follow_item_time']:.2f}"
                lines.append(f"| {count} | {s['n_pairs']:,} | {s['share_ge_threshold']:.3f} | {s['expected_if_random']:.3f} "
                             f"| {s['significant_bh']:,} ({s['significant_fraction']:.1%}) | {follow} |")
            lines.append("")
            if group_name == "mọi user" and order_name == "chặt":
                for count, s in by_count.items():
                    if s["n_pairs"] == 0:
                        continue
                    lines += [f"Phân tầng khoảng cách thời gian, tổng user tối thiểu {count} (thứ tự chặt, mọi user):", "",
                              "| Khoảng cách mốc trung vị (ngày) | Số cặp | Tỉ lệ hướng ≥ 80% | Kỳ vọng nếu ngẫu nhiên | Có ý nghĩa | Theo thời gian item |",
                              "|---|---:|---:|---:|---:|---:|"]
                    for st in s["strata"]:
                        low, high = st["gap_days"]
                        label = f"{low:.0f} – {high:.0f}" if high is not None else f"≥ {low:.0f}"
                        if st["n_pairs"] == 0:
                            lines.append(f"| {label} | 0 | – | – | – | – |")
                            continue
                        follow = "–" if st["significant_follow_item_time"] is None else f"{st['significant_follow_item_time']:.2f}"
                        lines.append(f"| {label} | {st['n_pairs']:,} | {st['share_ge_threshold']:.3f} | {st['expected_if_random']:.3f} "
                                     f"| {st['significant']:,} | {follow} |")
                    lines.append("")
    lines += [
        "## Giá trị dự đoán: luật có hướng so với không thứ tự (validation)",
        "",
        f"{p['n_validation_users']:,} user validation; luật 1 ⇒ 1, min_confidence = {REC_MIN_CONFIDENCE}, điểm = confidence × lift, "
        "bổ sung Popularity, giữ item đã xem. Mọi biến thể dùng cùng tập luật ứng viên (số user có cả hai item ≥ ngưỡng và confidence "
        "không thứ tự ≥ ngưỡng) và chỉ khác trọng số: \"không thứ tự\" dùng số đếm {a, b}; \"thuận\" dùng số user có a trước b cho luật a ⇒ b; "
        "\"ngược\" dùng số user có b trước a (đối chứng); \"thuận chặt\" như thuận nhưng chỉ tính user có hai timestamp khác nhau, "
        "nên mất toàn bộ cặp trùng ngày (55,9% tương tác train thuộc nhóm trùng ngày) và phần tụt điểm của nó không phải bằng chứng "
        f"thứ tự vô ích. Bản \"không thứ tự\" ở ngưỡng {REC_MIN_COUNTS[0]} khớp `src/ar_rec.py` (sai khác Recall/NDCG tối đa "
        f"{p['unordered_vs_arrec_max_abs_error']:.1e}).",
        f"Nhãn validation trùng timestamp với item train cuối ở {p['label_same_day_users']:,} / {p['n_validation_users']:,} user; "
        "với các user này thứ tự giữa item cuối và nhãn do quy tắc phá hòa (ASIN tăng dần) quyết định, nên các cột \"nhãn trùng ngày\" "
        "và \"nhãn muộn hơn\" được tách riêng.",
        "",
    ]
    names = {"unordered": "không thứ tự", "forward": "thuận (theo chuỗi)", "forward_strict": "thuận (chặt)", "reverse": "ngược (theo chuỗi)"}
    for count, block in p["prediction"].items():
        lines += [f"### Số đếm tối thiểu {count}", "",
                  "| Biến thể | Số luật | User có luật | Recall@10 | NDCG@10 | NDCG@10, nhãn trùng ngày | NDCG@10, nhãn muộn hơn |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for mode, m in block["models"].items():
            lines.append(f"| {names[mode]} | {m['n_rules']:,} | {m['users_with_rule']:.1%} | {m['recall@10']:.4f} | {m['ndcg@10']:.4f} "
                         f"| {m['ndcg@10[nhãn trùng ngày]']:.4f} | {m['ndcg@10[nhãn muộn hơn]']:.4f} |")
        lines += ["", "| Hiệu NDCG@10 | Trung bình | CI 95% | p | Thắng / hòa / thua |", "|---|---:|---|---:|---|"]
        for name, s in block["paired_ndcg@10"].items():
            p_text = "–" if s["p_value"] is None else f"{s['p_value']:.2e}"
            lines.append(f"| {name} | {s['mean_diff']:+.4f} | [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] | {p_text} "
                         f"| {s['wins']:,} / {s['ties']:,} / {s['losses']:,} |")
        lines.append("")
    seeds = list(p["prediction_shuffled_ties"])
    lines += [
        "### Sau khi hoán vị ngẫu nhiên thứ tự các item trùng ngày",
        "",
        f"Hoán vị thứ tự các item trùng timestamp trong từng chuỗi train (seed {', '.join(seeds)}) rồi dựng lại số đếm có hướng; "
        "bỏ quy tắc phá hòa theo ASIN. Ô là NDCG@10 trên validation, dạng nhỏ nhất–lớn nhất qua các seed; cột \"theo chuỗi gốc\" lấy từ bảng trên.",
        "",
        "| Ngưỡng | Biến thể | Theo chuỗi gốc | Sau hoán vị |",
        "|---:|---|---:|---:|",
    ]
    for count in p["prediction"]:
        for mode in ("unordered", "forward", "reverse"):
            values = [p["prediction_shuffled_ties"][seed][count]["models"][mode]["ndcg@10"] for seed in seeds]
            lines.append(f"| {count} | {names[mode]} | {p['prediction'][count]['models'][mode]['ndcg@10']:.4f} "
                         f"| {min(values):.4f}–{max(values):.4f} |")
    lines += ["", "Hiệu NDCG@10 ghép cặp theo user, thuận − không thứ tự, sau hoán vị (mỗi seed một phép kiểm định, chưa hiệu chỉnh đa so sánh):",
              "", "| Ngưỡng | Seed | Nhóm user | Trung bình | CI 95% | p | Thắng / hòa / thua |", "|---:|---:|---|---:|---|---:|---|"]
    for count in p["prediction"]:
        for seed in seeds:
            for name, s in p["prediction_shuffled_ties"][seed][count]["paired_ndcg@10"].items():
                if not name.startswith("forward − unordered"):
                    continue
                group = name.partition(", ")[2] or "mọi user"
                p_text = "–" if s["p_value"] is None else f"{s['p_value']:.2e}"
                lines.append(f"| {count} | {seed} | {group} | {s['mean_diff']:+.4f} | [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] "
                             f"| {p_text} | {s['wins']:,} / {s['ties']:,} / {s['losses']:,} |")
    lines += [
        "",
        "## Hạn chế",
        "",
        "- Thứ tự theo chuỗi của các item trùng ngày trùng thứ tự ASIN; với nhãn trùng ngày, ưu thế của hướng thuận so với hướng ngược "
        "có thể đến từ quy tắc phá hòa. Bảng hoán vị và cột tách theo nhãn là phép kiểm tra phần này, không loại bỏ nó.",
        "- Hướng của cặp liên quan chặt với thời điểm item xuất hiện: ở các cặp có ý nghĩa, hướng trùng với item có mốc review trung vị sớm hơn "
        "trong phần lớn trường hợp, kể cả khi hai mốc cách nhau dưới 30 ngày. Dữ liệu này không tách được thói quen mua theo thứ tự "
        f"khỏi hiệu ứng thời điểm item. Mốc trung vị chỉ tính khi mỗi item còn ≥ {MIN_GAP_USERS} user sau khi loại user có cả hai item; "
        "cặp không đủ điều kiện không xếp vào tầng nào (cột \"gap_unknown_pairs\" trong JSON).",
        "- Kiểm định nhị thức coi mỗi user là một quan sát độc lập của một cặp và không hiệu chỉnh cho việc vài user mua rất nhiều chiếm phần lớn "
        "lượt đóng góp; nhóm \"người dùng nhẹ\" dùng mốc thời gian tính trên mọi user nên tầng khoảng cách của hai nhóm không so trực tiếp được.",
        "- Phần dự đoán chỉ dùng luật 1 ⇒ 1 và một cấu hình điểm cố định; không kết luận cho luật dài hơn hay mô hình chuỗi (SASRec, RPG). "
        "Chỉ chạy trên validation; test chưa đọc.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Phân tích sâu thứ tự mua (T3 24/11).")
    parser.add_argument("--interactions", type=Path, default=DEFAULT_INTERACTIONS)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    args = parser.parse_args(argv)
    try:
        from src.ar_rec import build_recommender, check_split_file
        n_items = int(pd.read_csv(args.interactions, usecols=["item_id"])["item_id"].max())
        _, sequences, timestamps = load_train_sequences(args.interactions, args.splits)
        n_transactions = len(sequences)
        if any(len(np.unique(sequence)) != len(sequence) for sequence in sequences):
            raise ValueError("train có item lặp trong cùng một user; undirected_pairs và bản không thứ tự giả định không lặp")
        train_counts = np.zeros(n_items + 1, dtype=np.int64)
        for sequence in sequences:
            train_counts[np.unique(sequence)] += 1
        events = item_events(sequences, timestamps)
        gap_cache = {}
        direction = {}
        pairs_all = count_ordered_pairs(sequences, timestamps, n_items)
        light = [i for i, s in enumerate(sequences) if len(s) <= LIGHT_USER_MAX_LEN]
        pairs_light = count_ordered_pairs([sequences[i] for i in light], [timestamps[i] for i in light], n_items)
        for group_name, pairs in (("mọi user", pairs_all), ("người dùng nhẹ", pairs_light)):
            table = undirected_pairs(pairs)
            direction[group_name] = {
                order_name: {str(m): direction_stats(table, events, m, strict, gap_cache) for m in MIN_COUNTS}
                for order_name, strict in (("theo chuỗi", False), ("chặt", True))}
        validation_path = args.processed_dir / "validation.jsonl"
        interactions = args.interactions
        check_split_file(validation_path, "validation", interactions, args.splits)
        split = load_split(validation_path)
        pop_order = popularity_order(load_train_counts(args.processed_dir / "train_sequences.jsonl"), n_items)
        table_all = undirected_pairs(pairs_all)
        users = sorted(split)
        same_day = label_same_day_mask(interactions, args.splits, users)
        groups = {"nhãn trùng ngày": same_day, "nhãn muộn hơn": ~same_day}
        prediction = predictive_comparison(table_all, train_counts, n_transactions, n_items, pop_order, split, groups)
        shuffled = shuffled_tie_prediction(sequences, timestamps, n_items, train_counts, n_transactions, pop_order, split, groups)
        # Đối chiếu bản không thứ tự với AR-Rec (FP-Growth + mlxtend) cùng ngưỡng: số đếm tối thiểu 3 ứng với min_support 0,0001.
        reference, _ = build_recommender(interactions, args.splits, args.processed_dir / "train_sequences.jsonl", 0.0001, REC_MIN_CONFIDENCE, 2)
        ref_rankings, _ = rank_users(reference, split, max(KS))
        _, ref_scores = per_user_metrics(ref_rankings, split, ks=KS, exclude_seen=False)
        ours = prediction[str(REC_MIN_COUNTS[0])]["models"]["unordered"]
        error = max(abs(ours[m] - float(np.mean(ref_scores[m]))) for m in ("recall@5", "recall@10", "ndcg@5", "ndcg@10"))
        if error > TOLERANCE:
            raise ValueError(f"bản không thứ tự lệch AR-Rec: {error}")
        payload = {"n_sequences": n_transactions, "n_items": n_items, "n_validation_users": len(split),
                   "min_counts": list(MIN_COUNTS), "direction": direction, "prediction": prediction,
                   "prediction_shuffled_ties": shuffled, "label_same_day_users": int(same_day.sum()),
                   "unordered_vs_arrec_max_abs_error": float(error)}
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
