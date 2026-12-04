"""Láng giềng gần trong embedding đồng xuất hiện có trùng với luật kết hợp mạnh không.

Phụ trách: C (RQ2, T2 23/11). So ba embedding (item2vec, SVD-PPMI từ src/cooccurrence.py và embedding văn bản của A)
với tập luật 1 item ⇒ 1 item của FP-Growth, bằng hai phép đo:

1. Tỉ lệ cặp luật (a, b) mà b nằm trong top-k láng giềng cosine của a hoặc ngược lại (hạng nhỏ hơn trong hai hướng),
   đặt cạnh nhóm đối chứng: giữ nguyên a, thay b bằng item ngẫu nhiên lấy từ các item có mặt trong tập luật.
2. Trong top-10 láng giềng của mỗi item (item có số đếm train đủ lớn), tỉ lệ láng giềng có đồng xuất hiện ≥ ngưỡng trong train,
   đặt cạnh đối chứng: 10 item ngẫu nhiên.

Quy ước:
- Luật và embedding đồng xuất hiện cùng sinh từ phần train, nên phép đo này kiểm tra embedding có giữ được cấu trúc đồng
  xuất hiện hay không, không phải bằng chứng độc lập. Embedding văn bản không dùng tương tác nên là mốc đối chiếu không có vòng lặp này.
- Chỉ xét item có vector khác 0 ở cả ba embedding (tập chung), để mọi embedding xếp hạng trên cùng tập ứng viên và cùng tập cặp.
- Hạng của b trong danh sách láng giềng của a = 1 + số item có cosine lớn hơn + một nửa số item hòa (không tính a và b).
- Đối chứng dùng seed cố định; kết quả báo cáo là trung bình và khoảng nhỏ nhất–lớn nhất qua các lần lặp.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.cooccurrence import DEFAULT_ITEM2VEC, DEFAULT_SVD, cooccurrence_matrix, file_sha256
from src.patterns import (DEFAULT_INTERACTIONS, DEFAULT_SPLITS, build_transaction_matrix, generate_rules,
                          load_train_transactions, pair_rules_only, run_fpgrowth, top_rules_by_lift)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEXT = ROOT / "data" / "processed" / "item_embeddings.npy"
DEFAULT_OUTPUT = ROOT / "reports" / "cooc_neighbors.json"
DEFAULT_MARKDOWN = ROOT / "reports" / "cooc_neighbors.md"
RULE_SUPPORT = 0.0005
RULE_CONFIDENCE = 0.1
TOP_PAIRS = 200
KS = (1, 10, 50, 100)
NEIGHBOR_K = 10
NEIGHBOR_MIN_TRAIN_COUNT = 12
NEIGHBOR_COOC_THRESHOLDS = (1, 3, 12)
NULL_REPEATS = 20


def unit_rows(matrix):
    """float32, chuẩn hóa L2 từng hàng; hàng toàn 0 giữ nguyên 0. Trả về (ma trận, mặt nạ hàng khác 0)."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    valid = norms > 0
    out = np.zeros_like(matrix)
    out[valid] = matrix[valid] / norms[valid, None]
    return out, valid


def pair_ranks(embeddings, valid, first, second, batch=1000):
    """Hạng (1 = gần nhất) của item `second` trong danh sách láng giềng cosine của item `first`, chỉ xét ứng viên hợp lệ.

    embeddings đã chuẩn hóa; first, second là chỉ số hàng (item_id - 1) và phải hợp lệ. Hòa tính nửa số item hòa.
    """
    first, second = np.asarray(first, dtype=np.int64), np.asarray(second, dtype=np.int64)
    if not (valid[first].all() and valid[second].all()):
        raise ValueError("cặp chứa item không có vector")
    ranks = np.empty(len(first), dtype=np.float64)
    for start in range(0, len(first), batch):
        a, b = first[start:start + batch], second[start:start + batch]
        sims = embeddings[a] @ embeddings.T
        sims[:, ~valid] = -np.inf
        sims[np.arange(len(a)), a] = -np.inf
        target = sims[np.arange(len(a)), b][:, None]
        greater = (sims > target).sum(axis=1)
        ties = (sims == target).sum(axis=1) - 1  # trừ chính b
        ranks[start:start + batch] = 1 + greater + ties / 2
    return ranks


def symmetric_ranks(embeddings, valid, first, second):
    """Hạng nhỏ hơn trong hai hướng (b trong láng giềng của a, a trong láng giềng của b)."""
    return np.minimum(pair_ranks(embeddings, valid, first, second), pair_ranks(embeddings, valid, second, first))


def hit_rates(ranks, ks=KS):
    return {str(k): float(np.mean(ranks <= k)) for k in ks}


def null_partners(first, second, pool, rng):
    """Giữ `first`, thay `second` bằng item ngẫu nhiên đều trong `pool`, khác `first`."""
    pool = np.asarray(pool, dtype=np.int64)
    partners = rng.choice(pool, size=len(first))
    clash = partners == first
    while clash.any():
        partners[clash] = rng.choice(pool, size=int(clash.sum()))
        clash = partners == first
    return partners


def rule_pair_sets(matrix, support=RULE_SUPPORT, confidence=RULE_CONFIDENCE, top=TOP_PAIRS):
    """Các tập cặp luật (mảng hai cột item_id) từ luật 1 ⇒ 1 của FP-Growth, mỗi cặp không thứ tự chỉ xuất hiện một lần.

    top200_lift: 200 cặp lift cao nhất (cùng cách chọn của đối chiếu luật ↔ semantic ID, kế hoạch 18/11);
    top200_count: 200 cặp có số đếm đồng xuất hiện lớn nhất; count_ge_23: mọi cặp có số đếm ≥ 23 (min_support 0,001).
    """
    itemsets, _ = run_fpgrowth(matrix, support, max_len=2)
    rules = pair_rules_only(generate_rules(itemsets, matrix.shape[0], min_confidence=confidence, max_rule_len=2))
    if rules.empty:
        return {}, 0
    pairs = pd.DataFrame({
        "a": [min(next(iter(x)), next(iter(y))) for x, y in zip(rules["antecedents"], rules["consequents"])],
        "b": [max(next(iter(x)), next(iter(y))) for x, y in zip(rules["antecedents"], rules["consequents"])],
        "count": rules["count"].to_numpy(), "lift": rules["lift"].to_numpy(),
    }).drop_duplicates(["a", "b"])

    def pick(frame):
        return frame[["a", "b"]].to_numpy(dtype=np.int64)

    by_lift = top_rules_by_lift(rules, n=top)
    lift_pairs = np.array(sorted({tuple(sorted((next(iter(x)), next(iter(y)))))
                                  for x, y in zip(by_lift["antecedents"], by_lift["consequents"])}), dtype=np.int64)
    ordered = pairs.sort_values(["count", "a", "b"], ascending=[False, True, True], kind="mergesort")
    return {
        "top200_lift": lift_pairs,
        "top200_count": pick(ordered.head(top)),
        "count_ge_23": pick(pairs[pairs["count"] >= 23]),
    }, len(pairs)


def evaluate_pairs(embeddings, valid, pairs, rng_seed, repeats=NULL_REPEATS):
    """Tỉ lệ cặp luật có b trong top-k của a (hoặc ngược lại), cùng đối chứng thay b ngẫu nhiên."""
    first, second = pairs[:, 0] - 1, pairs[:, 1] - 1
    ranks = symmetric_ranks(embeddings, valid, first, second)
    observed = hit_rates(ranks)
    pool = np.unique(np.concatenate([first, second]))
    rng = np.random.default_rng(rng_seed)
    null_runs = []
    for _ in range(repeats):
        partners = null_partners(first, second, pool, rng)
        null_runs.append(hit_rates(symmetric_ranks(embeddings, valid, first, partners)))
    null = {k: {"mean": float(np.mean([r[k] for r in null_runs])),
                "min": float(min(r[k] for r in null_runs)), "max": float(max(r[k] for r in null_runs))} for k in observed}
    return {"n_pairs": int(len(pairs)), "median_rank": float(np.median(ranks)), "hit": observed, "null": null}


def neighbor_cooccurrence(embeddings, valid, cooc, query_items, k, thresholds, seed, train_counts=None, repeats=NULL_REPEATS,
                          batch=1000):
    """Với mỗi item truy vấn: tỉ lệ trong top-k láng giềng có đồng xuất hiện ≥ ngưỡng trong train, và hai đối chứng: k item ngẫu nhiên đều
    và k item ngẫu nhiên với xác suất tỉ lệ số đếm train (khớp độ phổ biến; cần train_counts, chỉ số = item_id - 1).

    cooc là ma trận thưa đồng xuất hiện (chỉ số hàng = item_id - 1, đường chéo 0). Trả về trung bình theo item.
    """
    query_items = np.asarray(query_items, dtype=np.int64)
    candidates = np.flatnonzero(valid)
    rng = np.random.default_rng(seed)
    shares = {t: [] for t in thresholds}
    null_shares = {t: [] for t in thresholds}
    pop_shares = {t: [] for t in thresholds}
    popularity = None
    if train_counts is not None:
        popularity = np.asarray(train_counts, dtype=np.float64)[candidates]
        popularity = popularity / popularity.sum()
    for start in range(0, len(query_items), batch):
        q = query_items[start:start + batch]
        sims = embeddings[q] @ embeddings[candidates].T
        sims[np.arange(len(q))[:, None], np.searchsorted(candidates, q)[:, None]] = -np.inf
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        neighbors = candidates[top]
        rows = cooc[q].toarray()
        counts = np.take_along_axis(rows, neighbors, axis=1)
        for t in thresholds:
            shares[t].append((counts >= t).mean(axis=1))
        for _ in range(repeats):
            random_items = rng.choice(candidates, size=(len(q), k))
            random_counts = np.take_along_axis(rows, random_items, axis=1)
            for t in thresholds:
                null_shares[t].append((random_counts >= t).mean(axis=1))
            if popularity is not None:
                popular_items = rng.choice(candidates, size=(len(q), k), p=popularity)
                popular_counts = np.take_along_axis(rows, popular_items, axis=1)
                for t in thresholds:
                    pop_shares[t].append((popular_counts >= t).mean(axis=1))
    return {
        "n_query_items": int(len(query_items)),
        "share": {str(t): float(np.concatenate(shares[t]).mean()) for t in thresholds},
        "null_share": {str(t): float(np.concatenate(null_shares[t]).mean()) for t in thresholds},
        "null_share_popularity": None if popularity is None else {str(t): float(np.concatenate(pop_shares[t]).mean()) for t in thresholds},
    }


def format_markdown(p):
    lines = [
        "# Láng giềng gần của embedding đồng xuất hiện và luật kết hợp",
        "",
        f"{p['n_transactions']:,} giao dịch train, {p['n_items']:,} item; tập ứng viên chung (vector khác 0 ở cả ba embedding) "
        f"gồm {p['n_common_items']:,} item. Sinh bằng `python -m src.cooc_neighbors`.",
        "",
        "Ghi chú:",
        "",
        f"- Luật: FP-Growth min_support = {p['rule_support']}, min_confidence = {p['rule_confidence']}, chỉ luật 1 item ⇒ 1 item; "
        f"mỗi cặp không thứ tự tính một lần. `top200_lift` và `top200_count` là 200 cặp có lift hoặc số đếm lớn nhất; "
        "`count_ge_23` là mọi cặp có số đếm ≥ 23.",
        "- Hạng của một cặp là hạng nhỏ hơn trong hai hướng (b trong láng giềng cosine của a, hoặc a trong láng giềng của b); "
        "hòa tính nửa số item hòa. Mọi embedding xếp hạng trên cùng tập ứng viên chung.",
        "- Đối chứng: giữ a, thay b bằng item ngẫu nhiên lấy từ các item có mặt trong tập cặp; "
        f"{p['null_repeats']} lần lặp, ghi trung bình.",
        "- Luật và embedding đồng xuất hiện cùng sinh từ phần train, nên kết quả của item2vec và SVD cho biết embedding có giữ được "
        "cấu trúc đồng xuất hiện hay không, chưa phải bằng chứng độc lập. Embedding văn bản không dùng tương tác, nên cột này cho "
        "biết láng giềng theo nội dung có trùng luật mua kèm đến đâu.",
        "",
    ]
    independent = {"item2vec": "cùng train", "svd": "cùng train"}
    for name, block in p["pairs"].items():
        lines += [
            f"## Cặp luật `{name}` ({block['n_pairs']:,} cặp, {block['n_distinct_items']:,} item khác nhau, có vector ở cả ba embedding)",
            "",
            "Mỗi ô là hit@k của embedding và, trong ngoặc, hit@k của đối chứng (b ngẫu nhiên) tính riêng cho embedding đó.",
            "",
            "| Embedding | Hạng trung vị | " + " | ".join(f"hit@{k}" for k in KS) + " |",
            "|---|---:|" + "---:|" * len(KS),
        ]
        for emb, res in block["embeddings"].items():
            tag = f" ({independent[emb]})" if emb in independent else " (không dùng tương tác)"
            lines.append(f"| {emb}{tag} | {res['median_rank']:.0f} | "
                         + " | ".join(f"{res['hit'][str(k)]:.3f} ({res['null'][str(k)]['mean']:.3f})" for k in KS) + " |")
        lines.append("")
    nb = p["neighbors"]
    lines += [
        f"## Láng giềng top-{NEIGHBOR_K} có đồng xuất hiện trong train",
        "",
        f"Truy vấn: {nb['n_query_items']:,} item có số đếm train ≥ {NEIGHBOR_MIN_TRAIN_COUNT}. "
        "Mỗi ô là tỉ lệ láng giềng top-10 có số user mua cả hai ≥ ngưỡng (trung bình theo item). Hai dòng cuối là 10 item ngẫu nhiên: "
        "đều trong tập ứng viên, và với xác suất tỉ lệ số đếm train (khớp độ phổ biến, đối chứng chặt hơn). "
        "Với item2vec và SVD, chỉ số này đo gần như đúng thứ embedding được huấn luyện để tái tạo.",
        "",
        "| Embedding | " + " | ".join(f"≥ {t} user" for t in NEIGHBOR_COOC_THRESHOLDS) + " |",
        "|---|" + "---:|" * len(NEIGHBOR_COOC_THRESHOLDS),
    ]
    for emb, res in nb["embeddings"].items():
        tag = f" ({independent[emb]})" if emb in independent else " (không dùng tương tác)"
        lines.append(f"| {emb}{tag} | " + " | ".join(f"{res['share'][str(t)]:.3f}" for t in NEIGHBOR_COOC_THRESHOLDS) + " |")
    first = next(iter(nb["embeddings"].values()))
    lines.append("| đối chứng: ngẫu nhiên đều | " + " | ".join(f"{first['null_share'][str(t)]:.4f}" for t in NEIGHBOR_COOC_THRESHOLDS) + " |")
    if first.get("null_share_popularity"):
        lines.append("| đối chứng: ngẫu nhiên theo độ phổ biến | "
                     + " | ".join(f"{first['null_share_popularity'][str(t)]:.4f}" for t in NEIGHBOR_COOC_THRESHOLDS) + " |")
    lines += [
        "",
        "## Hạn chế",
        "",
        "- Các tập cặp không độc lập: `top200_lift` chỉ gồm số item khác nhau ghi ở tiêu đề, nhiều cặp thuộc cùng một dòng sản phẩm; "
        "hit@k không kèm khoảng bất định theo item (đối chứng có min–max qua các lần lặp trong JSON).",
        "- Đối chứng của bảng cặp lấy b từ các item có mặt trong tập cặp, nên đã khớp phần nào độ phổ biến và mật độ; hit@k của đối chứng vẫn lớn "
        "ở k lớn vì tập này nhỏ.",
        "- Luật, item2vec và SVD cùng sinh từ train; kết quả của hai embedding này chưa phải bằng chứng độc lập về chất lượng gợi ý "
        "(chất lượng trên validation nằm ở `reports/cooccurrence_embeddings.md`).",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Láng giềng embedding đồng xuất hiện so với luật kết hợp (T2 23/11).")
    parser.add_argument("--interactions", type=Path, default=DEFAULT_INTERACTIONS)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--item2vec", type=Path, default=DEFAULT_ITEM2VEC)
    parser.add_argument("--svd", type=Path, default=DEFAULT_SVD)
    parser.add_argument("--text", type=Path, default=DEFAULT_TEXT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    args = parser.parse_args(argv)
    try:
        n_items = int(pd.read_csv(args.interactions, usecols=["item_id"])["item_id"].max())
        _, transactions = load_train_transactions(args.interactions, args.splits)
        matrix = build_transaction_matrix(transactions, n_items)
        raw = {"item2vec": np.load(args.item2vec), "svd": np.load(args.svd), "text (sentence-t5-base)": np.load(args.text)}
        for name, array in raw.items():
            if array.ndim != 2 or array.shape[0] != n_items:
                raise ValueError(f"embedding {name} có hình dạng {array.shape}, cần {n_items} hàng")
        prepared = {name: unit_rows(array) for name, array in raw.items()}
        common = np.logical_and.reduce([valid for _, valid in prepared.values()])
        embeddings = {name: emb for name, (emb, _) in prepared.items()}
        pair_sets, n_pairs_total = rule_pair_sets(matrix)
        cooc = cooccurrence_matrix(matrix)
        train_counts = np.asarray(matrix.sum(axis=0)).ravel()
        queries = np.flatnonzero((train_counts >= NEIGHBOR_MIN_TRAIN_COUNT) & common)
        pairs_out = {}
        for name, pairs in pair_sets.items():
            keep = common[pairs[:, 0] - 1] & common[pairs[:, 1] - 1]
            pairs = pairs[keep]
            pairs_out[name] = {
                "n_pairs": int(len(pairs)), "n_distinct_items": int(len(np.unique(pairs))), "n_pairs_dropped_no_vector": int((~keep).sum()),
                "embeddings": {emb_name: evaluate_pairs(emb, common, pairs, args.seed) for emb_name, emb in embeddings.items()},
            }
        neighbors = {"n_query_items": int(len(queries)), "embeddings": {}}
        for emb_name, emb in embeddings.items():
            neighbors["embeddings"][emb_name] = neighbor_cooccurrence(
                emb, common, cooc.tocsr(), queries, NEIGHBOR_K, NEIGHBOR_COOC_THRESHOLDS, args.seed, train_counts=train_counts)
        payload = {
            "n_transactions": int(matrix.shape[0]), "n_items": n_items, "n_common_items": int(common.sum()),
            "n_rule_pairs_total": int(n_pairs_total), "rule_support": RULE_SUPPORT, "rule_confidence": RULE_CONFIDENCE,
            "null_repeats": NULL_REPEATS, "seed": int(args.seed),
            "inputs_sha256": {"item2vec": file_sha256(args.item2vec), "svd": file_sha256(args.svd), "text": file_sha256(args.text)},
            "pairs": pairs_out, "neighbors": neighbors,
        }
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
