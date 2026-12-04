"""Đo lại độ khớp luật mua kèm ↔ semantic ID trên ID lai ``hyb`` (nâng cấp chính, RQ2).

Phụ trách: C (RQ2, kế hoạch T6 27/11).

Câu hỏi: trong các cặp item của luật lift cao nhất (cùng 200 cặp cho mọi biến thể), tỉ lệ cặp có nhiều token chung
(≥ t, t là số nhỏ nhất để không quá 5% cặp ngẫu nhiên đạt) tăng bao nhiêu khi đổi từ ID chỉ dùng văn bản (OPQ, PQ) sang
ID lai (24 mã văn bản + 8 mã hành vi)?

Biến thể:

- ``opq``, ``pq``: ID chỉ dùng văn bản (32 vị trí).
- ``hyb``: 32 vị trí; ``hyb_text`` là 24 vị trí đầu (trùng 24 mã đầu của PQ), ``hyb_behavior`` là 8 vị trí cuối.
- ``hybshuf``: ``hyb`` với khối 8 mã hành vi xáo giữa các item (``behavior_ids.shuffle_block``), mốc đối chứng cho
  phần đo trên khối hành vi; ``hybshuf_behavior`` là 8 vị trí cuối của nó.

Giới hạn: khối hành vi của ``hyb`` được tạo từ SVD của ma trận đồng xuất hiện trên phần train, đúng nguồn dữ liệu sinh
luật. Độ khớp trên khối này vì vậy tăng một phần do cách tạo, chưa phải bằng chứng ID mới dự đoán tốt hơn; bằng chứng đó
nằm ở kết quả RPG trên test (``reports/behavior/``) và ở ``src/rule_coverage.py``.
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from src.semantic_alignment import (
    DEFAULT_ID_MAPPING,
    file_sha256,
    load_item_order,
    load_semantic_ids,
    null_threshold,
    overlap_summary,
    permutation_test,
    random_item_pairs,
    rule_pairs,
    select_top_pairs,
    shared_token_counts,
    verify_row_order,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports" / "hybrid_alignment.json"
DEFAULT_MARKDOWN = ROOT / "reports" / "hybrid_alignment.md"
N_BEHAVIOR = 8
BASELINES = ("opq", "pq")


def build_variants(opq, pq, hyb, hybshuf, n_behavior=N_BEHAVIOR):
    """Dict tên → ma trận ID (cắt cột theo khối). Kiểm ``hyb`` đúng cấu trúc trước khi đo."""
    shapes = {name: a.shape for name, a in (("opq", opq), ("pq", pq), ("hyb", hyb), ("hybshuf", hybshuf))}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"các ID phải cùng hình dạng, nhận {shapes}")
    n_text = hyb.shape[1] - n_behavior
    if n_text < 1:
        raise ValueError("số mã hành vi phải nhỏ hơn số vị trí")
    if not np.array_equal(hyb[:, :n_text], pq[:, :n_text]):
        raise ValueError(f"{n_text} mã văn bản của hyb phải trùng {n_text} mã đầu của PQ")
    if not np.array_equal(hybshuf[:, :n_text], hyb[:, :n_text]):
        raise ValueError("hybshuf phải giữ nguyên các mã văn bản của hyb")
    if not np.array_equal(np.sort(hybshuf[:, n_text:], axis=0), np.sort(hyb[:, n_text:], axis=0)):
        raise ValueError("khối hành vi của hybshuf phải là hoán vị hàng của khối hyb")
    return {
        "opq": opq, "pq": pq, "hyb": hyb, "hyb_text": hyb[:, :n_text], "hyb_behavior": hyb[:, n_text:],
        "hybshuf": hybshuf, "hybshuf_behavior": hybshuf[:, n_text:],
    }


def variant_alignment(ids, pairs, n_null, n_perm, seed):
    """Đo một biến thể: ngưỡng t từ cặp ngẫu nhiên của chính biến thể, rồi so cặp luật và hoán vị hàng ID."""
    counts = shared_token_counts(ids, pairs)
    null = shared_token_counts(ids, random_item_pairs(np.arange(1, len(ids) + 1), n_null, seed))
    threshold = null_threshold(null)
    summary = overlap_summary(counts, null, threshold)
    summary["n_positions"] = int(ids.shape[1])
    summary["permutation"] = permutation_test(ids, pairs, threshold, n_perm, seed)
    return summary


def component_split(ids, pairs):
    """Tách các cặp item (trong tập item của luật) theo cụm mua kèm = thành phần liên thông của đồ thị cặp luật.

    "Cùng cụm" không tính chính các cặp luật, để số token chung trong cụm không chỉ lặp lại độ khớp của cặp luật.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(int(a))] = find(int(b))
    every = np.array(list(combinations(sorted(parent), 2)), dtype=np.int64)
    rule = {frozenset((int(a), int(b))) for a, b in pairs}
    is_rule = np.array([frozenset((int(a), int(b))) in rule for a, b in every], dtype=bool)
    same = np.array([find(int(a)) == find(int(b)) for a, b in every], dtype=bool)
    counts = shared_token_counts(ids, every)

    def mean(mask):
        return float(counts[mask].mean()) if mask.any() else None

    total = int(counts.sum())
    return {
        "n_components": len({find(x) for x in list(parent)}),
        "same_non_rule_mean": mean(same & ~is_rule),
        "different_mean": mean(~same),
        "same_pair_share": float(same.mean()),
        "same_code_share": float(counts[same].sum() / total) if total else None,
    }


def run_hybrid_alignment(variants, matrix, supports, min_confidence, top_n, n_null, n_perm, seed):
    """Một mức min_support → cùng bộ cặp luật cho mọi biến thể."""
    levels, previous = [], None
    for support in supports:
        rules, n_available = select_top_pairs(matrix, support, min_confidence, top_n)
        level = {"min_support": support, "min_confidence": min_confidence, "top_n": top_n,
                 "n_unique_pairs_available": n_available, "n_pairs_used": int(len(rules))}
        if not rules.empty:
            pairs = rule_pairs(rules)
            level["n_items_in_pairs"] = int(len(np.unique(pairs)))
            level["count_min"] = int(rules["count"].min())
            level["lift_min"] = float(rules["lift"].min())
            current = {frozenset(map(int, pair)) for pair in pairs}
            if previous is not None:
                level["n_pairs_shared_with_previous"] = len(current & previous)
            previous = current
            if "hyb_behavior" in variants:
                level["behavior_components"] = component_split(variants["hyb_behavior"], pairs)
            level["variants"] = {name: variant_alignment(ids, pairs, n_null, n_perm, seed)
                                 for name, ids in variants.items()}
        levels.append(level)
    return {"n_items": int(next(iter(variants.values())).shape[0]), "n_transactions": int(matrix.shape[0]),
            "n_null_pairs": int(n_null), "seed": int(seed), "levels": levels}


def _pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def _p(value):
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def format_markdown(result):
    lines = [
        "# Độ khớp luật mua kèm ↔ semantic ID: ID lai so với ID chỉ dùng văn bản",
        "",
        f"{result['n_items']} item, luật sinh từ {result['n_transactions']} giao dịch train (một item ⇒ một item, "
        "mỗi cặp tính một lần, xếp theo lift giảm dần). Mọi biến thể dùng cùng bộ cặp luật. Ngưỡng t của từng biến thể là "
        f"số token chung nhỏ nhất để không quá 5% trong {result['n_null_pairs']} cặp ngẫu nhiên của chính biến thể đó đạt; "
        "vì vậy t và số vị trí khác nhau giữa các biến thể, nên so sánh chính là cột tỉ lệ ≥ t của luật so với cặp "
        "ngẫu nhiên của cùng biến thể. p-value lấy từ kiểm định hoán vị hàng ID giữa các item có mặt trong cặp "
        "(giữ nguyên bậc từng item). Sinh bởi `python -m src.hybrid_alignment`.",
        "",
        "Khối hành vi của `hyb` sinh từ SVD của ma trận đồng xuất hiện trên phần train, cùng nguồn sinh luật, nên độ khớp "
        "trên khối đó tăng một phần do cách tạo; bảng này không dùng để kết luận ID lai gợi ý tốt hơn. `hybshuf` là hàng "
        "đối chứng: cùng khối đã xáo giữa các item. Với `hyb`, tỉ lệ khi hoán vị hàng ID giữa các item trong cặp vẫn "
        "cao hơn hẳn OPQ và PQ: các item xuất hiện trong luật mạnh có mã hành vi giống nhau ngay cả khi ghép sai cặp "
        "(các cặp ngẫu nhiên trong tập item của luật mức 0,0005 chia sẻ trung bình 1,44 trên 8 mã hành vi, còn cặp ngẫu nhiên "
        "giữa 84 item phổ biến nhất chỉ 0,11 và toàn catalog 0,04, nên độ phổ biến không giải thích được; "
        "phần lớn mã chung đến từ các cặp cùng cụm mua kèm, xem dòng theo cụm ở từng mức). Vì vậy mức tăng so với hoán vị "
        "nhỏ hơn mức tăng so với cặp ngẫu nhiên toàn catalog.",
        "",
    ]
    for level in result["levels"]:
        lines += [f"## min_support = {level['min_support']}", ""]
        if "variants" not in level:
            lines += ["Không có luật nào thỏa ngưỡng.", ""]
            continue
        shared = level.get("n_pairs_shared_with_previous")
        overlap = "" if shared is None else f", trùng {shared} cặp với mức min_support liền trước"
        lift = f", lift nhỏ nhất {level['lift_min']:.0f}" if "lift_min" in level else ""
        lines += [
            f"{level['n_pairs_used']} cặp dùng / {level['n_unique_pairs_available']} có sẵn, "
            f"{level['n_items_in_pairs']} item, count nhỏ nhất {level['count_min']}"
            f"{lift}{overlap}.",
            "",
            "| Biến thể | Vị trí | t | Trung bình token chung: luật / ngẫu nhiên / hoán vị | Tỉ lệ ≥ 1: luật / ngẫu nhiên "
            "| Tỉ lệ ≥ t: luật / ngẫu nhiên / hoán vị | p trung bình | p tỉ lệ ≥ t |",
            "|---|---:|---:|---|---|---|---:|---:|",
        ]
        for name, v in level["variants"].items():
            perm = v["permutation"]
            lines.append(
                f"| {name} | {v['n_positions']} | {v['threshold']} "
                f"| {v['mean_shared']:.3f} / {v['null_mean_shared']:.3f} / {perm['permuted_mean_shared']:.3f} "
                f"| {_pct(v['rate_by_threshold']['1'])} / {_pct(v['null_rate_by_threshold']['1'])} "
                f"| {_pct(v['rate_at_threshold'])} / {_pct(v['null_rate_at_threshold'])} / "
                f"{_pct(perm['permuted_rate_at_threshold'])} "
                f"| {_p(perm['p_value_mean'])} | {_p(perm['p_value_rate'])} |"
            )
        split = level.get("behavior_components")
        if split and split["same_non_rule_mean"] is not None and split["different_mean"] is not None:
            lines += ["", f"Khối hành vi theo cụm mua kèm ({split['n_components']} thành phần liên thông của đồ thị cặp luật): "
                      f"cặp item cùng cụm, không tính cặp luật, chung trung bình {split['same_non_rule_mean']:.2f} mã; cặp khác "
                      f"cụm {split['different_mean']:.2f}. Cặp cùng cụm (gồm cặp luật) chiếm {_pct(split['same_pair_share'])} "
                      f"số cặp nhưng {_pct(split['same_code_share'])} số mã chung."]
        lines += ["", "Chênh lệch tỉ lệ ≥ t của luật (điểm phần trăm), `hyb` trừ biến thể khác:", "",
                  "| So với | Δ tỉ lệ ≥ t | Δ trung bình token chung |", "|---|---:|---:|"]
        hyb = level["variants"]["hyb"]
        for other in ("opq", "pq", "hybshuf"):
            v = level["variants"][other]
            lines.append(f"| {other} | {100 * (hyb['rate_at_threshold'] - v['rate_at_threshold']):+.1f} "
                         f"| {hyb['mean_shared'] - v['mean_shared']:+.3f} |")
        lines.append("")
    lines += ["## Đầu vào", "", "| Đầu vào | File | SHA-256 |", "|---|---|---|"]
    lines += [f"| {name} | `{info['file']}` | `{info['sha256']}` |" for name, info in result["inputs"].items()]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Độ khớp luật ↔ semantic ID của ID lai so với OPQ và PQ (T6 27/11).")
    parser.add_argument("--opq", type=Path, default=ROOT / "data" / "processed" / "semantic_ids.npy")
    parser.add_argument("--pq", type=Path, required=True, help="semantic_ids_pq.npy bản dùng để train (khớp ID_MANIFEST)")
    parser.add_argument("--hyb", type=Path, required=True, help="semantic_ids_hyb.npy")
    parser.add_argument("--hyb-sem-ids", type=Path, default=None,
                        help="hyb_*.sem_ids {asin: mã} để kiểm thứ tự hàng của hyb theo id_mapping.json")
    parser.add_argument("--behavior-codes", type=int, default=N_BEHAVIOR)
    parser.add_argument("--shuffle-seed", type=int, default=42, help="seed của hybshuf (như ID_MANIFEST.json)")
    parser.add_argument("--supports", type=float, nargs="+", default=[0.0005, 0.001, 0.002])
    parser.add_argument("--min-confidence", type=float, default=0.1)
    parser.add_argument("--top", type=int, default=200)
    parser.add_argument("--null-pairs", type=int, default=100_000)
    parser.add_argument("--permutations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    args = parser.parse_args(argv)
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    try:
        from src.behavior_ids import shuffle_block
        from src.patterns import (DEFAULT_INTERACTIONS, DEFAULT_ITEMS, DEFAULT_SPLITS, build_transaction_matrix,
                                  load_train_transactions)

        asins = load_item_order(DEFAULT_ID_MAPPING, DEFAULT_ITEMS)
        n_items = len(asins)
        opq, pq, hyb = (load_semantic_ids(path, n_items) for path in (args.opq, args.pq, args.hyb))
        if args.hyb_sem_ids:
            verify_row_order(hyb, asins, args.hyb_sem_ids)
        hybshuf = shuffle_block(hyb, args.behavior_codes, args.shuffle_seed)
        variants = build_variants(opq, pq, hyb, hybshuf, args.behavior_codes)
        _, transactions = load_train_transactions(DEFAULT_INTERACTIONS, DEFAULT_SPLITS)
        matrix = build_transaction_matrix(transactions, n_items)
        result = run_hybrid_alignment(variants, matrix, args.supports, args.min_confidence, args.top,
                                      args.null_pairs, args.permutations, args.seed)
        files = [("opq", args.opq), ("pq", args.pq), ("hyb", args.hyb), ("id_mapping", DEFAULT_ID_MAPPING),
                 ("items", DEFAULT_ITEMS), ("interactions", DEFAULT_INTERACTIONS), ("splits", DEFAULT_SPLITS)]
        if args.hyb_sem_ids:
            files.append(("hyb_sem_ids", args.hyb_sem_ids))
            result["hyb_row_order"] = "verified"
        result["hybshuf"] = {"derived": f"shuffle_block(hyb, {args.behavior_codes}, seed={args.shuffle_seed})"}
        result["inputs"] = {name: {"file": path.name, "sha256": file_sha256(path)} for name, path in files}
        for path in (args.output, args.markdown):
            path.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        args.markdown.write_text(format_markdown(result), encoding="utf-8")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"Error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {args.output} and {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
