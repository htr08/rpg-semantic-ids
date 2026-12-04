"""Tỉ lệ phủ của luật kết hợp trên các gợi ý đúng của RPG, trước và sau nâng cấp (RQ2, kế hoạch T7 28/11).

Phụ trách: C (RQ2).

Câu hỏi: khi RPG gợi ý đúng (nhãn test nằm trong top-K), luật khai phá từ train có "giải thích" được gợi ý đó không?

Quy ước đo, dùng chung với AR-Rec (``src/ar_rec.py``):

- Luật ``X ⇒ Y`` khai phá bằng FP-Growth chỉ từ train, giới hạn ``|X ∪ Y| ≤ max_len``.
- Một user được phủ khi tồn tại luật có ``X ⊆ seen_item_ids`` của user và nhãn test ∈ ``Y``. ``seen_item_ids`` của bộ test
  gồm cả item validation, như AR-Rec. Điều kiện này không phụ thuộc mô hình.
- Gợi ý đúng là user có nhãn trong top-K của ranking, giữ item đã xem (``docs/evaluation.md``), cắt bằng ``ranked[:K]``.
- Tỉ lệ phủ các gợi ý đúng = số user vừa đúng vừa được phủ / số user đúng. Mốc so sánh là tỉ lệ phủ trên mọi user
  test (không phụ thuộc mô hình): nếu RPG chọn đúng ở nơi luật có thông tin thì tỉ lệ phủ các gợi ý đúng cao hơn mốc.
- Với hai ranking cùng seed (trước, sau), "đúng mới" là user đúng ở ranking sau mà sai ở ranking trước, "mất" là chiều ngược
  lại; tỉ lệ phủ của hai nhóm cho biết mức tăng có đi qua cặp (lịch sử, nhãn) mà luật biết hay không.

Đây không phải chạy FP-Growth trực tiếp trên tập gợi ý đúng: tập đó chỉ có một nhãn mỗi user, quá thưa để khai phá luật
riêng, nên luật được khai phá một lần từ train rồi đối chiếu với từng gợi ý đúng.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED = ROOT / "data" / "processed"
DEFAULT_OUTPUT = ROOT / "reports" / "rule_coverage.json"
DEFAULT_MARKDOWN = ROOT / "reports" / "rule_coverage.md"
# (tên, max_len, min_support, min_confidence): cấu hình AR-Rec chọn trên validation, và mức luật mạnh dùng ở RQ2.
DEFAULT_RULE_CONFIGS = (("selected", 2, 0.0001, 0.05), ("strong", 2, 0.001, 0.1))


def wilson_interval(successes, total, z=1.96):
    """Khoảng tin cậy Wilson 95% của một tỉ lệ; (None, None) khi total = 0."""
    if total <= 0:
        return None, None
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def covered_users(recommender, split):
    """Mảng bool theo thứ tự user tăng dần: nhãn nằm trong hậu quả của một luật khớp lịch sử."""
    users = sorted(split)
    covered = np.zeros(len(users), dtype=bool)
    for i, user in enumerate(users):
        covered[i] = recommender.rule_scores(split[user]["seen_item_ids"])[split[user]["target"]] > 0
    return users, covered


def hit_users(rankings, split, users, k):
    """Mảng bool theo ``users``: nhãn nằm trong ``ranked[:k]``. Ranking phải đủ user và đủ k item."""
    if set(rankings) != set(users):
        raise ValueError(f"ranking có {len(rankings)} user, bộ chia có {len(users)}; hai tập user phải trùng")
    hits = np.zeros(len(users), dtype=bool)
    for i, user in enumerate(users):
        ranked = rankings[user]
        if len(ranked) < k:
            raise ValueError(f"user {user}: ranking chỉ có {len(ranked)} item, cần ít nhất {k}")
        hits[i] = split[user]["target"] in ranked[:k]
    return hits


def rate(successes, total):
    low, high = wilson_interval(successes, total)
    return {"n": int(successes), "of": int(total), "rate": successes / total if total else None,
            "ci95": [low, high]}


def coverage_summary(hit, covered):
    """Tỉ lệ phủ trên các gợi ý đúng so với mốc (mọi user) và với các user gợi ý sai."""
    hit, covered = np.asarray(hit, dtype=bool), np.asarray(covered, dtype=bool)
    if hit.shape != covered.shape:
        raise ValueError("hit và covered phải cùng độ dài")
    n_hit = int(hit.sum())
    coverage_hits = rate(int((hit & covered).sum()), n_hit)
    coverage_all = rate(int(covered.sum()), len(covered))
    coverage_miss = rate(int((~hit & covered).sum()), int((~hit).sum()))
    ratio = (coverage_hits["rate"] / coverage_all["rate"]
             if coverage_hits["rate"] is not None and coverage_all["rate"] else None)
    return {"hits": n_hit, "hit_rate": n_hit / len(hit), "coverage_of_hits": coverage_hits,
            "coverage_of_misses": coverage_miss, "coverage_all_users": coverage_all, "hits_vs_all_ratio": ratio}


def two_proportion_p(n1, of1, n2, of2):
    """p-value hai phía của kiểm định z hai tỉ lệ (phương sai gộp); None nếu một nhóm rỗng hoặc tỉ lệ gộp là 0 hoặc 1."""
    if of1 <= 0 or of2 <= 0:
        return None
    pooled = (n1 + n2) / (of1 + of2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / of1 + 1 / of2))
    if se == 0:
        return None
    return math.erfc(abs(n1 / of1 - n2 / of2) / se / math.sqrt(2))


def compare_pair(hit_before, hit_after, covered):
    """Nhóm "đúng mới" (đúng sau, sai trước) và "mất" (đúng trước, sai sau): số user và tỉ lệ phủ."""
    hit_before, hit_after = np.asarray(hit_before, dtype=bool), np.asarray(hit_after, dtype=bool)
    covered = np.asarray(covered, dtype=bool)
    gained, lost, both = hit_after & ~hit_before, hit_before & ~hit_after, hit_before & hit_after
    groups = {name: rate(int((mask & covered).sum()), int(mask.sum()))
              for name, mask in (("gained", gained), ("lost", lost), ("both", both))}
    groups["gained_vs_lost_p"] = two_proportion_p(groups["gained"]["n"], groups["gained"]["of"],
                                                  groups["lost"]["n"], groups["lost"]["of"])
    return groups


def run_rule_coverage(recommenders, split, rankings_by_run, pairs, k):
    """Tính tỉ lệ phủ cho mỗi cấu hình luật và mỗi ranking; pairs là danh sách (trước, sau)."""
    results = {}
    for name, (recommender, mining) in recommenders.items():
        users, covered = covered_users(recommender, split)
        hits = {run: hit_users(rankings, split, users, k) for run, rankings in rankings_by_run.items()}
        results[name] = {
            "mining": mining,
            "covered_users": rate(int(covered.sum()), len(users)),
            "runs": {run: coverage_summary(hit, covered) for run, hit in hits.items()},
            "pairs": {f"{before}->{after}": compare_pair(hits[before], hits[after], covered) for before, after in pairs},
        }
    return results


def _pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def _p_text(value):
    return "—" if value is None else ("<0.001" if value < 0.001 else f"{value:.3f}")


def _fmt_rate(entry):
    if entry["rate"] is None:
        return "—"
    low, high = entry["ci95"]
    return f"{_pct(entry['rate'])} ({entry['n']}/{entry['of']}; {_pct(low)}–{_pct(high)})"


def format_markdown(result):
    lines = [
        "# Tỉ lệ phủ của luật kết hợp trên các gợi ý đúng của RPG",
        "",
        f"Bộ chia {result['split']}, top-{result['k']}, giữ item đã xem. Luật khai phá bằng FP-Growth từ train. Một user "
        "được phủ khi có luật X ⇒ Y với X ⊆ item đã thấy và nhãn ∈ Y (định nghĩa đầy đủ ở docstring `src/rule_coverage.py`). "
        "Khoảng trong ngoặc là khoảng tin cậy Wilson 95% của một tỉ lệ; các user dùng chung luật nên khoảng này và p-value "
        "(kiểm định z hai tỉ lệ, chưa hiệu chỉnh đa so sánh) chỉ mang tính mô tả. Cặp hai checkpoint cùng cấu hình khác seed "
        "(ví dụ main_s42:main_s43) cho biết mức chênh lệch do đổi seed thuần túy. Sinh bởi `python -m src.rule_coverage`.",
        "",
    ]
    for name, level in result["rule_sets"].items():
        mining = level["mining"]
        lines += [
            f"## Luật `{name}` (max_len {mining['max_len']}, min_support {mining['min_support']}, "
            f"min_confidence {mining['min_confidence']}; {mining['n_rules']} luật)",
            "",
            f"Mốc: {_fmt_rate(level['covered_users'])} user test có nhãn nằm trong hậu quả của luật khớp lịch sử.",
            "",
            "| Ranking | Số user đúng | Hit@K | Phủ trên gợi ý đúng | Phủ trên user sai | Tỉ số: đúng / mọi user |",
            "|---|---:|---:|---|---|---:|",
        ]
        for run, s in level["runs"].items():
            ratio = "—" if s["hits_vs_all_ratio"] is None else f"{s['hits_vs_all_ratio']:.2f}"
            lines.append(f"| {run} | {s['hits']} | {_pct(s['hit_rate'])} | {_fmt_rate(s['coverage_of_hits'])} "
                         f"| {_fmt_rate(s['coverage_of_misses'])} | {ratio} |")
        if level["pairs"]:
            lines += ["", "Cặp (trước → sau), tỉ lệ phủ theo nhóm user:", "",
                      "| Cặp | Đúng mới | Mất | Đúng ở cả hai | p (đúng mới so với mất) |",
                      "|---|---|---|---|---:|"]
            for pair, groups in level["pairs"].items():
                lines.append(f"| {pair} | {_fmt_rate(groups['gained'])} | {_fmt_rate(groups['lost'])} "
                             f"| {_fmt_rate(groups['both'])} | {_p_text(groups['gained_vs_lost_p'])} |")
        lines.append("")
    if result.get("rankings"):
        lines += ["## Ranking đầu vào", "", "| Ranking | File | SHA-256 |", "|---|---|---|"]
        lines += [f"| {run} | `{info['file']}` | `{info['sha256']}` |" for run, info in result["rankings"].items()]
        lines.append("")
    return "\n".join(lines) + "\n"


def _parse_named(specs, what):
    named = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path or name in named:
            raise ValueError(f"{what} phải có dạng tên=đường_dẫn và tên không trùng, nhận {spec!r}")
        named[name] = Path(path)
    return named


def _parse_pairs(specs, names):
    pairs = []
    for spec in specs:
        before, sep, after = spec.partition(":")
        if not sep or before not in names or after not in names or before == after:
            raise ValueError(f"--pair phải có dạng trước:sau với hai tên ranking khác nhau, nhận {spec!r}")
        pairs.append((before, after))
    return pairs


def main(argv=None):
    from src.ar_rec import build_recommender, check_split_file
    from src.evaluate import load_rankings, load_split
    from src.semantic_alignment import file_sha256

    parser = argparse.ArgumentParser(description="Tỉ lệ phủ của luật kết hợp trên các gợi ý đúng của RPG (T7 28/11).")
    parser.add_argument("--rankings", nargs="+", required=True, metavar="TÊN=FILE",
                        help="ranking JSONL {user_id, ranked_items}, ví dụ main_s42=rankings/main_s42.jsonl")
    parser.add_argument("--pair", nargs="*", default=[], metavar="TRƯỚC:SAU", help="ví dụ main_s42:hyb_s42")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--splits", type=Path, default=ROOT / "data" / "splits" / "leave_last_out.csv")
    parser.add_argument("--rule-config", nargs="*", default=None, metavar="TÊN:max_len:min_support:min_confidence",
                        help="mặc định: selected:2:0.0001:0.05 và strong:2:0.001:0.1")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    args = parser.parse_args(argv)
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    try:
        if args.k < 1:
            raise ValueError("--k phải >= 1")
        configs = DEFAULT_RULE_CONFIGS
        if args.rule_config:
            configs = []
            for spec in args.rule_config:
                name, max_len, support, confidence = spec.split(":")
                configs.append((name, int(max_len), float(support), float(confidence)))
            if len({c[0] for c in configs}) != len(configs):
                raise ValueError("tên cấu hình luật không được trùng")
        named = _parse_named(args.rankings, "--rankings")
        pairs = _parse_pairs(args.pair, named)
        interactions = args.processed_dir / "interactions.csv"
        check_split_file(args.processed_dir / f"{args.split}.jsonl", args.split, interactions, args.splits)
        split = load_split(args.processed_dir / f"{args.split}.jsonl")
        rankings = {name: load_rankings(path) for name, path in named.items()}
        n_items = None
        recommenders = {}
        for name, max_len, support, confidence in configs:
            recommender, mining = build_recommender(interactions, args.splits, args.processed_dir / "train_sequences.jsonl",
                                                    support, confidence, max_len)
            n_items = mining["n_items"]
            mining.update({"max_len": max_len, "min_support": support, "min_confidence": confidence})
            recommenders[name] = (recommender, mining)
        for run, by_user in rankings.items():
            bad = [i for ranked in by_user.values() for i in ranked if i > n_items]
            if bad:
                raise ValueError(f"ranking {run} có item_id {max(bad)} ngoài 1..{n_items}")
        result = {"split": args.split, "k": args.k,
                  "rankings": {name: {"file": path.name, "sha256": file_sha256(path)} for name, path in named.items()},
                  "rule_sets": run_rule_coverage(recommenders, split, rankings, pairs, args.k)}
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
