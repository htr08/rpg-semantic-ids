import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from src.patterns import count_ordered_pairs
from src.sequence_order import (benjamini_hochberg, binomial_two_sided, directed_rules, direction_stats,
                                expected_dominant_fraction, item_events, label_same_day_mask, pair_review_medians,
                                predictive_comparison, undirected_pairs)

DAY = 86400


def toy():
    """User 1: 1,2,3 (ngày 0, 1, 1); user 2: 1,2 (ngày 0, 2); user 3: 2,1 (ngày 0, 1); user 4: 1,3 cùng ngày 5."""
    sequences = [np.array([1, 2, 3]), np.array([1, 2]), np.array([2, 1]), np.array([1, 3])]
    timestamps = [np.array([0, DAY, DAY]), np.array([0, 2 * DAY]), np.array([0, DAY]), np.array([5 * DAY, 5 * DAY])]
    return sequences, timestamps


def crowd(first_user, time, n=12):
    """Sự kiện của một item: n user (không thuộc cặp đang xét) cùng review ở mốc `time`."""
    return np.arange(first_user, first_user + n), np.full(n, time)


def test_undirected_pairs_merges_both_directions_and_strict_counts():
    sequences, timestamps = toy()
    table = undirected_pairs(count_ordered_pairs(sequences, timestamps, 3)).set_index(["lo", "hi"])
    columns = ["ab", "ba", "ab_strict", "ba_strict"]
    assert table.loc[(1, 2), columns].tolist() == [2, 1, 2, 1]
    assert table.loc[(1, 3), columns].tolist() == [2, 0, 1, 0]  # user 4 trùng ngày nên không tính vào bản chặt
    assert table.loc[(2, 3), columns].tolist() == [1, 0, 0, 0]  # user 1: 2 và 3 cùng ngày


def test_item_events_and_pair_medians_exclude_shared_users():
    sequences, timestamps = toy()
    events = item_events(sequences, timestamps)
    assert sorted(events) == [1, 2, 3]
    users, times = events[1]
    assert users.tolist() == [0, 1, 2, 3] and times.tolist() == [0, 0, DAY, 5 * DAY]
    # Item 1 và 3 cùng có ở user 0 và 3; còn lại item 1 có user 1, 2 (mốc 0, DAY), item 3 không còn user nào.
    lo, hi = pair_review_medians(events, 1, 3, min_users=1)
    assert np.isnan(lo) and np.isnan(hi)
    # Item 1 và 2 cùng có ở user 0, 1, 2; item 1 còn user 3 (5 ngày), item 2 không còn user.
    assert all(np.isnan(v) for v in pair_review_medians(events, 1, 2, min_users=1))
    extra = events | {4: (np.array([7, 8, 9]), np.array([10.0, 20.0, 30.0])), 5: (np.array([9, 10]), np.array([100.0, 200.0]))}
    assert pair_review_medians(extra, 4, 5, min_users=1) == (15.0, 200.0)  # user 9 có cả hai nên bị loại
    assert all(np.isnan(v) for v in pair_review_medians(extra, 4, 5, min_users=2))  # item 5 chỉ còn 1 user


def test_binomial_p_value_and_expected_fraction_match_enumeration():
    assert binomial_two_sided(np.array([5, 10]), np.array([10, 10])).tolist() == pytest.approx([1.0, 2 * 0.5 ** 10])
    for total in (5, 12, 23):
        direct = sum(binom.pmf(x, total, 0.5) for x in range(total + 1) if max(x, total - x) / total >= 0.8 - 1e-12)
        assert expected_dominant_fraction(np.array([total])) == pytest.approx(direct)


def test_benjamini_hochberg_matches_step_up_rule():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.2])
    assert benjamini_hochberg(p, q=0.05).tolist() == [True, True, False, False, False]
    # Bước tăng dần: 0,026 vượt ngưỡng riêng (0,025) nhưng được giữ vì 0,036 đạt ngưỡng của hạng 3 (0,0375).
    assert benjamini_hochberg(np.array([0.012, 0.026, 0.036, 0.04]), q=0.05).tolist() == [True, True, True, True]
    assert benjamini_hochberg(np.array([0.04, 0.9]), q=0.05).tolist() == [False, False]
    assert benjamini_hochberg(np.array([])).size == 0


def test_direction_stats_detects_asymmetry_and_time_stratum():
    table = pd.DataFrame({"lo": [1, 3], "hi": [2, 4], "ab": [60, 30], "ba": [0, 30], "ab_strict": [60, 30], "ba_strict": [0, 30]})
    # Cặp (1, 2): hai item cách nhau 400 ngày; cặp (3, 4): cách nhau 10 ngày; user 100 và 101 không thuộc cặp nào.
    events = {1: crowd(100, 0.0), 2: crowd(200, 400.0 * DAY), 3: crowd(300, 0.0), 4: crowd(400, 10.0 * DAY)}
    stats = direction_stats(table, events, min_count=20, strict=True)
    assert stats["n_pairs"] == 2 and stats["significant_bh"] == 1
    assert stats["share_ge_threshold"] == 0.5 and stats["significant_follow_item_time"] == 1.0
    far = [s for s in stats["strata"] if s["gap_days"][0] == 365.0][0]
    assert far["n_pairs"] == 1 and far["significant"] == 1
    assert direction_stats(table, events, min_count=1000, strict=True) == {"n_pairs": 0}


def rules_dict(rules):
    return {(next(iter(a)), next(iter(c))): (conf, lift) for a, c, conf, lift in
            zip(rules["antecedents"], rules["consequents"], rules["confidence"], rules["lift"])}


def one_pair_table():
    return pd.DataFrame({"lo": [1], "hi": [2], "ab": [8], "ba": [2], "ab_strict": [6], "ba_strict": [2]})


def test_directed_rules_modes_share_eligibility_and_differ_in_weight():
    table, counts = one_pair_table(), np.array([0, 10, 20])
    approx = pytest.approx

    def run(mode, **kwargs):
        return rules_dict(directed_rules(table, counts, 100, mode, 3, min_confidence=kwargs.get("min_confidence", 0.0)))

    assert run("unordered") == {(1, 2): (approx(1.0), approx(5.0)), (2, 1): (approx(0.5), approx(5.0))}
    assert run("forward") == {(1, 2): (approx(0.8), approx(4.0)), (2, 1): (approx(0.1), approx(1.0))}
    assert run("reverse") == {(1, 2): (approx(0.2), approx(1.0)), (2, 1): (approx(0.4), approx(4.0))}
    assert run("forward_strict") == {(1, 2): (approx(0.6), approx(3.0)), (2, 1): (approx(0.1), approx(1.0))}
    # min_confidence áp lên confidence không thứ tự, nên mọi chế độ giữ cùng tập luật ứng viên: 2 ⇒ 1 (0,5) bị loại ở ngưỡng 0,6.
    for mode in ("unordered", "forward", "reverse", "forward_strict"):
        assert list(run(mode, min_confidence=0.6)) == [(1, 2)]
    # Trọng số 0 bị bỏ: hướng chưa từng xảy ra không có luật; số đếm dưới ngưỡng thì cả cặp bị bỏ.
    table["ba"] = 0
    assert list(rules_dict(directed_rules(table, counts, 100, "forward", 3, min_confidence=0.0))) == [(1, 2)]
    assert directed_rules(table, counts, 100, "unordered", 9, min_confidence=0.0).empty
    with pytest.raises(ValueError):
        directed_rules(table, counts, 100, "other", 3)


def test_direction_stats_reports_pairs_against_item_time():
    table = pd.DataFrame({"lo": [1], "hi": [2], "ab": [40], "ba": [0], "ab_strict": [40], "ba_strict": [0]})
    # lo đứng trước hi trong mua, nhưng hi có mốc review trung vị sớm hơn: hướng không theo thời gian item.
    events = {1: crowd(100, 400.0 * DAY), 2: crowd(200, 0.0)}
    stats = direction_stats(table, events, min_count=10, strict=True)
    assert stats["significant_bh"] == 1 and stats["significant_follow_item_time"] == 0.0
    assert stats["gap_unknown_pairs"] == 0


def test_predictive_comparison_orders_forward_between_unordered_and_reverse():
    # Cặp (1, 2): 5 user mua 1 rồi 2, không user nào mua ngược lại. Hai user validation: (seen 1, nhãn 2) và (seen 2, nhãn 1).
    table = pd.DataFrame({"lo": [1], "hi": [2], "ab": [5], "ba": [0], "ab_strict": [5], "ba_strict": [0]})
    counts = np.array([0, 10, 10, 10, 10])
    split = {1: {"target": 2, "seen_item_ids": [1]}, 2: {"target": 1, "seen_item_ids": [2]}}
    pop_order = np.array([3, 4, 1, 2])
    with pytest.warns(UserWarning):
        result = predictive_comparison(table, counts, 100, 4, pop_order, split)
    models = result["3"]["models"]
    assert models["unordered"]["ndcg@10"] == pytest.approx(1.0)
    # thuận: user 1 có luật 1 ⇒ 2 (hạng 1); user 2 không có luật nên theo Popularity (nhãn 1 ở hạng 3).
    assert models["forward"]["ndcg@10"] == pytest.approx((1.0 + 1 / np.log2(4)) / 2)
    # ngược: user 2 có luật 2 ⇒ 1 (hạng 1); user 1 theo Popularity (nhãn 2 ở hạng 4).
    assert models["reverse"]["ndcg@10"] == pytest.approx((1 / np.log2(5) + 1.0) / 2)
    assert result["3"]["paired_ndcg@10"]["forward − reverse"]["n_users"] == 2
    with pytest.warns(UserWarning):
        grouped = predictive_comparison(table, counts, 100, 4, pop_order, split, {"cả hai": np.array([True, True])})
    sub = grouped["3"]["paired_ndcg@10"]["forward − unordered, cả hai"]
    assert sub["n_users"] == 2
    assert sub["mean_diff"] == pytest.approx(grouped["3"]["paired_ndcg@10"]["forward − unordered"]["mean_diff"])
    # Ngưỡng 12 loại cả cặp nên mọi biến thể trùng nhau (chỉ Popularity).
    assert len({round(m["ndcg@10"], 12) for m in result["12"]["models"].values()}) == 1


def test_label_same_day_mask(tmp_path):
    interactions = tmp_path / "interactions.csv"
    interactions.write_text("timestamp\n10\n20\n20\n5\n6\n6\n", encoding="utf-8")
    splits = tmp_path / "splits.csv"
    # user 1: train = dòng 0-1, validation = dòng 2 (cùng timestamp 20 với dòng 1); user 2: train = dòng 3, validation = dòng 4.
    splits.write_text("user_id,validation_index\n1,2\n2,4\n", encoding="utf-8")
    assert label_same_day_mask(interactions, splits, [1, 2]).tolist() == [True, False]
