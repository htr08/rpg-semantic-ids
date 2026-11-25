# AR-Rec so với ItemKNN

Cùng bộ chia leave-last-out, toàn catalog, giữ item đã xem (`exclude_seen = false`), cùng bộ chấm `src/evaluate.py`. Sinh bằng `python -m src.arrec_vs_itemknn`.

- AR-Rec: luật 1 item ⇒ 1 item, min_support = 0.0001, min_confidence = 0.05; cấu hình chọn trên validation trong lưới 105 cấu hình (`reports/ar_rec_sweep.md`), điểm = max(confidence × lift), bổ sung Popularity.
- ItemKNN (mặc định): cosine item–item trên ma trận nhị phân của train, k = 100, shrink = 0, cài lại theo RecBole để có ranking từng user. Sai khác tối đa với số RecBole đã lưu: validation 0.0e+00, test 0.0e+00.
- ItemKNN (chọn trên validation): lưới k ∈ {50, 100, 200} × shrink ∈ {0, 10, 50, 100, 200}, tiêu chí NDCG@10 giữ item đã xem như AR-Rec; chọn k = 50, shrink = 50. Bản mặc định chưa được chọn, nên so AR-Rec với riêng bản này đặt một mô hình đã chọn cạnh một mô hình chưa chọn.
- ItemKNN dùng `history` (tối đa 50 item gần nhất, như baseline của B); AR-Rec dùng `seen_item_ids` đầy đủ (khác nhau ở 136 / 22.363 user validation).
- Kiểm định: t-test một mẫu trên hiệu NDCG@10 theo user (AR-Rec − ItemKNN), hai phía, CI 95% theo xấp xỉ chuẩn. Chỉ kiểm định trên test được coi là ước lượng không thiên lệch; trên validation cả AR-Rec lẫn ItemKNN (chọn) đã được chọn bằng chính tập này.

## Lưới ItemKNN trên validation

| k | shrink | Recall@10 | NDCG@10 |
|---:|---:|---:|---:|
| 50 | 0 | 0.0551 | 0.0299 |
| 50 | 10 | 0.0680 | 0.0363 |
| 50 | 50 | 0.0722 | 0.0387 **(chọn)** |
| 50 | 100 | 0.0718 | 0.0384 |
| 50 | 200 | 0.0719 | 0.0385 |
| 100 | 0 | 0.0559 | 0.0298 |
| 100 | 10 | 0.0666 | 0.0355 |
| 100 | 50 | 0.0707 | 0.0383 |
| 100 | 100 | 0.0710 | 0.0381 |
| 100 | 200 | 0.0713 | 0.0383 |
| 200 | 0 | 0.0556 | 0.0296 |
| 200 | 10 | 0.0667 | 0.0355 |
| 200 | 50 | 0.0702 | 0.0381 |
| 200 | 100 | 0.0700 | 0.0379 |
| 200 | 200 | 0.0709 | 0.0381 |

## validation

| Mô hình | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | Coverage@10 | Long-tail@10 |
|---|---:|---:|---:|---:|---:|---:|
| ItemKNN (mặc định) | 0.0359 | 0.0559 | 0.0234 | 0.0298 | 0.987 | 0.728 |
| ItemKNN (chọn trên validation) | 0.0469 | 0.0722 | 0.0306 | 0.0387 | 0.981 | 0.374 |
| AR-Rec | 0.0455 | 0.0698 | 0.0294 | 0.0373 | 0.235 | 0.108 |

Trùng top-10 với AR-Rec (trung bình theo user): ItemKNN (mặc định) 0.206, ItemKNN (chọn trên validation) 0.388. AR-Rec có luật khớp cho 91.9% user; trung bình 7.21 item từ luật trong top-10.

## test

| Mô hình | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | Coverage@10 | Long-tail@10 |
|---|---:|---:|---:|---:|---:|---:|
| ItemKNN (mặc định) | 0.0266 | 0.0444 | 0.0174 | 0.0232 | 0.984 | 0.725 |
| ItemKNN (chọn trên validation) | 0.0334 | 0.0548 | 0.0217 | 0.0285 | 0.978 | 0.351 |
| AR-Rec | 0.0357 | 0.0562 | 0.0244 | 0.0310 | 0.235 | 0.123 |

| Hiệu | Chỉ số | Trung bình | CI 95% | p | Thắng / hòa / thua |
|---|---|---:|---|---:|---|
| AR-Rec − ItemKNN (mặc định) | ndcg@10 | +0.0078 | [+0.0061, +0.0094] | 1.05e-20 | 927 / 20,841 / 595 |
| AR-Rec − ItemKNN (chọn trên validation) | ndcg@10 | +0.0024 | [+0.0009, +0.0040] | 2.26e-03 | 771 / 20,840 / 752 |
| AR-Rec − ItemKNN (mặc định) | recall@10 | +0.0118 | [+0.0089, +0.0147] | 2.62e-15 | 690 / 21,247 / 426 |
| AR-Rec − ItemKNN (chọn trên validation) | recall@10 | +0.0014 | [-0.0012, +0.0041] | 2.95e-01 | 483 / 21,429 / 451 |

Trùng top-10 với AR-Rec (trung bình theo user): ItemKNN (mặc định) 0.209, ItemKNN (chọn trên validation) 0.404. AR-Rec có luật khớp cho 94.8% user; trung bình 7.78 item từ luật trong top-10.
