# AR-Rec so với ItemKNN

Cùng bộ chia leave-last-out, toàn catalog, giữ item đã xem (`exclude_seen = false`), cùng bộ chấm `src/evaluate.py`. Sinh bằng `python -m src.arrec_vs_itemknn`.

- AR-Rec: luật 1 item ⇒ 1 item, min_support = 0.0001, min_confidence = 0.05; cấu hình chọn trên validation trong lưới 105 cấu hình (`reports/ar_rec_sweep.md`), điểm = max(confidence × lift), bổ sung Popularity.
- ItemKNN (mặc định): cosine item–item trên ma trận nhị phân của train, k = 100, shrink = 0, cài lại theo RecBole để có ranking từng user. Sai khác tối đa với số RecBole đã lưu: validation 0.0e+00, test 0.0e+00.
- ItemKNN (chọn trên validation): lưới k ∈ {10, 20, 30, 50, 100, 200} × shrink ∈ {0, 10, 50, 100, 200}, tiêu chí NDCG@10 giữ item đã xem như AR-Rec; chọn k = 20, shrink = 100. Bản mặc định chưa được chọn, nên so AR-Rec với riêng bản này đặt một mô hình đã chọn cạnh một mô hình chưa chọn.
- Lưới ban đầu chỉ có k ∈ {50, 100, 200} và cấu hình chọn nằm ở biên k = 50 (test NDCG@10 0,0285), nên được mở rộng thêm k ∈ {10, 20, 30} sau khi đã xem số test đó; việc chọn vẫn chỉ dùng validation.
- ItemKNN dùng `history` (tối đa 50 item gần nhất, như baseline của B); AR-Rec dùng `seen_item_ids` đầy đủ (khác nhau ở 136 / 22.363 user validation).
- Kiểm định: t-test một mẫu trên hiệu NDCG@10 theo user (AR-Rec − ItemKNN), hai phía, CI 95% theo xấp xỉ chuẩn. Chỉ kiểm định trên test được coi là ước lượng không thiên lệch; trên validation cả AR-Rec lẫn ItemKNN (chọn) đã được chọn bằng chính tập này.

## Lưới ItemKNN trên validation

| k | shrink | Recall@10 | NDCG@10 |
|---:|---:|---:|---:|
| 10 | 0 | 0.0591 | 0.0317 |
| 10 | 10 | 0.0713 | 0.0386 |
| 10 | 50 | 0.0722 | 0.0397 |
| 10 | 100 | 0.0720 | 0.0396 |
| 10 | 200 | 0.0713 | 0.0394 |
| 20 | 0 | 0.0572 | 0.0307 |
| 20 | 10 | 0.0713 | 0.0376 |
| 20 | 50 | 0.0734 | 0.0399 |
| 20 | 100 | 0.0738 | 0.0400 **(chọn)** |
| 20 | 200 | 0.0740 | 0.0400 |
| 30 | 0 | 0.0569 | 0.0309 |
| 30 | 10 | 0.0705 | 0.0371 |
| 30 | 50 | 0.0732 | 0.0395 |
| 30 | 100 | 0.0733 | 0.0395 |
| 30 | 200 | 0.0728 | 0.0392 |
| 50 | 0 | 0.0551 | 0.0299 |
| 50 | 10 | 0.0680 | 0.0363 |
| 50 | 50 | 0.0722 | 0.0387 |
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
| ItemKNN (chọn trên validation) | 0.0493 | 0.0738 | 0.0321 | 0.0400 | 0.960 | 0.321 |
| AR-Rec | 0.0455 | 0.0698 | 0.0294 | 0.0373 | 0.235 | 0.108 |

NDCG@10 theo số lần item đích xuất hiện trong train:

| Tần suất | User | ItemKNN (mặc định) | ItemKNN (chọn trên validation) | AR-Rec |
|---|---:|---:|---:|---:|
| 0–5 | 5,000 | 0.0188 | 0.0117 | 0.0069 |
| 6–10 | 4,091 | 0.0242 | 0.0189 | 0.0225 |
| 11–15 | 2,511 | 0.0233 | 0.0252 | 0.0331 |
| 16–20 | 1,628 | 0.0208 | 0.0285 | 0.0361 |
| ≥ 21 | 9,133 | 0.0417 | 0.0710 | 0.0619 |

Trùng top-10 với AR-Rec (trung bình theo user): ItemKNN (mặc định) 0.206, ItemKNN (chọn trên validation) 0.404. AR-Rec có luật khớp cho 91.9% user; trung bình 7.21 item từ luật trong top-10.

## test

| Mô hình | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | Coverage@10 | Long-tail@10 |
|---|---:|---:|---:|---:|---:|---:|
| ItemKNN (mặc định) | 0.0266 | 0.0444 | 0.0174 | 0.0232 | 0.984 | 0.725 |
| ItemKNN (chọn trên validation) | 0.0342 | 0.0571 | 0.0223 | 0.0297 | 0.947 | 0.289 |
| AR-Rec | 0.0357 | 0.0562 | 0.0244 | 0.0310 | 0.235 | 0.123 |

| Hiệu | Chỉ số | Trung bình | CI 95% | p | Thắng / hòa / thua |
|---|---|---:|---|---:|---|
| AR-Rec − ItemKNN (mặc định) | ndcg@10 | +0.0078 | [+0.0061, +0.0094] | 1.05e-20 | 927 / 20,841 / 595 |
| AR-Rec − ItemKNN (chọn trên validation) | ndcg@10 | +0.0013 | [-0.0003, +0.0028] | 1.14e-01 | 750 / 20,807 / 806 |
| AR-Rec − ItemKNN (mặc định) | recall@10 | +0.0118 | [+0.0089, +0.0147] | 2.62e-15 | 690 / 21,247 / 426 |
| AR-Rec − ItemKNN (chọn trên validation) | recall@10 | -0.0009 | [-0.0037, +0.0018] | 4.99e-01 | 471 / 21,400 / 492 |

NDCG@10 theo số lần item đích xuất hiện trong train:

| Tần suất | User | ItemKNN (mặc định) | ItemKNN (chọn trên validation) | AR-Rec |
|---|---:|---:|---:|---:|
| 0–5 | 6,197 | 0.0181 | 0.0077 | 0.0065 |
| 6–10 | 4,261 | 0.0198 | 0.0166 | 0.0204 |
| 11–15 | 2,538 | 0.0180 | 0.0205 | 0.0343 |
| 16–20 | 1,529 | 0.0152 | 0.0231 | 0.0323 |
| ≥ 21 | 7,838 | 0.0324 | 0.0585 | 0.0548 |

Trùng top-10 với AR-Rec (trung bình theo user): ItemKNN (mặc định) 0.209, ItemKNN (chọn trên validation) 0.422. AR-Rec có luật khớp cho 94.8% user; trung bình 7.78 item từ luật trong top-10.
