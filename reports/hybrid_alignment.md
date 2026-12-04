# Độ khớp luật mua kèm ↔ semantic ID: ID lai so với ID chỉ dùng văn bản

12101 item, luật sinh từ 22363 giao dịch train (một item ⇒ một item, mỗi cặp tính một lần, xếp theo lift giảm dần). Mọi biến thể dùng cùng bộ cặp luật. Ngưỡng t của từng biến thể là số token chung nhỏ nhất để không quá 5% trong 100000 cặp ngẫu nhiên của chính biến thể đó đạt; vì vậy t và số vị trí khác nhau giữa các biến thể, nên so sánh chính là cột tỉ lệ ≥ t của luật so với cặp ngẫu nhiên của cùng biến thể. p-value lấy từ kiểm định hoán vị hàng ID giữa các item có mặt trong cặp (giữ nguyên bậc từng item). Sinh bởi `python -m src.hybrid_alignment`.

Khối hành vi của `hyb` sinh từ SVD của ma trận đồng xuất hiện trên phần train, cùng nguồn sinh luật, nên độ khớp trên khối đó tăng một phần do cách tạo; bảng này không dùng để kết luận ID lai gợi ý tốt hơn. `hybshuf` là hàng đối chứng: cùng khối đã xáo giữa các item. Với `hyb`, tỉ lệ khi hoán vị hàng ID giữa các item trong cặp vẫn cao hơn hẳn OPQ và PQ: các item xuất hiện trong luật mạnh có mã hành vi giống nhau ngay cả khi ghép sai cặp (các cặp ngẫu nhiên trong tập item của luật mức 0,0005 chia sẻ trung bình 1,44 trên 8 mã hành vi, còn cặp ngẫu nhiên giữa 84 item phổ biến nhất chỉ 0,11 và toàn catalog 0,04, nên độ phổ biến không giải thích được; phần lớn mã chung đến từ các cặp cùng cụm mua kèm, xem dòng theo cụm ở từng mức). Vì vậy mức tăng so với hoán vị nhỏ hơn mức tăng so với cặp ngẫu nhiên toàn catalog.

## min_support = 0.0005

200 cặp dùng / 7015 có sẵn, 84 item, count nhỏ nhất 12, lift nhỏ nhất 425.

| Biến thể | Vị trí | t | Trung bình token chung: luật / ngẫu nhiên / hoán vị | Tỉ lệ ≥ 1: luật / ngẫu nhiên | Tỉ lệ ≥ t: luật / ngẫu nhiên / hoán vị | p trung bình | p tỉ lệ ≥ t |
|---|---:|---:|---|---|---|---:|---:|
| opq | 32 | 2 | 0.650 / 0.145 / 0.245 | 34.0% / 13.4% | 11.0% / 1.0% / 3.1% | <0.001 | <0.001 |
| pq | 32 | 2 | 0.655 / 0.145 / 0.277 | 33.5% / 13.4% | 13.0% / 1.0% / 4.3% | <0.001 | <0.001 |
| hyb | 32 | 2 | 5.945 / 0.148 / 1.662 | 92.0% / 13.4% | 85.5% / 1.1% / 28.2% | <0.001 | <0.001 |
| hyb_text | 24 | 2 | 0.520 / 0.109 / 0.221 | 28.5% / 10.2% | 10.0% / 0.6% / 3.1% | <0.001 | <0.001 |
| hyb_behavior | 8 | 1 | 5.425 / 0.040 / 1.441 | 89.0% / 3.6% | 89.0% / 3.6% / 30.9% | <0.001 | <0.001 |
| hybshuf | 32 | 2 | 0.550 / 0.148 / 0.260 | 31.0% / 13.5% | 10.0% / 1.1% / 3.6% | <0.001 | <0.001 |
| hybshuf_behavior | 8 | 1 | 0.030 / 0.039 / 0.039 | 3.0% / 3.6% | 3.0% / 3.6% / 3.7% | 0.789 | 0.757 |

Khối hành vi theo cụm mua kèm (11 thành phần liên thông của đồ thị cặp luật): cặp item cùng cụm, không tính cặp luật, chung trung bình 4.80 mã; cặp khác cụm 0.46. Cặp cùng cụm (gồm cặp luật) chiếm 21.7% số cặp nhưng 75.0% số mã chung.

Chênh lệch tỉ lệ ≥ t của luật (điểm phần trăm), `hyb` trừ biến thể khác:

| So với | Δ tỉ lệ ≥ t | Δ trung bình token chung |
|---|---:|---:|
| opq | +74.5 | +5.295 |
| pq | +72.5 | +5.290 |
| hybshuf | +75.5 | +5.395 |

## min_support = 0.001

200 cặp dùng / 1423 có sẵn, 109 item, count nhỏ nhất 23, lift nhỏ nhất 130, trùng 14 cặp với mức min_support liền trước.

| Biến thể | Vị trí | t | Trung bình token chung: luật / ngẫu nhiên / hoán vị | Tỉ lệ ≥ 1: luật / ngẫu nhiên | Tỉ lệ ≥ t: luật / ngẫu nhiên / hoán vị | p trung bình | p tỉ lệ ≥ t |
|---|---:|---:|---|---|---|---:|---:|
| opq | 32 | 2 | 0.755 / 0.145 / 0.185 | 41.5% / 13.4% | 15.5% / 1.0% / 1.9% | <0.001 | <0.001 |
| pq | 32 | 2 | 0.715 / 0.145 / 0.224 | 38.0% / 13.4% | 15.5% / 1.0% / 2.7% | <0.001 | <0.001 |
| hyb | 32 | 2 | 3.830 / 0.148 / 0.662 | 85.0% / 13.4% | 68.5% / 1.1% / 12.7% | <0.001 | <0.001 |
| hyb_text | 24 | 2 | 0.580 / 0.109 / 0.176 | 35.0% / 10.2% | 12.0% / 0.6% / 1.9% | <0.001 | <0.001 |
| hyb_behavior | 8 | 1 | 3.250 / 0.040 / 0.486 | 78.0% / 3.6% | 78.0% / 3.6% / 19.9% | <0.001 | <0.001 |
| hybshuf | 32 | 2 | 0.610 / 0.148 / 0.214 | 37.0% / 13.5% | 12.5% / 1.1% / 2.6% | <0.001 | <0.001 |
| hybshuf_behavior | 8 | 1 | 0.030 / 0.039 / 0.038 | 3.0% / 3.6% | 3.0% / 3.6% / 3.5% | 0.757 | 0.712 |

Khối hành vi theo cụm mua kèm (17 thành phần liên thông của đồ thị cặp luật): cặp item cùng cụm, không tính cặp luật, chung trung bình 2.61 mã; cặp khác cụm 0.19. Cặp cùng cụm (gồm cặp luật) chiếm 11.5% số cặp nhưng 65.7% số mã chung.

Chênh lệch tỉ lệ ≥ t của luật (điểm phần trăm), `hyb` trừ biến thể khác:

| So với | Δ tỉ lệ ≥ t | Δ trung bình token chung |
|---|---:|---:|
| opq | +53.0 | +3.075 |
| pq | +53.0 | +3.115 |
| hybshuf | +56.0 | +3.220 |

## min_support = 0.002

102 cặp dùng / 102 có sẵn, 66 item, count nhỏ nhất 45, lift nhỏ nhất 14, trùng 17 cặp với mức min_support liền trước.

| Biến thể | Vị trí | t | Trung bình token chung: luật / ngẫu nhiên / hoán vị | Tỉ lệ ≥ 1: luật / ngẫu nhiên | Tỉ lệ ≥ t: luật / ngẫu nhiên / hoán vị | p trung bình | p tỉ lệ ≥ t |
|---|---:|---:|---|---|---|---:|---:|
| opq | 32 | 2 | 0.873 / 0.145 / 0.227 | 43.1% / 13.4% | 17.6% / 1.0% / 2.8% | <0.001 | <0.001 |
| pq | 32 | 2 | 0.853 / 0.145 / 0.223 | 42.2% / 13.4% | 18.6% / 1.0% / 2.8% | <0.001 | <0.001 |
| hyb | 32 | 2 | 3.755 / 0.148 / 0.624 | 83.3% / 13.4% | 70.6% / 1.1% / 11.9% | <0.001 | <0.001 |
| hyb_text | 24 | 2 | 0.667 / 0.109 / 0.180 | 37.3% / 10.2% | 14.7% / 0.6% / 2.0% | <0.001 | <0.001 |
| hyb_behavior | 8 | 1 | 3.088 / 0.040 / 0.444 | 73.5% / 3.6% | 73.5% / 3.6% / 19.0% | <0.001 | <0.001 |
| hybshuf | 32 | 2 | 0.716 / 0.148 / 0.226 | 42.2% / 13.5% | 14.7% / 1.1% / 2.6% | <0.001 | <0.001 |
| hybshuf_behavior | 8 | 1 | 0.049 / 0.039 / 0.046 | 4.9% / 3.6% | 4.9% / 3.6% / 3.9% | 0.445 | 0.375 |

Khối hành vi theo cụm mua kèm (12 thành phần liên thông của đồ thị cặp luật): cặp item cùng cụm, không tính cặp luật, chung trung bình 1.65 mã; cặp khác cụm 0.14. Cặp cùng cụm (gồm cặp luật) chiếm 15.8% số cặp nhưng 74.1% số mã chung.

Chênh lệch tỉ lệ ≥ t của luật (điểm phần trăm), `hyb` trừ biến thể khác:

| So với | Δ tỉ lệ ≥ t | Δ trung bình token chung |
|---|---:|---:|
| opq | +52.9 | +2.882 |
| pq | +52.0 | +2.902 |
| hybshuf | +55.9 | +3.039 |

## Đầu vào

| Đầu vào | File | SHA-256 |
|---|---|---|
| opq | `semantic_ids.npy` | `e7b2c233ff44b652e735bde04e5f844ab301bb2a6e8fa2f873ef1f11acfc503b` |
| pq | `semantic_ids_pq.npy` | `28be2d6bf1b22514d7ba32e4233ca100d5184efc715ef9243a76b1af7f87bc33` |
| hyb | `semantic_ids_hyb.npy` | `7dfa85037a8bd08e54d741abddfe6aed0f6c73460615b53651fbe58b2f61a86e` |
| id_mapping | `id_mapping.json` | `6f2a054b369e1cac8e5c9ec65b70dbdc7e60c4f04578a430b8cb818adb70f068` |
| items | `items.jsonl` | `6c37776f8a25d4c63f066e6a02525e9984b71f5972033851c894d12e217f1378` |
| interactions | `interactions.csv` | `ca7536f499b5b752a13531197ccfa2e7accafe34331b5083c8979ee72a0db400` |
| splits | `leave_last_out.csv` | `76e6952986ac268e2ecf4d68475e3aaf24f7700b86ee5a26d35a18c14d101c1f` |
| hyb_sem_ids | `hyb_OPQ32,IVF1,PQ32x8.sem_ids` | `9995c4ea95444b3aa0404b434f6ec70529145c665197df3f7e5deb006c8f6ebe` |
