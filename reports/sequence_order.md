# Thứ tự mua có thêm thông tin không (PrefixSpan, phân tích sâu)

22,363 chuỗi train có thứ tự, 12,101 item. Sinh bằng `python -m src.sequence_order`.

Ghi chú:

- Cặp {a, b} có hai số đếm: số user có a trước b và số user có b trước a (mỗi user một lần). "Theo chuỗi": trùng ngày xếp theo số dòng gốc, trùng với thứ tự ASIN (xem `reports/prefixspan_patterns.md`). "Chặt": chỉ user có hai timestamp khác nhau.
- Hướng chiếm ưu thế ≥ 80% so với kỳ vọng nếu mỗi user chọn thứ tự độc lập với xác suất 1/2 (nhị thức theo số user của từng cặp). Cặp có ý nghĩa: nhị thức hai phía, Benjamini–Hochberg ở FDR 0.05.
- Tầng theo khoảng cách giữa hai mốc review trung vị của hai item (ngày), mốc tính trên các user không có cả hai item của cặp; cặp mà một item hết user sau khi loại không xếp vào tầng nào. "Theo thời gian item" là tỉ lệ cặp có ý nghĩa mà hướng trùng với việc item có mốc trung vị sớm hơn đứng trước; gần 100% ở tầng xa nghĩa là thứ tự phản ánh item xuất hiện sớm hay muộn, chưa phải thói quen mua.
- Nhóm "người dùng nhẹ": chỉ user có độ dài train ≤ 19 (p95), để giảm ảnh hưởng của vài user mua rất nhiều (1% user chiếm ~75% lượt đóng góp ở min_support 0,0005).

## Hướng của cặp — mọi user, thứ tự theo chuỗi

| Tổng user tối thiểu | Số cặp | Tỉ lệ hướng ≥ 80% | Kỳ vọng nếu ngẫu nhiên | Cặp có ý nghĩa (BH) | Theo thời gian item |
|---:|---:|---:|---:|---:|---:|
| 12 | 7,070 | 0.747 | 0.017 | 5,506 (77.9%) | 0.96 |
| 23 | 1,423 | 0.623 | 0.001 | 1,050 (73.8%) | 0.90 |
| 45 | 102 | 0.618 | 0.000 | 86 (84.3%) | 0.79 |

## Hướng của cặp — mọi user, thứ tự chặt

| Tổng user tối thiểu | Số cặp | Tỉ lệ hướng ≥ 80% | Kỳ vọng nếu ngẫu nhiên | Cặp có ý nghĩa (BH) | Theo thời gian item |
|---:|---:|---:|---:|---:|---:|
| 12 | 6,171 | 0.778 | 0.018 | 4,889 (79.2%) | 0.98 |
| 23 | 968 | 0.744 | 0.002 | 776 (80.2%) | 0.96 |
| 45 | 40 | 0.725 | 0.000 | 34 (85.0%) | 0.91 |

Phân tầng khoảng cách thời gian, tổng user tối thiểu 12 (thứ tự chặt, mọi user):

| Khoảng cách mốc trung vị (ngày) | Số cặp | Tỉ lệ hướng ≥ 80% | Kỳ vọng nếu ngẫu nhiên | Có ý nghĩa | Theo thời gian item |
|---|---:|---:|---:|---:|---:|
| 0 – 30 | 1,942 | 0.472 | 0.016 | 987 | 0.92 |
| 30 – 90 | 1,430 | 0.880 | 0.016 | 1,271 | 0.99 |
| 90 – 365 | 2,089 | 0.960 | 0.020 | 2,013 | 0.99 |
| ≥ 365 | 416 | 1.000 | 0.025 | 416 | 0.99 |

Phân tầng khoảng cách thời gian, tổng user tối thiểu 23 (thứ tự chặt, mọi user):

| Khoảng cách mốc trung vị (ngày) | Số cặp | Tỉ lệ hướng ≥ 80% | Kỳ vọng nếu ngẫu nhiên | Có ý nghĩa | Theo thời gian item |
|---|---:|---:|---:|---:|---:|
| 0 – 30 | 432 | 0.493 | 0.001 | 262 | 0.89 |
| 30 – 90 | 289 | 0.927 | 0.002 | 273 | 0.99 |
| 90 – 365 | 232 | 0.970 | 0.002 | 227 | 0.99 |
| ≥ 365 | 7 | 1.000 | 0.003 | 7 | 1.00 |

Phân tầng khoảng cách thời gian, tổng user tối thiểu 45 (thứ tự chặt, mọi user):

| Khoảng cách mốc trung vị (ngày) | Số cặp | Tỉ lệ hướng ≥ 80% | Kỳ vọng nếu ngẫu nhiên | Có ý nghĩa | Theo thời gian item |
|---|---:|---:|---:|---:|---:|
| 0 – 30 | 28 | 0.643 | 0.000 | 23 | 0.87 |
| 30 – 90 | 12 | 0.917 | 0.000 | 11 | 1.00 |
| 90 – 365 | 0 | – | – | – | – |
| ≥ 365 | 0 | – | – | – | – |

## Hướng của cặp — người dùng nhẹ, thứ tự theo chuỗi

| Tổng user tối thiểu | Số cặp | Tỉ lệ hướng ≥ 80% | Kỳ vọng nếu ngẫu nhiên | Cặp có ý nghĩa (BH) | Theo thời gian item |
|---:|---:|---:|---:|---:|---:|
| 12 | 368 | 0.622 | 0.015 | 232 (63.0%) | 0.79 |
| 23 | 104 | 0.692 | 0.001 | 84 (80.8%) | 0.76 |
| 45 | 11 | 0.727 | 0.000 | 9 (81.8%) | 0.89 |

## Hướng của cặp — người dùng nhẹ, thứ tự chặt

| Tổng user tối thiểu | Số cặp | Tỉ lệ hướng ≥ 80% | Kỳ vọng nếu ngẫu nhiên | Cặp có ý nghĩa (BH) | Theo thời gian item |
|---:|---:|---:|---:|---:|---:|
| 12 | 205 | 0.610 | 0.016 | 129 (62.9%) | 0.90 |
| 23 | 51 | 0.686 | 0.001 | 42 (82.4%) | 0.90 |
| 45 | 3 | 0.667 | 0.000 | 3 (100.0%) | 1.00 |

## Giá trị dự đoán: luật có hướng so với không thứ tự (validation)

22,363 user validation; luật 1 ⇒ 1, min_confidence = 0.05, điểm = confidence × lift, bổ sung Popularity, giữ item đã xem. Mọi biến thể dùng cùng tập luật ứng viên (số user có cả hai item ≥ ngưỡng và confidence không thứ tự ≥ ngưỡng) và chỉ khác trọng số: "không thứ tự" dùng số đếm {a, b}; "thuận" dùng số user có a trước b cho luật a ⇒ b; "ngược" dùng số user có b trước a (đối chứng); "thuận chặt" như thuận nhưng chỉ tính user có hai timestamp khác nhau, nên mất toàn bộ cặp trùng ngày (55,9% tương tác train thuộc nhóm trùng ngày) và phần tụt điểm của nó không phải bằng chứng thứ tự vô ích. Bản "không thứ tự" ở ngưỡng 3 khớp `src/ar_rec.py` (sai khác Recall/NDCG tối đa 0.0e+00).
Nhãn validation trùng timestamp với item train cuối ở 10,662 / 22,363 user; với các user này thứ tự giữa item cuối và nhãn do quy tắc phá hòa (ASIN tăng dần) quyết định, nên các cột "nhãn trùng ngày" và "nhãn muộn hơn" được tách riêng.

### Số đếm tối thiểu 3

| Biến thể | Số luật | User có luật | Recall@10 | NDCG@10 | NDCG@10, nhãn trùng ngày | NDCG@10, nhãn muộn hơn |
|---|---:|---:|---:|---:|---:|---:|
| không thứ tự | 84,883 | 91.9% | 0.0698 | 0.0373 | 0.0519 | 0.0240 |
| thuận (theo chuỗi) | 52,012 | 90.6% | 0.0737 | 0.0418 | 0.0607 | 0.0246 |
| thuận (chặt) | 50,103 | 89.5% | 0.0546 | 0.0283 | 0.0342 | 0.0229 |
| ngược (theo chuỗi) | 56,435 | 90.6% | 0.0430 | 0.0213 | 0.0248 | 0.0182 |

| Hiệu NDCG@10 | Trung bình | CI 95% | p | Thắng / hòa / thua |
|---|---:|---|---:|---|
| forward − unordered | +0.0045 | [+0.0034, +0.0056] | 4.44e-16 | 976 / 20,960 / 427 |
| forward_strict − unordered | -0.0090 | [-0.0106, -0.0074] | 2.77e-27 | 712 / 20,766 / 885 |
| reverse − unordered | -0.0159 | [-0.0175, -0.0144] | 7.88e-91 | 447 / 20,896 / 1,020 |
| forward − reverse | +0.0204 | [+0.0184, +0.0224] | 4.19e-89 | 1,306 / 20,584 / 473 |
| forward − unordered, nhãn trùng ngày | +0.0088 | [+0.0071, +0.0105] | 1.98e-23 | 659 / 9,773 / 230 |
| forward − unordered, nhãn muộn hơn | +0.0006 | [-0.0008, +0.0019] | 4.06e-01 | 317 / 11,187 / 197 |

### Số đếm tối thiểu 12

| Biến thể | Số luật | User có luật | Recall@10 | NDCG@10 | NDCG@10, nhãn trùng ngày | NDCG@10, nhãn muộn hơn |
|---|---:|---:|---:|---:|---:|---:|
| không thứ tự | 14,089 | 44.0% | 0.0419 | 0.0231 | 0.0301 | 0.0167 |
| thuận (theo chuỗi) | 10,530 | 43.7% | 0.0447 | 0.0255 | 0.0336 | 0.0181 |
| thuận (chặt) | 10,328 | 43.6% | 0.0370 | 0.0196 | 0.0212 | 0.0181 |
| ngược (theo chuỗi) | 10,542 | 43.1% | 0.0290 | 0.0148 | 0.0171 | 0.0126 |

| Hiệu NDCG@10 | Trung bình | CI 95% | p | Thắng / hòa / thua |
|---|---:|---|---:|---|
| forward − unordered | +0.0024 | [+0.0016, +0.0032] | 1.59e-09 | 445 / 21,711 / 207 |
| forward_strict − unordered | -0.0035 | [-0.0046, -0.0024] | 7.86e-10 | 326 / 21,602 / 435 |
| reverse − unordered | -0.0083 | [-0.0094, -0.0072] | 4.62e-49 | 192 / 21,653 / 518 |
| forward − reverse | +0.0107 | [+0.0093, +0.0121] | 1.30e-52 | 638 / 21,516 / 209 |
| forward − unordered, nhãn trùng ngày | +0.0035 | [+0.0024, +0.0047] | 3.53e-09 | 266 / 10,293 / 103 |
| forward − unordered, nhãn muộn hơn | +0.0014 | [+0.0003, +0.0024] | 9.72e-03 | 179 / 11,418 / 104 |

### Sau khi hoán vị ngẫu nhiên thứ tự các item trùng ngày

Hoán vị thứ tự các item trùng timestamp trong từng chuỗi train (seed 42, 43, 44) rồi dựng lại số đếm có hướng; bỏ quy tắc phá hòa theo ASIN. Ô là NDCG@10 trên validation, dạng nhỏ nhất–lớn nhất qua các seed; cột "theo chuỗi gốc" lấy từ bảng trên.

| Ngưỡng | Biến thể | Theo chuỗi gốc | Sau hoán vị |
|---:|---|---:|---:|
| 3 | không thứ tự | 0.0373 | 0.0373–0.0373 |
| 3 | thuận (theo chuỗi) | 0.0418 | 0.0346–0.0354 |
| 3 | ngược (theo chuỗi) | 0.0213 | 0.0300–0.0311 |
| 12 | không thứ tự | 0.0231 | 0.0231–0.0231 |
| 12 | thuận (theo chuỗi) | 0.0255 | 0.0222–0.0226 |
| 12 | ngược (theo chuỗi) | 0.0148 | 0.0191–0.0194 |

Hiệu NDCG@10 ghép cặp theo user, thuận − không thứ tự, sau hoán vị (mỗi seed một phép kiểm định, chưa hiệu chỉnh đa so sánh):

| Ngưỡng | Seed | Nhóm user | Trung bình | CI 95% | p | Thắng / hòa / thua |
|---:|---:|---|---:|---|---:|---|
| 3 | 42 | mọi user | -0.0026 | [-0.0038, -0.0015] | 5.58e-06 | 674 / 21,029 / 660 |
| 3 | 42 | nhãn trùng ngày | -0.0070 | [-0.0090, -0.0051] | 1.28e-12 | 388 / 9,811 / 463 |
| 3 | 42 | nhãn muộn hơn | +0.0014 | [+0.0001, +0.0026] | 3.74e-02 | 286 / 11,218 / 197 |
| 3 | 43 | mọi user | -0.0024 | [-0.0035, -0.0013] | 2.34e-05 | 683 / 21,018 / 662 |
| 3 | 43 | nhãn trùng ngày | -0.0060 | [-0.0079, -0.0042] | 2.07e-10 | 393 / 9,814 / 455 |
| 3 | 43 | nhãn muộn hơn | +0.0008 | [-0.0005, +0.0022] | 2.08e-01 | 290 / 11,204 / 207 |
| 3 | 44 | mọi user | -0.0019 | [-0.0030, -0.0008] | 9.53e-04 | 689 / 21,021 / 653 |
| 3 | 44 | nhãn trùng ngày | -0.0053 | [-0.0072, -0.0034] | 3.67e-08 | 393 / 9,820 / 449 |
| 3 | 44 | nhãn muộn hơn | +0.0012 | [-0.0001, +0.0025] | 7.70e-02 | 296 / 11,201 / 204 |
| 12 | 42 | mọi user | -0.0008 | [-0.0016, -0.0000] | 4.69e-02 | 317 / 21,712 / 334 |
| 12 | 42 | nhãn trùng ngày | -0.0039 | [-0.0051, -0.0026] | 3.30e-09 | 144 / 10,285 / 233 |
| 12 | 42 | nhãn muộn hơn | +0.0019 | [+0.0009, +0.0030] | 3.01e-04 | 173 / 11,427 / 101 |
| 12 | 43 | mọi user | -0.0008 | [-0.0017, -0.0000] | 4.07e-02 | 324 / 21,701 / 338 |
| 12 | 43 | nhãn trùng ngày | -0.0038 | [-0.0050, -0.0026] | 1.49e-09 | 147 / 10,277 / 238 |
| 12 | 43 | nhãn muộn hơn | +0.0018 | [+0.0008, +0.0029] | 7.61e-04 | 177 / 11,424 / 100 |
| 12 | 44 | mọi user | -0.0005 | [-0.0013, +0.0003] | 2.56e-01 | 323 / 21,711 / 329 |
| 12 | 44 | nhãn trùng ngày | -0.0029 | [-0.0041, -0.0017] | 1.65e-06 | 154 / 10,286 / 222 |
| 12 | 44 | nhãn muộn hơn | +0.0018 | [+0.0007, +0.0028] | 9.92e-04 | 169 / 11,425 / 107 |

## Hạn chế

- Thứ tự theo chuỗi của các item trùng ngày trùng thứ tự ASIN; với nhãn trùng ngày, ưu thế của hướng thuận so với hướng ngược có thể đến từ quy tắc phá hòa. Bảng hoán vị và cột tách theo nhãn là phép kiểm tra phần này, không loại bỏ nó.
- Hướng của cặp liên quan chặt với thời điểm item xuất hiện: ở các cặp có ý nghĩa, hướng trùng với item có mốc review trung vị sớm hơn trong phần lớn trường hợp, kể cả khi hai mốc cách nhau dưới 30 ngày. Dữ liệu này không tách được thói quen mua theo thứ tự khỏi hiệu ứng thời điểm item. Mốc trung vị chỉ tính khi mỗi item còn ≥ 10 user sau khi loại user có cả hai item; cặp không đủ điều kiện không xếp vào tầng nào (cột "gap_unknown_pairs" trong JSON).
- Kiểm định nhị thức coi mỗi user là một quan sát độc lập của một cặp và không hiệu chỉnh cho việc vài user mua rất nhiều chiếm phần lớn lượt đóng góp; nhóm "người dùng nhẹ" dùng mốc thời gian tính trên mọi user nên tầng khoảng cách của hai nhóm không so trực tiếp được.
- Phần dự đoán chỉ dùng luật 1 ⇒ 1 và một cấu hình điểm cố định; không kết luận cho luật dài hơn hay mô hình chuỗi (SASRec, RPG). Chỉ chạy trên validation; test chưa đọc.
