# Láng giềng gần của embedding đồng xuất hiện và luật kết hợp

22,363 giao dịch train, 12,101 item; tập ứng viên chung (vector khác 0 ở cả ba embedding) gồm 12,068 item. Sinh bằng `python -m src.cooc_neighbors`.

Ghi chú:

- Luật: FP-Growth min_support = 0.0005, min_confidence = 0.1, chỉ luật 1 item ⇒ 1 item; mỗi cặp không thứ tự tính một lần. `top200_lift` và `top200_count` là 200 cặp có lift hoặc số đếm lớn nhất; `count_ge_23` là mọi cặp có số đếm ≥ 23.
- Hạng của một cặp là hạng nhỏ hơn trong hai hướng (b trong láng giềng cosine của a, hoặc a trong láng giềng của b); hòa tính nửa số item hòa. Mọi embedding xếp hạng trên cùng tập ứng viên chung.
- Đối chứng: giữ a, thay b bằng item ngẫu nhiên lấy từ các item có mặt trong tập cặp; 20 lần lặp, ghi trung bình.
- Luật và embedding đồng xuất hiện cùng sinh từ phần train, nên kết quả của item2vec và SVD cho biết embedding có giữ được cấu trúc đồng xuất hiện hay không, chưa phải bằng chứng độc lập. Embedding văn bản không dùng tương tác, nên cột này cho biết láng giềng theo nội dung có trùng luật mua kèm đến đâu.

## Cặp luật `top200_lift` (200 cặp, 84 item khác nhau, có vector ở cả ba embedding)

Mỗi ô là hit@k của embedding và, trong ngoặc, hit@k của đối chứng (b ngẫu nhiên) tính riêng cho embedding đó.

| Embedding | Hạng trung vị | hit@1 | hit@10 | hit@50 | hit@100 |
|---|---:|---:|---:|---:|---:|
| item2vec (cùng train) | 11 | 0.175 (0.015) | 0.495 (0.086) | 0.965 (0.309) | 1.000 (0.372) |
| svd (cùng train) | 9 | 0.140 (0.018) | 0.565 (0.130) | 0.960 (0.335) | 1.000 (0.355) |
| text (sentence-t5-base) (không dùng tương tác) | 166 | 0.035 (0.002) | 0.130 (0.028) | 0.315 (0.101) | 0.420 (0.161) |

## Cặp luật `top200_count` (200 cặp, 111 item khác nhau, có vector ở cả ba embedding)

Mỗi ô là hit@k của embedding và, trong ngoặc, hit@k của đối chứng (b ngẫu nhiên) tính riêng cho embedding đó.

| Embedding | Hạng trung vị | hit@1 | hit@10 | hit@50 | hit@100 |
|---|---:|---:|---:|---:|---:|
| item2vec (cùng train) | 6 | 0.225 (0.010) | 0.560 (0.061) | 0.815 (0.183) | 0.905 (0.257) |
| svd (cùng train) | 10 | 0.165 (0.008) | 0.510 (0.051) | 0.800 (0.146) | 0.985 (0.237) |
| text (sentence-t5-base) (không dùng tương tác) | 128 | 0.110 (0.004) | 0.270 (0.018) | 0.395 (0.041) | 0.475 (0.059) |

## Cặp luật `count_ge_23` (1,423 cặp, 245 item khác nhau, có vector ở cả ba embedding)

Mỗi ô là hit@k của embedding và, trong ngoặc, hit@k của đối chứng (b ngẫu nhiên) tính riêng cho embedding đó.

| Embedding | Hạng trung vị | hit@1 | hit@10 | hit@50 | hit@100 |
|---|---:|---:|---:|---:|---:|
| item2vec (cùng train) | 19 | 0.086 (0.005) | 0.376 (0.052) | 0.774 (0.197) | 0.925 (0.295) |
| svd (cùng train) | 26 | 0.061 (0.005) | 0.297 (0.043) | 0.680 (0.156) | 0.921 (0.255) |
| text (sentence-t5-base) (không dùng tương tác) | 351 | 0.036 (0.003) | 0.136 (0.017) | 0.259 (0.047) | 0.338 (0.069) |

## Láng giềng top-10 có đồng xuất hiện trong train

Truy vấn: 3,218 item có số đếm train ≥ 12. Mỗi ô là tỉ lệ láng giềng top-10 có số user mua cả hai ≥ ngưỡng (trung bình theo item). Hai dòng cuối là 10 item ngẫu nhiên: đều trong tập ứng viên, và với xác suất tỉ lệ số đếm train (khớp độ phổ biến, đối chứng chặt hơn). Với item2vec và SVD, chỉ số này đo gần như đúng thứ embedding được huấn luyện để tái tạo.

| Embedding | ≥ 1 user | ≥ 3 user | ≥ 12 user |
|---|---:|---:|---:|
| item2vec (cùng train) | 0.939 | 0.181 | 0.061 |
| svd (cùng train) | 0.931 | 0.159 | 0.051 |
| text (sentence-t5-base) (không dùng tương tác) | 0.286 | 0.094 | 0.025 |
| đối chứng: ngẫu nhiên đều | 0.0268 | 0.0027 | 0.0003 |
| đối chứng: ngẫu nhiên theo độ phổ biến | 0.0770 | 0.0154 | 0.0025 |

## Hạn chế

- Các tập cặp không độc lập: `top200_lift` chỉ gồm số item khác nhau ghi ở tiêu đề, nhiều cặp thuộc cùng một dòng sản phẩm; hit@k không kèm khoảng bất định theo item (đối chứng có min–max qua các lần lặp trong JSON).
- Đối chứng của bảng cặp lấy b từ các item có mặt trong tập cặp, nên đã khớp phần nào độ phổ biến và mật độ; hit@k của đối chứng vẫn lớn ở k lớn vì tập này nhỏ.
- Luật, item2vec và SVD cùng sinh từ train; kết quả của hai embedding này chưa phải bằng chứng độc lập về chất lượng gợi ý (chất lượng trên validation nằm ở `reports/cooccurrence_embeddings.md`).
