# RQ3 — Hubness và cộng đồng trên đồ thị giải mã RPG

Đồ thị kNN có hướng cho biết sản phẩm nào xuất hiện thường xuyên trong danh sách láng giềng. Louvain và modularity đo cấu trúc cộng đồng trên phiên bản vô hướng của cùng đồ thị.

## Cách dựng và đối chiếu

Ba checkpoint OPQ seed 42–44 dùng cùng semantic ID cho 12.101 sản phẩm Beauty, ghép theo ASIN. Điểm giữa hai sản phẩm là trung bình cosine đã đưa về [0, 1] qua 32 vị trí token. Đồ thị giải mã giữ 200 ứng viên mỗi hàng theo cấu hình Beauty, sau khi bỏ tự nối còn 199 cạnh ra mỗi item. Phép đo N₁₀ lấy 10 láng giềng khác nguồn có hạng cao nhất để kiểm tra hubness ở phạm vi nhỏ hơn. Hub trong bảng là 20 item có bậc vào cao nhất, hòa thì ưu tiên `item_id` nhỏ hơn. [Cấu hình nhóm](../configs/rpg_main.yaml#L29) · [Lệnh Beauty của RPG](https://github.com/facebookresearch/RPG_KDD2025/blob/7dcf95ce9e08601810efdd1c850ed6dada5f97c2/README.md)

Trên CPU, cả 2.420.200 vị trí adjacency của mỗi checkpoint đều khớp với hai hàm dựng đồ thị RPG tại commit `7dcf95c`, kể cả thứ tự. Với seed 42, đối chiếu adjacency CPU và GPU cho thấy 1.010 hàng khác thứ tự và 12 hàng khác tập láng giềng. Thí nghiệm ablation dùng adjacency GPU gốc và lặp lại đúng ranking của lượt export. [Đối chiếu CPU, checksum và phiên bản](graph_robustness.json) · [Đối chiếu CPU/GPU và replay ranking](https://github.com/htr08/rpg-semantic-ids/blob/graph/hub-reduction/reports/rpg_graph_ablation.md)

## Bậc vào và độ phổ biến

Khoảng trong bảng là min–max qua ba seed. Đối chứng đồ thị ngẫu nhiên chọn đích đều không hoàn lại, bỏ tự nối và giữ đúng số cạnh ra của mỗi item. Đối chứng trọng số token ngẫu nhiên thay trọng số học được bằng mẫu N(0, 0,02²), vẫn dùng cùng mã OPQ và quy tắc dựng đồ thị.

| Phạm vi | Đồ thị | Độ lệch chuẩn bậc vào | Skewness | Bậc vào tối đa |
|---|---|---:|---:|---:|
| k = 200 | Trọng số đã train | 28,14–28,69 | 0,365–0,380 | 325–363 |
| k = 200 | Trọng số token ngẫu nhiên | 32,64–33,00 | 0,316–0,339 | 342–364 |
| k = 200 | Đồ thị ngẫu nhiên cùng bậc ra | 13,80–14,01 | 0,039–0,072 | 248–251 |
| N₁₀ | Trọng số đã train | 4,35–4,40 | 1,070–1,156 | 42–44 |
| N₁₀ | Trọng số token ngẫu nhiên | 4,20–4,24 | 1,019–1,032 | 42–44 |
| N₁₀ | Đồ thị ngẫu nhiên cùng bậc ra | 3,13–3,18 | 0,282–0,343 | 24–25 |

Đồ thị giải mã có nhiều item bậc vào cao hơn mốc ngẫu nhiên ở cả hai phạm vi. Thay trọng số token bằng mẫu ngẫu nhiên vẫn giữ phần lớn độ lệch phải, và hạng bậc vào của hai đồ thị dùng cùng mã OPQ tương quan ρ = 0,577–0,596 ở k = 200. Đây là bằng chứng cấu trúc mã góp phần tạo hub. Độ phân tán ở đối chứng trọng số ngẫu nhiên cao hơn đồ thị đã train. Ba checkpoint đã train có hạng bậc vào khá ổn định ở k = 200 (ρ = 0,798–0,819), nhưng từng cặp chỉ trùng 6–8 trong top-20.

Độ phổ biến tính bằng số lượt tương tác train, gồm lượt mua lặp. Ở k = 200, Spearman với độ phổ biến chỉ 0,001–0,018. Riêng seed 42 có 5/20 hub thuộc nhóm 20% item phổ biến nhất, gần kỳ vọng 4/20 nếu độc lập (P(X ≥ 5) = 0,371). Ở N₁₀, tương quan đạt 0,090–0,093 (p < 0,001) và có 8–9/20 hub thuộc nhóm phổ biến. Bậc vào cũng tương quan dương với số lần xuất hiện trong top-10 của RPG ở seed 42 (ρ ≈ 0,188). [Bảng từng seed](graph_robustness.json) · [Phân tích top-10 ở PR #22](https://github.com/htr08/rpg-semantic-ids/blob/eval/rq4-analysis/reports/rq4_analysis.md#b%E1%BB%95-sung-rq3--hub-trong-top-10)

![Phân bố bậc vào và tương quan với độ phổ biến ở checkpoint seed 42, k = 200](figures/graph_hubness.png)

## Cộng đồng Louvain

Đồ thị OPQ seed 42 có 1.305.638 cạnh khi chuyển sang vô hướng và nối hai item nếu có cạnh theo ít nhất một hướng. Louvain qua 10 seed 42–51 cho 7–9 cộng đồng (7,50 ± 0,71), modularity 0,1189 ± 0,0010. Nhãn theo đường danh mục chính của RQ1 có 220 lớp lá và 43 lớp cấp 3.

| Phương pháp | NMI lá | AMI lá | NMI cấp 3 | AMI cấp 3 |
|---|---:|---:|---:|---:|
| Louvain, 10 seed | 0,222 ± 0,018 | 0,207 ± 0,017 | 0,221 ± 0,021 | 0,217 ± 0,021 |
| K-means văn bản, k = 7 | 0,449 | 0,439 | 0,525 | 0,523 |

Ở cùng mức 7 cụm của lượt Louvain seed 42, k-means trên embedding văn bản khớp nhãn danh mục rõ hơn. Mốc k-means dùng quy trình của C (chuẩn hóa L2, PCA 50 chiều, 5 lần khởi tạo, seed 42). Độ lệch chuẩn của bảng Louvain chỉ phản ánh thay đổi seed phân cụm trên một checkpoint. [Báo cáo từng lượt Louvain](graph_robustness.json) · [Quy trình k-means của C](../src/clustering.py)

## Tái lập

Từ gói RPG trên Drive của A, lấy ba checkpoint `main_s42`, `main_s43`, `main_s44`, file `.sem_ids` OPQ và `item_emb_sentence_t5.npy`. Lệnh dưới đây dùng mảng embedding theo cùng thứ tự item ID như bộ dữ liệu đã xử lý của nhóm. [Hướng dẫn chuẩn bị dữ liệu và dựng đồ thị seed 42](../README.md#ph%C3%A2n-t%C3%ADch-%C4%91%E1%BB%93-th%E1%BB%8B-gi%E1%BA%A3i-m%C3%A3-rpg-ph%E1%BA%A7n-b)

```bash
python -m scripts.analyze_graph_robustness \
  --checkpoints /path/main_s42.pth /path/main_s43.pth /path/main_s44.pth \
  --semantic-ids /path/sentence-t5-base_OPQ32,IVF1,PQ32x8.sem_ids \
  --embedding /path/item_emb_sentence_t5.npy --work-dir experiments/graph_robustness \
  --output reports/graph_robustness.json

python -m scripts.verify_graph_parity --repo /path/RPG_KDD2025 \
  --checkpoint /path/main_s42.pth --semantic-ids /path/sentence-t5-base_OPQ32,IVF1,PQ32x8.sem_ids \
  --adjacency experiments/graph_robustness/main_s42.npy --output experiments/graph_robustness/parity_42.json
```

Lặp lệnh đối chiếu cho seed 43 và 44, rồi chạy lại lệnh tổng hợp với `--reuse-artifacts` để ghi kết quả parity vào báo cáo JSON. Trong lần kiểm tra này, dựng một adjacency mất khoảng 8–9 giây với bốn luồng PyTorch. Mỗi lượt Louvain mất khoảng 43–90 giây khi chạy hai tiến trình song song trên Windows.
