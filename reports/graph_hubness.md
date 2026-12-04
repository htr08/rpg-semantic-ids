# RQ3 — Hubness và cộng đồng trên đồ thị giải mã RPG

Đồ thị kNN có hướng cho biết sản phẩm nào xuất hiện thường xuyên trong danh sách láng giềng. Louvain và modularity đo cấu trúc cộng đồng trên phiên bản vô hướng của cùng đồ thị.

**Kết luận.** Ở phạm vi giải mã k = 200, bậc vào phân tán gấp khoảng 2 lần mốc ngẫu nhiên cùng bậc ra (độ lệch chuẩn 28,1–28,7 so với 13,8–14,0) nhưng gần đối xứng (skewness 0,365–0,380), nên ít hub cực đoan. So với đối chứng trọng số token ngẫu nhiên dùng cùng mã OPQ, đồ thị đã train hẹp hơn (độ lệch chuẩn khoảng 28 so với 33) nhưng lệch phải hơn một chút (skewness 0,365–0,380 so với 0,316–0,339), nên chưa nói được train làm tăng hay giảm hubness. Ở N₁₀, phân bố lệch phải rõ hơn (skewness 1,070–1,156, mốc ngẫu nhiên cùng bậc ra 0,282–0,343), nhưng đối chứng trọng số ngẫu nhiên cũng đạt 1,019–1,032, tức cấu trúc mã tạo ra gần hết mức hubness này. Cấu trúc mã OPQ góp phần đáng kể vào hub: hạng bậc vào của đồ thị đã train và đối chứng cùng mã tương quan ρ = 0,577–0,596 ở k = 200 và 0,548–0,568 ở N₁₀. Ở k = 200, hub không gắn với độ phổ biến (ρ = 0,001–0,018; 4–5/20 hub thuộc nhóm phổ biến, bằng mức kỳ vọng 4/20). Ở N₁₀, hub có liên hệ dương nhỏ với độ phổ biến (ρ = 0,090–0,093; 8–9/20 hub phổ biến so với kỳ vọng 4, P(X ≥ 8) ≤ 0,032), cao hơn đối chứng trọng số ngẫu nhiên về ρ (0,059–0,071) nhưng chồng lấn về số hub (8–12/20). Cộng đồng Louvain yếu (modularity 0,119) và khớp danh mục kém hơn k-means văn bản cùng số nhóm (NMI lá 0,222 so với 0,449).

## Cách dựng và đối chiếu

Ba checkpoint OPQ seed 42–44 dùng cùng semantic ID cho 12.101 sản phẩm Beauty, ghép theo ASIN. Điểm giữa hai sản phẩm là trung bình cosine đã đưa về [0, 1] qua 32 vị trí token. Đồ thị giải mã giữ 200 ứng viên mỗi hàng theo cấu hình Beauty, sau khi bỏ tự nối còn 199 cạnh ra mỗi item. Phép đo N₁₀ lấy 10 láng giềng khác nguồn có hạng cao nhất để kiểm tra hubness ở phạm vi nhỏ hơn. Hub trong bảng là 20 item có bậc vào cao nhất, hòa thì ưu tiên `item_id` nhỏ hơn. [Cấu hình nhóm](../configs/rpg_main.yaml#L29) · [Lệnh Beauty của RPG](https://github.com/facebookresearch/RPG_KDD2025/blob/7dcf95ce9e08601810efdd1c850ed6dada5f97c2/README.md)

Trên CPU, cả 2.420.200 vị trí adjacency của mỗi checkpoint đều khớp với hai hàm dựng đồ thị RPG tại commit `7dcf95c`, kể cả thứ tự. Với seed 42, đối chiếu adjacency CPU và GPU cho thấy 1.010 hàng khác thứ tự và 12 hàng khác tập láng giềng (#24, chưa merge); mức lệch này không đáng kể với thống kê bậc vào. [Đối chiếu CPU, checksum và phiên bản](graph_robustness.json) · [Đối chiếu CPU/GPU](https://github.com/htr08/rpg-semantic-ids/blob/e50480b16f1609f6273e186c4efc3d429ac635a0/reports/rpg_graph_ablation.md)

## Bậc vào và độ phổ biến

Khoảng trong bảng là min–max qua ba seed. Đối chứng đồ thị ngẫu nhiên chọn đích đều không hoàn lại, bỏ tự nối và giữ đúng số cạnh ra của mỗi item. Đối chứng trọng số token ngẫu nhiên thay trọng số học được bằng mẫu N(0, 0,02²), vẫn dùng cùng mã OPQ và quy tắc dựng đồ thị.

| Phạm vi | Đồ thị | Độ lệch chuẩn bậc vào | Skewness | Bậc vào tối đa |
|---|---|---:|---:|---:|
| k = 200 | Trọng số đã train | 28,14–28,69 | 0,365–0,380 | 325–363 |
| k = 200 | Trọng số token ngẫu nhiên | 32,64–33,00 | 0,316–0,339 | 342–364 |
| k = 200 | Đồ thị ngẫu nhiên cùng bậc ra | 13,81–14,01 | 0,040–0,072 | 248–251 |
| N₁₀ | Trọng số đã train | 4,35–4,40 | 1,070–1,156 | 42–44 |
| N₁₀ | Trọng số token ngẫu nhiên | 4,20–4,24 | 1,019–1,032 | 42–44 |
| N₁₀ | Đồ thị ngẫu nhiên cùng bậc ra | 3,13–3,18 | 0,282–0,343 | 24–25 |

Đồ thị giải mã có nhiều item bậc vào cao hơn mốc ngẫu nhiên ở cả hai phạm vi. Thay trọng số token bằng mẫu ngẫu nhiên vẫn giữ phần lớn độ lệch phải, và hạng bậc vào của hai đồ thị dùng cùng mã OPQ tương quan ρ = 0,577–0,596 ở k = 200 (0,548–0,568 ở N₁₀). Đây là bằng chứng cấu trúc mã góp phần tạo hub. Ở k = 200, đối chứng trọng số ngẫu nhiên có độ lệch chuẩn cao hơn đồ thị đã train nhưng skewness thấp hơn ở cả ba seed; hai thước đo không cùng chiều nên chưa kết luận được train làm tăng hay giảm hubness. Ba checkpoint đã train có hạng bậc vào khá ổn định ở k = 200 (ρ = 0,798–0,819), nhưng từng cặp chỉ trùng 6–8 trong top-20.

Độ phổ biến tính bằng số lượt tương tác train, gồm lượt mua lặp. Ở k = 200, Spearman giữa bậc vào và độ phổ biến chỉ 0,001–0,018 (p = 0,87; 0,44; 0,047 ở seed 42, 43, 44). Qua ba seed có 4–5/20 hub thuộc nhóm 20% item phổ biến nhất, bằng kỳ vọng 4/20 nếu độc lập (với 5/20, P(X ≥ 5) = 0,371). Hai đối chứng cho thấy không thể đọc kết quả này thành "train tạo hub phổ biến".

| Phạm vi | Đồ thị | Spearman với độ phổ biến | Hub thuộc nhóm phổ biến |
|---|---|---:|---:|
| k = 200 | Trọng số đã train | 0,001–0,018 | 4–5/20 |
| k = 200 | Trọng số token ngẫu nhiên | 0,038–0,048 (p < 10⁻⁴) | 6–9/20 |
| k = 200 | Đồ thị ngẫu nhiên cùng bậc ra | −0,011 – −0,007 | 3–4/20 |
| N₁₀ | Trọng số đã train | 0,090–0,093 (p < 10⁻²²) | 8–9/20 |
| N₁₀ | Trọng số token ngẫu nhiên | 0,059–0,071 (p < 10⁻¹⁰) | 8–12/20 |
| N₁₀ | Đồ thị ngẫu nhiên cùng bậc ra | −0,012 – −0,011 | 3–5/20 |

Ở k = 200, đồ thị đã train liên hệ với độ phổ biến yếu hơn đối chứng cùng mã OPQ. Ở N₁₀ cả hai cùng có tương quan dương nhỏ và số hub phổ biến chồng lấn nhau. Bậc vào cũng tương quan dương với số lần xuất hiện trong top-10 của RPG ở seed 42 (ρ ≈ 0,188; #22, chưa merge, một seed). [Bảng từng seed](graph_robustness.json) · [Phân tích top-10 ở PR #22](https://github.com/htr08/rpg-semantic-ids/blob/b89a119ca5c94b2f8b398695fdb983b283f33739/reports/rq4_analysis.md#b%E1%BB%95-sung-rq3--hub-trong-top-10)

![Phân bố bậc vào và tương quan với độ phổ biến ở checkpoint seed 42, k = 200](figures/graph_hubness.png)

## Cộng đồng Louvain

Đồ thị OPQ seed 42 có 1.305.638 cạnh khi chuyển sang vô hướng và nối hai item nếu có cạnh theo ít nhất một hướng. Louvain qua 10 seed 42–51 cho 7–9 cộng đồng (7,50 ± 0,71), modularity 0,1189 ± 0,0010, tức cấu trúc cộng đồng yếu. Louvain chạy với resolution mặc định 1; với 12.101 item mà chỉ có 7–9 cộng đồng, giới hạn độ phân giải của modularity có thể đã gộp các nhóm nhỏ. Chưa thử resolution lớn hơn 1. Nhãn theo đường danh mục chính của RQ1 có 220 lớp lá và 43 lớp cấp 3.

| Phương pháp | NMI lá | AMI lá | NMI cấp 3 | AMI cấp 3 |
|---|---:|---:|---:|---:|
| Louvain, 10 seed | 0,222 ± 0,018 | 0,207 ± 0,017 | 0,221 ± 0,021 | 0,217 ± 0,021 |
| K-means văn bản, k = 7 | 0,449 | 0,439 | 0,525 | 0,523 |

Ở cùng mức 7 cụm của lượt Louvain seed 42 đã lưu trong `graph_robustness.json`, k-means trên embedding văn bản khớp nhãn danh mục rõ hơn. Mốc k-means dùng quy trình của C (chuẩn hóa L2, PCA 50 chiều, 5 lần khởi tạo) và chỉ chạy một seed (42), nên không có độ lệch chuẩn như dòng Louvain. Độ lệch chuẩn của bảng Louvain chỉ phản ánh thay đổi seed phân cụm trên một checkpoint. [Báo cáo từng lượt Louvain](graph_robustness.json) · [Quy trình k-means của C](../src/clustering.py)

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

Lặp lệnh đối chiếu cho seed 43 và 44, rồi chạy lại lệnh tổng hợp với `--reuse-artifacts` để ghi kết quả parity vào báo cáo JSON. Mỗi adjacency và mỗi lượt Louvain trong `--work-dir` có file `*.inputs.json` ghi SHA-256 của checkpoint, `.sem_ids`, config, manifest dữ liệu đã xử lý (và adjacency, seed Louvain). `--reuse-artifacts` từ chối dùng lại khi file này thiếu hoặc lệch đầu vào hiện tại, nên cache dựng trước khi có cơ chế này phải dựng lại. Adjacency và Louvain có thể lệch nhẹ giữa các máy và phiên bản PyTorch: chạy lại trên Windows với torch 2.4.1+cpu cho SHA adjacency khác JSON ở cả ba checkpoint, còn Louvain 10 seed cho trung bình 7,7 cộng đồng (báo cáo 7,50), NMI lá 0,225 (0,222) và seed 42 ra 8 cộng đồng thay vì 7. Kết luận không đổi. SHA-256 trong JSON chỉ dùng để truy nguồn lượt chạy đã báo cáo, không phải giá trị phải khớp khi tái lập. Trong lần kiểm tra này, dựng một adjacency mất khoảng 8–9 giây với bốn luồng PyTorch. Mỗi lượt Louvain mất khoảng 43–90 giây khi chạy hai tiến trình song song trên Windows.
