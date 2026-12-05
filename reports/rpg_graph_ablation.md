# RQ3 — Ablation và đồ thị giảm hub

Thí nghiệm dùng phép cắt cạnh trên đồ thị kNN và đối chứng lấy mẫu ứng viên cùng ngân sách. Cả bốn cấu hình dùng checkpoint OPQ `main_s42` đã chọn trên validation, semantic ID OPQ và split test của Beauty. Lượt chấm giữ item đã xem. [Cấu hình thí nghiệm](../configs/rpg_graph_ablation.yaml) · [Protocol đánh giá](../docs/evaluation.md)

## Thiết kế

| Cấu hình | Cách tìm ứng viên |
|---|---|
| Đồ thị gốc | RPG gốc giữ 200 ứng viên mỗi hàng, 20 beam, 3 bước lan truyền. |
| Mutual kNN | Giữ cạnh giữa hai item khi cả hai cùng nằm trong danh sách láng giềng của nhau. |
| Giới hạn bậc vào | Giữ tối đa 200 cạnh vào mỗi item, ưu tiên hạng của item đích trong hàng nguồn, hòa thì ưu tiên ID nguồn nhỏ hơn. Chọn mức 200 trước khi chấm theo độ dài hàng của đồ thị gốc. |
| Bỏ đồ thị | Với từng user, lấy mẫu đều không hoàn lại đúng số item phân biệt mà đồ thị gốc đã thăm, rồi chấm tất cả ứng viên mẫu bằng trung bình logit token RPG. |

Mức rút cạnh nhẹ: mutual kNN bỏ 203.175/2.408.099 cạnh (8,4%), giới hạn bậc vào bỏ 128.616 cạnh (5,3%); số item đã thăm trung bình giảm 3,7% và 2,6%. Giới hạn 200 gần bậc vào trung bình (199) nên chỉ chạm các item có bậc vào trên mức trung bình.

Hai đồ thị rút cạnh dùng nguyên hàm lan truyền của RPG, với cùng trạng thái RNG ban đầu như lượt đồ thị gốc. Các ô trống trong bảng láng giềng lặp lại item nguồn để giữ hình dạng tensor. RPG gộp trùng trước khi chấm. Số cạnh và bậc vào chỉ tính cạnh giữa hai item khác nhau.

Đối chứng ngẫu nhiên khớp số item phân biệt đã thăm theo từng user. Tổng số phép chấm và thời gian xử lý có thể khác vì lan truyền có thể ghé lại một item qua nhiều bước. Số liệu hub trong top-10 dùng cùng 20 item có bậc vào cao nhất của đồ thị gốc cho cả bốn cấu hình.

## Đối chiếu trước khi so sánh

Lượt đồ thị gốc lặp lại đúng thứ tự top-10 của cả 22.363 user trong lượt xuất ranking ở PR #21. File ranking khớp SHA-256, Recall và NDCG của hai lượt giống nhau. So với adjacency CPU ở PR #18, adjacency GPU có cùng tập láng giềng ở 12.089/12.101 hàng. Có 1.010 hàng khác thứ tự và 12 hàng khác tập láng giềng. Thí nghiệm rút cạnh từ chính adjacency GPU đã dùng để chấm đối chứng. [Số liệu và checksum](rpg_graph_ablation.json)

## Kết quả gợi ý

| Cấu hình | Recall@10 | NDCG@10 | Coverage@10 | Long-tail@10 | Item đã thăm trung bình | p-value so với đồ thị gốc |
|---|---:|---:|---:|---:|---:|---:|
| Đồ thị gốc | 0,06851 | **0,03986** | 51,50% | 18,54% | 6.568,53 | — |
| Mutual kNN | 0,06837 | 0,03980 | 51,67% | 18,57% | 6.324,35 | 0,639 |
| Giới hạn bậc vào 200 | 0,06846 | 0,03984 | 51,72% | 18,62% | 6.395,19 | 0,791 |
| Bỏ đồ thị, lấy mẫu cùng ngân sách | 0,05156 | 0,03033 | **59,19%** | **23,10%** | 6.568,53 | 1,32 × 10⁻³⁰ |

Paired t-test hai phía dùng NDCG@10 theo user, với p-value chưa hiệu chỉnh. Khi lấy mẫu cùng ngân sách, NDCG@10 giảm **23,9%** so với dùng đồ thị. Coverage và long-tail tăng, cho thấy lượt lấy mẫu đưa nhiều sản phẩm vào top-10 hơn nhưng tìm item đích kém hơn. Ở mức bỏ 5–8% cạnh, hai cách rút cạnh chỉ làm NDCG@10 thay đổi dưới 0,00006 ở checkpoint này; chưa thử mức rút mạnh hơn (nếu thử, cần chọn mức trên validation trước khi chấm test).

Không nhãn test nào là item đã xem, nên item đã xem trong top-10 luôn là lượt trượt. Chỉ tính các vị trí top-10 là item chưa xem (không bù item mới), thứ tự không đổi: lượt bỏ đồ thị vẫn phủ nhiều hơn, nên mức tăng coverage không đến từ item đã xem.

| Cấu hình | Vị trí top-10 là item đã xem | Coverage@10 (chưa xem) | Long-tail@10 (chưa xem) |
|---|---:|---:|---:|
| Đồ thị gốc | 5,25% | 50,88% | 18,93% |
| Mutual kNN | 5,26% | 51,00% | 18,97% |
| Giới hạn bậc vào 200 | 5,25% | 51,07% | 19,01% |
| Bỏ đồ thị, lấy mẫu cùng ngân sách | 4,32% | **58,63%** | **23,57%** |

## Hubness và mức xuất hiện trong top-10

| Cấu hình | Cạnh có hướng | Độ lệch chuẩn bậc vào | Skewness bậc vào | P99 bậc vào | Bậc vào tối đa | Spearman bậc vào ↔ top-10 | Số vị trí của 20 hub gốc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Đồ thị gốc | 2.408.099 | 28,14 | 0,365 | 274 | 347 | 0,188 | 964 (0,431%) |
| Mutual kNN | 2.204.924 | 13,88 | −1,189 | 199 | 199 | 0,179 | 971 (0,434%) |
| Giới hạn bậc vào 200 | 2.279.483 | 15,65 | −1,410 | 200 | 200 | 0,138 | 973 (0,435%) |
| Bỏ đồ thị, lấy mẫu cùng ngân sách | — | — | — | — | — | — | 1.232 (0,551%) |

Rút cạnh xóa đuôi phải của phân bố bậc vào (skewness 0,365 → −1,19 và −1,41). Skewness âm do nhiều item dồn ở mức trần (mutual kNN: bậc vào không vượt bậc ra 199; giới hạn bậc vào: P99 bằng tối đa, 200), không phải do xuất hiện "hub ngược". Dù vậy, 20 hub gốc vẫn xuất hiện với tỉ lệ tương đương trong top-10. Tương quan giữa bậc vào của chính đồ thị và số lần xuất hiện trong top-10 giảm từ 0,188 xuống 0,138 với giới hạn bậc vào; so với bậc vào của đồ thị gốc (adjacency CPU ở RQ3), tương quan gần như không đổi (0,188; 0,187; 0,186).

Lượt bỏ đồ thị có nhiều vị trí của 20 hub hơn đồ thị gốc (1.232 so với 964, khoảng +28%) và tương quan với bậc vào của đồ thị gốc cao hơn (ρ = 0,207 so với 0,188). Bỏ đồ thị không làm hub xuất hiện ít đi, nên không thấy đồ thị là nguyên nhân đưa hub vào top-10. Không suy ra mạnh hơn được, vì tập ứng viên của hai cấu hình khác nhau: đồ thị thăm các item gần nhau, cạnh tranh với hub mạnh hơn mẫu đều. Ở mức bỏ 5–8% cạnh trên seed 42, cắt cạnh làm giảm hubness theo cấu trúc, còn mức xuất hiện của các hub gốc thay đổi rất ít.

Mọi kết quả trên dùng một checkpoint (`main_s42`) và một trạng thái RNG giải mã; chưa chạy cho seed 43, 44 hay checkpoint Hybrid. Chênh lệch NDCG@10 của hai cách rút cạnh (dưới 0,00006) nhỏ hơn độ lệch chuẩn do seed giải mã đo trên checkpoint Hybrid ở PR #21 (khoảng 0,00007), nên chỉ kết luận được là không thấy thay đổi.

## Tái lập

Chuẩn bị cache RPG và thư mục dữ liệu chung theo hướng dẫn xuất ranking. Lệnh chạy cả bốn cấu hình và ghi `rankings.jsonl`, `visited.json` cùng `summary.json` ở thư mục của mỗi lượt. File `summary.json` cấp trên tổng hợp các lượt và ghi checksum đầu vào. Hai tham số đối chiếu lấy ranking của PR #21 và adjacency CPU của PR #18. [Hướng dẫn chuẩn bị cache RPG](../docs/evaluation.md#xuất-ranking-test-từ-checkpoint-rpg)

```bash
python -m scripts.run_graph_ablation \
  --repo experiments/rpg_upstream --root experiments/rpg_ranking_export \
  --checkpoint experiments/rpg_ranking_export/ckpt/main_s42/main_s42-run_rpg.py-Nov-14-2026_16-24-f3eab8.pth \
  --reference-rankings experiments/rpg_ranking_export/main_s42/test/rankings.jsonl \
  --reference-adjacency experiments/graph_hubness/adjacency.npy \
  --output-dir experiments/rpg_graph_ablation
python -m scripts.summarize_graph_ablation
```

Lệnh thứ hai chạy trên CPU từ các `rankings.jsonl` đã ghi: kiểm SHA-256 của từng ranking, rồi thêm khóa `post_hoc` (độ đo trên item chưa xem, Spearman với bậc vào của adjacency CPU ở RQ3) vào báo cáo JSON.
