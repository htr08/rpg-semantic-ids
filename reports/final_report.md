# Báo cáo tổng kết

Khai phá cấu trúc ẩn sau Semantic ID: phân cụm, mẫu mua kèm và hiện tượng hub trong hệ gợi ý sinh RPG (KDD 2025).

Mỗi mục kỹ thuật mở đầu bằng một câu nêu kỹ thuật và bài giảng tương ứng (xem `knowledge_mapping.md`). Mọi số trong bảng truy được về một dòng trong `experiments/log.csv`.

## 1. Câu hỏi nghiên cứu và mục tiêu

## 2. Dữ liệu và tiền xử lý

## 3. Nền tảng RPG

## 4. RQ1 – Semantic ID như phép phân cụm

### 4.1. Độ đo phân cụm của OPQ, PQ, RQ, ngẫu nhiên
### 4.2. So sánh k-means, phân cấp, DBSCAN
### 4.3. Tương quan chất lượng cụm và NDCG

## 5. RQ2 – Khai phá mẫu mua kèm

### 5.1. FP-Growth và luật kết hợp
### 5.2. PrefixSpan và mẫu tuần tự
### 5.3. Nâng cấp chính: semantic ID có tín hiệu hành vi

Kỹ thuật: luật kết hợp (FP-Growth) và độ đo support, confidence, lift; kiểm định hoán vị để đối chiếu luật với phân cụm (bài giảng luật kết hợp, đánh giá phân cụm).

**ID lai `hyb`.** 24 mã văn bản (trùng 24 mã đầu của PQ) cộng 8 mã hành vi, lấy từ embedding SVD của ma trận đồng xuất hiện trên phần train, mỗi phần PCA whiten riêng rồi lượng tử hóa. Trên test, NDCG@10 (trung bình 3 seed ± độ lệch chuẩn) là 0,0455 ± 0,0008, so với OPQ 0,0420 ± 0,0018, PQ 0,0440 ± 0,0004, `hybshuf` (khối hành vi xáo giữa các item) 0,0435 ± 0,0012 và `text24` (bỏ khối hành vi) 0,0423 ± 0,0005. So với OPQ, `hyb` cao hơn 8,5% (Welch p = 0,063); các p-value trên 3 seed chỉ để tham khảo (`reports/behavior/hyb_vs_baselines.csv`, `reports/decisions.md` dòng 30/11 và 01/12).

**Độ khớp với luật mua kèm (T6 27/11).** Với cùng 200 cặp item của luật lift cao nhất, bảng nêu tỉ lệ cặp có từ t token chung trở lên (t là số nhỏ nhất để không quá 5% cặp ngẫu nhiên của chính ID đó đạt; t = 2 với ID 32 vị trí, 1 với khối 8 vị trí). Nguồn: `reports/hybrid_alignment.md`.

| ID | min_support 0,0005 | min_support 0,001 | min_support 0,002 |
|---|---:|---:|---:|
| OPQ | 11,0% | 15,5% | 17,6% |
| PQ | 13,0% | 15,5% | 18,6% |
| `hyb` | 85,5% | 68,5% | 70,6% |
| `hyb`, chỉ 8 mã hành vi | 89,0% | 78,0% | 73,5% |
| `hybshuf` | 10,0% | 12,5% | 14,7% |
| `hybshuf`, chỉ 8 mã hành vi đã xáo | 3,0% | 3,0% | 4,9% |

Tỉ lệ này ở cặp ngẫu nhiên là 1,0–1,1% với ID 32 vị trí và 3,6% với khối 8 vị trí. Kiểm định hoán vị hàng ID giữa các item trong cặp cho p < 0,001 với mọi ID chỉ dùng thông tin gắn đúng item, và p = 0,38–0,76 với khối hành vi đã xáo. Mức tăng của `hyb` nằm hoàn toàn ở khối hành vi. Khối này được sinh từ dữ liệu train, cùng nguồn sinh luật, nên mức khớp tăng một phần do cách tạo; bảng này không cho thấy ID lai gợi ý tốt hơn. Tỉ lệ khi hoán vị của `hyb` (28,2% ở 0,0005) cao hơn hẳn OPQ (3,1%): các item trong luật dùng chung nhiều mã hành vi với nhau (trung bình 1,44 mã trên 8 giữa các cặp ngẫu nhiên trong tập item của luật, so với 0,11 giữa 84 item phổ biến nhất), nên độ phổ biến không giải thích được điều này; phần lớn đến từ các item cùng cụm mua kèm (11 thành phần liên thông của đồ thị 200 cặp luật ở 0,0005): cặp cùng cụm, không tính cặp luật, chung trung bình 4,80 trên 8 mã, cặp khác cụm 0,46; cặp cùng cụm chiếm 21,7% số cặp nhưng 75,0% số mã chung. Phần khác cụm vẫn cao hơn toàn catalog (0,04), nên cụm không giải thích hết.

Tỉ lệ của `hyb` không tăng theo min_support như OPQ, PQ và `hybshuf` vì mỗi ngưỡng cho một tập cặp khác: tập 200 cặp ở 0,001 chỉ trùng 14 cặp với tập ở 0,0005. Ở 0,0005, 200 cặp được lấy từ 7.015 cặp nên có lift rất cao (nhỏ nhất 425, so với 130 ở 0,001), tập trung trên 84 item (so với 109), và các cặp này chung trung bình 5,4 trên 8 mã hành vi (so với 3,3). Mức 0,002 chỉ có 102 cặp. Vì vậy ba cột là ba phép đo trên ba tập cặp, không phải một đường theo ngưỡng.

**Tỉ lệ phủ của luật trên gợi ý đúng của RPG (T7 28/11).** Một user được phủ khi có luật X ⇒ Y từ train với X nằm trong lịch sử và nhãn test thuộc Y. Top-10 test của `main_s42–44` (OPQ) và `hyb_s42–44` xuất từ checkpoint; NDCG@10 của 6 ranking khớp số đã ghi, lệch không quá 2,5 × 10⁻⁹. Nguồn: `reports/rule_coverage.md`.

| Luật | Mốc: phủ trên mọi user test | Phủ trên gợi ý đúng, OPQ | Phủ trên gợi ý đúng, `hyb` |
|---|---:|---:|---:|
| `selected` (84.883 luật; min_support 0,0001, min_confidence 0,05) | 13,3% | 71,2% | 70,7% |
| `strong` (2.837 luật; min_support 0,001, min_confidence 0,1) | 2,3% | 20,2% | 19,2% |

Giá trị là trung bình 3 seed. Số user đúng tăng từ khoảng 1.627 (OPQ) lên khoảng 1.777 (`hyb`), nhưng tỉ lệ phủ không tăng. Nhóm user đúng ở `hyb` mà sai ở OPQ (cùng seed) được phủ 50,7–53,6% với luật `selected`, thấp hơn mức chung, và khác nhóm mất (46,7–49,1%) có ý nghĩa ở một trong ba seed (p = 0,025, 0,33, 0,31); hai checkpoint `hyb` khác seed cũng cho p = 0,031 ở một cặp. Với luật `strong`, p từ 0,19 đến 0,91. Vì vậy chưa có bằng chứng rằng mức tăng của `hyb` đi qua các cặp (lịch sử, nhãn) mà luật train biết. Các user dùng chung luật và chỉ có 3 seed nên khoảng tin cậy và p-value chỉ mang tính mô tả, chưa hiệu chỉnh đa so sánh.

**Kết luận.** ID lai khớp luật mua kèm mạnh hơn nhiều so với ID chỉ dùng văn bản, nhưng điều này một phần do khối hành vi và luật cùng lấy từ train; trên test, NDCG@10 của `hyb` cao hơn OPQ khoảng 8,5% và cao hơn các control (`hybshuf`, `text24`), còn phần tăng thêm của các gợi ý đúng không tập trung ở cặp mà luật mua kèm giải thích.


## 6. RQ3 – Đồ thị kNN và hiện tượng hub

### 6.1. Hubness và gợi ý quá mức
### 6.2. Cộng đồng Louvain
### 6.3. Nâng cấp phụ: đồ thị giảm hub

## 7. RQ4 – Coverage, long-tail, cold-start và phân khúc người dùng

## 8. Thảo luận

## 9. Hạn chế và hướng tiếp theo

## Phụ lục

- A. Bảng mapping kiến thức học phần
- B. Bảng kết quả đầy đủ
