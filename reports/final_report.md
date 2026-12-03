# Báo cáo tổng kết

Khai phá cấu trúc ẩn sau Semantic ID: phân cụm, mẫu mua kèm và hiện tượng hub trong hệ gợi ý sinh RPG (KDD 2025).

Mỗi mục kỹ thuật mở đầu bằng một câu nêu kỹ thuật và bài giảng tương ứng (xem `knowledge_mapping.md`). Mọi số trong bảng truy được về một dòng trong `experiments/log.csv`.

## 1. Câu hỏi nghiên cứu và mục tiêu

## 2. Dữ liệu và tiền xử lý

## 3. Nền tảng RPG

## 4. RQ1 – Semantic ID như phép phân cụm

### 4.1. Độ đo phân cụm của OPQ, PQ, RQ, ngẫu nhiên
### 4.2. So sánh k-means, phân cấp, DBSCAN

Mục này áp dụng phân cụm phẳng (k-means), phân cụm phân cấp (liên kết Ward) và phân cụm dựa trên mật độ (DBSCAN), đánh giá bằng silhouette, Davies–Bouldin và ARI (xem `knowledge_mapping.md`, hàng "So sánh k-means / phân cấp / DBSCAN").

**Thiết lập.** Đầu vào là embedding `sentence-t5-base` của 12.101 item (768 chiều, chuẩn hóa L2), giảm xuống 50 chiều bằng PCA (giữ 69,5% phương sai). Ward và k-means chạy trên cùng mẫu 5.000 item với k ∈ {64, 256, 1024}; k-means chạy thêm trên không gian 768 chiều. DBSCAN chạy trên toàn bộ item với khoảng cách cosine, MinPts ∈ {5, 10, 20}, eps lấy tại điểm gãy và tại các phân vị 0,50 / 0,75 / 0,90 của đường k-distance (PCA 50 và 20 chiều; 24 cấu hình). Silhouette dùng khoảng cách cosine trên mẫu 5.000 điểm; Davies–Bouldin dùng khoảng cách Euclid; với DBSCAN cả hai chỉ tính trên điểm không nhiễu. Cột "token chung" là số vị trí (trong 32) có cùng mã OPQ của một cặp item, trung bình trên mọi cặp. Nguồn số liệu: `clustering_hier_dbscan.md` và `.json`. Cột thời gian trong file nguồn đo khi CPU chạy song song với tiến trình khác nên không dùng để so tốc độ.

**Bảng 4.2a. Ward và k-means trên mẫu 5.000 item.** Dòng "768" đo silhouette và Davies–Bouldin trong không gian 768 chiều, không so trực tiếp với dòng 50 chiều.

| Thuật toán | Chiều | k | Silhouette | Davies–Bouldin | Cụm đơn lẻ | ARI với token đầu | Token chung: cùng cụm | khác cụm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ward | 50 | 64 | 0,112 | 2,619 | 0 | 0,0074 | 0,274 | 0,141 |
| k-means | 50 | 64 | 0,158 | 2,508 | 0 | 0,0072 | 0,283 | 0,141 |
| k-means | 768 | 64 | 0,091 | 3,220 | 0 | 0,0074 | 0,284 | 0,141 |
| Ward | 50 | 256 | 0,114 | 2,336 | 0 | 0,0119 | 0,470 | 0,142 |
| k-means | 50 | 256 | 0,118 | 2,455 | 0 | 0,0114 | 0,481 | 0,142 |
| k-means | 768 | 256 | 0,093 | 2,803 | 1 | 0,0125 | 0,487 | 0,142 |
| Ward | 50 | 1024 | 0,170 | 1,606 | 14 | 0,0121 | 0,990 | 0,142 |
| k-means | 50 | 1024 | 0,111 | 1,672 | 92 | 0,0114 | 0,875 | 0,142 |
| k-means | 768 | 1024 | 0,114 | 1,763 | 155 | 0,0119 | 0,887 | 0,142 |

Số token chung trung bình của mọi cặp trong mẫu là 0,143.

**Bảng 4.2b. DBSCAN (cosine, toàn bộ item) tại eps ở điểm gãy.**

| PCA | MinPts | eps | Số cụm | Tỉ lệ nhiễu | Cụm lớn nhất / mọi item |
|---:|---:|---:|---:|---:|---:|
| 50 | 5 | 0,315 | 4 | 4,3% | 95,6% |
| 50 | 10 | 0,360 | 2 | 1,8% | 98,1% |
| 50 | 20 | 0,407 | 1 | 0,6% | 99,4% |
| 20 | 5 | 0,182 | 2 | 3,6% | 96,4% |
| 20 | 10 | 0,212 | 1 | 1,9% | 98,1% |
| 20 | 20 | 0,243 | 1 | 1,2% | 98,8% |

Trong 24 cấu hình đã chạy, 2 cấu hình có ít nhất 2 cụm và cụm lớn nhất dưới 50% số item. Cả hai dùng MinPts = 5 với eps ở phân vị 0,50, có 56 cụm, 34,7% điểm bị gán nhiễu và silhouette âm trên điểm không nhiễu (−0,279 ở PCA 50; −0,294 ở PCA 20).

![Đường k-distance, PCA 50 chiều](figures/dbscan_kdistance.png)

*Hình 4.2a. Đường k-distance của DBSCAN trên PCA 50 chiều; chấm đánh dấu eps tại điểm gãy.*

![Bản đồ PCA 2 chiều tô theo cụm k-means và theo token đầu của semantic ID](figures/embedding_map_clusters_tokens.png)

*Hình 4.2b. Bản đồ PCA 2 chiều của 12.101 item (hai thành phần đầu giữ 17,4% phương sai). Trái: cụm k-means (k = 64, PCA 50 chiều). Phải: token đầu của semantic ID OPQ. Mỗi panel chỉ tô màu 8 nhóm lớn nhất (19% và 6% số item), phần còn lại màu xám. K-means của hình chạy riêng trên toàn bộ 12.101 item, khác mẫu 5.000 item của Bảng 4.2a.*

**Nhận xét.**

- Silhouette của mọi cấu hình k-means và Ward nằm trong khoảng 0,09–0,17, dưới ngưỡng 0,25 mà Kaufman và Rousseeuw (1990, *Finding Groups in Data*, Wiley) coi là chưa có cấu trúc cụm đáng kể (dùng làm mốc tham khảo, vì silhouette ở đây tính theo cosine trên PCA 50 chiều). Hai độ đo phụ thuộc k nên chỉ so sánh được cùng k. Ở k = 64, k-means (50 chiều) hơn Ward ở cả hai độ đo (silhouette 0,158 so với 0,112; Davies–Bouldin 2,508 so với 2,619). Ở k = 256 kết quả tách đôi: Ward có Davies–Bouldin thấp hơn (2,336 so với 2,455), k-means có silhouette cao hơn (0,118 so với 0,114). Ở k = 1024 Ward hơn ở cả hai độ đo (0,170 và 1,606 so với 0,111 và 1,672) nhưng kèm 14 cụm đơn lẻ (k-means: 92).
- Chạy k-means trên 768 chiều không cải thiện so với 50 chiều: silhouette thấp hơn ở k = 64 và k = 256, gần bằng ở k = 1024, và số cụm đơn lẻ nhiều hơn ở k = 1024 (155 so với 92). Silhouette và Davies–Bouldin ở hai không gian không cùng thang; ARI với token đầu và số token chung so sánh được giữa hai không gian và gần như không đổi (ARI 0,0074 so với 0,0072 ở k = 64 và 0,0125 so với 0,0114 ở k = 256).
- DBSCAN không tách được cụm trên embedding này: ở điểm gãy, cụm lớn nhất chiếm 95,6–99,4% số item; hai cấu hình duy nhất cho nhiều cụm cân bằng (MinPts = 5, eps ở phân vị 0,50) đều có 34,7% nhiễu và silhouette âm.
- ARI giữa mọi phân hoạch k-means và Ward với token đầu của OPQ nằm trong khoảng 0,007–0,013 (DBSCAN ≈ 0): cao hơn ARI giữa hai token OPQ khác nhau (0,0013) và mốc xáo trộn (≈ 0) theo `semantic_alignment.md`, nhưng vẫn rất thấp. Mỗi token OPQ mã hóa một không gian con riêng của vector nên ARI với token đầu không phải phép thử trực tiếp về việc ID trùng cụm toàn vector. Cặp item cùng cụm có nhiều token chung hơn cặp khác cụm: gấp khoảng 2 lần ở k = 64 (0,27–0,28 so với 0,141), gấp khoảng 3,3–3,4 lần ở k = 256 (0,47–0,49 so với 0,142). Ở k = 1024 cụm trung vị chỉ 4 item nên các cặp cùng cụm là các item rất gần nhau trong embedding (0,88–0,99 token chung); số liệu hiện có chưa phân rã thêm.
- Trên Hình 4.2b, 8 cụm k-means lớn nhất chiếm các vùng khác nhau của mặt phẳng PCA, có chồng lấn với phần còn lại, còn các item cùng token đầu rải khắp mặt phẳng; mặt phẳng chỉ giữ 17,4% phương sai nên hình chỉ minh họa, kết luận dựa trên ARI ở trên.

**Kết luận mục 4.2.** Trên embedding văn bản `sentence-t5-base`, k-means và Ward cho phân hoạch có cấu trúc yếu (silhouette 0,09–0,17), DBSCAN không tách được cụm (một cụm chiếm ≥ 95,6% item tại điểm gãy ở mọi cấu hình), và semantic ID OPQ không trùng với phân hoạch toàn vector (ARI với token đầu ≤ 0,013) dù cặp item cùng cụm chia sẻ nhiều token hơn cặp khác cụm.
### 4.3. Tương quan chất lượng cụm và NDCG

## 5. RQ2 – Khai phá mẫu mua kèm

Mục này khai phá mẫu mua kèm bằng luật kết hợp (FP-Growth) và mẫu tuần tự (PrefixSpan), rồi đối chiếu với semantic ID (xem `knowledge_mapping.md`, hàng "FP-Growth, AR-Rec" và "PrefixSpan, đối chiếu luật ↔ semantic ID"). Giao dịch là tập item duy nhất trong phần train của mỗi user (22.363 giao dịch, 12.101 item); validation và test không dùng để sinh luật.

### 5.1. FP-Growth và luật kết hợp

Luật kết hợp X ⇒ Y được đo bằng support, confidence và lift (bài giảng "Phát hiện luật kết hợp – FP-Growth").

**Bảng 5.1a. FP-Growth theo min_support** (min_confidence = 0,1; |X ∪ Y| ≤ 4; nguồn `fpgrowth_top_rules.md`).

| min_support | Đếm tối thiểu | Item phổ biến | Tập phổ biến | Luật | Luật 1 item ⇒ 1 item | Item có trong luật | Lift trung vị |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,0005 | 12 | 3.218 | 69.033 | 656.681 | 13.127 | 514 | 353,1 |
| 0,001 | 23 | 1.452 | 4.698 | 20.024 | 2.837 | 245 | 182,7 |
| 0,002 | 45 | 601 | 716 | 290 | 204 | 66 | 102,7 |

Lift bị chặn trên bởi 1 / max(sup(X), sup(Y)); ở các luật đứng đầu, số đếm X ∪ Y chỉ 12 giao dịch nên lift lớn (tới 1.863,6) không đồng nghĩa với quan hệ mua kèm bền vững. Ở mức 0,001, trong 200 cặp có lift cao nhất có 89 cặp cùng thương hiệu, 19 cặp khác thương hiệu và 92 cặp có ít nhất một item thiếu thương hiệu.

**Luật cấp nhóm.** Khi luật cấp item thưa, item được gộp lên cấp thương hiệu hoặc danh mục (độ sâu d của đường dẫn `categories`). Hit rate là tỉ lệ nhóm của item validation nằm trong hợp hậu quả của các luật áp dụng được, tính trên user được phủ; Popularity chọn cùng số nhóm phổ biến nhất (nguồn `group_rules.md`, |X ∪ Y| ≤ 3).

**Bảng 5.1b. Luật cấp item và cấp nhóm trên validation.**

| Cấp | Số nhóm | min_support | Luật | Coverage | Hit rate: luật | Hit rate: Popularity cùng kích thước |
|---|---:|---:|---:|---:|---:|---:|
| item | 12.101 | 0,0005 | 119.967 | 0,391 | 0,139 | 0,033 |
| thương hiệu | 2.041 | 0,005 | 978 | 0,676 | 0,251 | 0,241 |
| danh mục, d = 2 | 10 | 0,005 | 123 | 1,000 | 0,909 | 0,992 |
| danh mục, d = 3 | 54 | 0,005 | 3.740 | 1,000 | 0,900 | 0,919 |
| danh mục, d = 4 | 202 | 0,005 | 5.007 | 1,000 | 0,692 | 0,650 |

Luật cấp item phủ ít user (39,1%) nhưng vượt Popularity cùng kích thước rõ rệt (0,139 so với 0,033). Luật danh mục phủ toàn bộ user, luật thương hiệu phủ 67,6%. So với Popularity cùng kích thước, luật cấp nhóm vượt nhẹ ở thương hiệu (+0,010) và d = 4 (+0,042), không vượt ở d = 2 và d = 3; chênh lệch chưa được kiểm định thống kê. Hit rate chỉ tính trên user được phủ và có item validation thuộc ít nhất một nhóm (cấp thương hiệu: 13.197 user), và hậu quả được tính cả khi nhóm đã có trong lịch sử.

**AR-Rec.** AR-Rec xếp hạng hậu quả của các luật có tiền đề nằm trong lịch sử user theo confidence × lift, bổ sung Popularity khi thiếu. Cấu hình được chọn trên validation từ lưới 105 cấu hình: |X ∪ Y| = 2, min_support = 0,0001 (đếm tối thiểu 3 user), min_confidence = 0,05, 84.883 luật. Bảng dưới chấm cấu hình này một lần trên test. ItemKNN có hai bản: bản mặc định (k = 100, shrink = 0, cài lại theo RecBole, sai khác bằng 0 so với số đã lưu) và bản chọn trên validation từ lưới k ∈ {50, 100, 200} × shrink ∈ {0, 10, 50, 100, 200} theo cùng tiêu chí với AR-Rec (k = 50, shrink = 50), để AR-Rec không chỉ được đặt cạnh một mô hình chưa tinh chỉnh (nguồn `arrec_vs_itemknn.md`, toàn catalog, giữ item đã xem).

**Bảng 5.1c. AR-Rec và ItemKNN (test).**

| Mô hình | Recall@10 | NDCG@10 | Coverage@10 | Long-tail@10 |
|---|---:|---:|---:|---:|
| ItemKNN (mặc định) | 0,0444 | 0,0232 | 0,984 | 0,725 |
| ItemKNN (chọn trên validation) | 0,0548 | 0,0285 | 0,978 | 0,351 |
| AR-Rec | 0,0562 | 0,0310 | 0,235 | 0,123 |

Hiệu NDCG@10 theo user (AR-Rec − ItemKNN) là +0,0078 so với bản mặc định (khoảng tin cậy 95% [+0,0061; +0,0094], p = 1,05 × 10⁻²⁰) và +0,0024 so với bản chọn trên validation ([+0,0009; +0,0040], p = 2,3 × 10⁻³); hiệu Recall@10 là +0,0118 (p = 2,6 × 10⁻¹⁵) và +0,0014 ([−0,0012; +0,0041], p = 0,295). AR-Rec có luật khớp cho 94,8% user ở test. Test không dùng để chọn cấu hình nên các hiệu này không chịu thiên lệch do chọn. Tham chiếu: SASRec-BCE đạt 0,0224 ± 0,0002 và RPG (code gốc, 3 seed) đạt 0,0420 ± 0,0018 (`decisions.md`, `experiments/log.csv`).

**Đối chiếu luật với semantic ID.** Với mỗi mức min_support, lấy các cặp item của 200 luật 1 item ⇒ 1 item có lift cao nhất (ở 0,002 chỉ có 102 cặp), đếm số vị trí token OPQ trùng nhau của mỗi cặp, rồi so với cặp ngẫu nhiên chọn đều trong catalog và với kiểm định hoán vị hàng ID giữa các item có mặt trong cặp (giữ nguyên bậc từng item). Ngưỡng "nhiều token chung" là t = 2, số nhỏ nhất để không quá 5% cặp ngẫu nhiên có ≥ t token chung (nguồn `semantic_alignment.md`).

**Bảng 5.1d. Số token chung của cặp trong luật lift cao nhất.**

| min_support | Cặp | Token chung TB: luật | ngẫu nhiên | hoán vị | Tỉ lệ ≥ 2 token: luật | ngẫu nhiên | hoán vị | p (tỉ lệ ≥ 2) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,0005 | 200 | 0,650 | 0,145 | 0,245 | 0,110 | 0,010 | 0,031 | 0,0002 |
| 0,001 | 200 | 0,755 | 0,145 | 0,185 | 0,155 | 0,010 | 0,019 | 0,0002 |
| 0,002 | 102 | 0,873 | 0,145 | 0,227 | 0,176 | 0,010 | 0,028 | 0,0002 |

p-value nhỏ nhất đo được là 1/(1 + 5000) do kiểm định dùng 5000 hoán vị. Tách theo thương hiệu ở min_support = 0,001: 89 cặp cùng thương hiệu có trung bình 1,112 token chung, 19 cặp khác thương hiệu 0,368 và 92 cặp thiếu thương hiệu 0,489. Đối chứng hoán vị trong từng (thương hiệu, nhóm tần suất) cho cặp cùng thương hiệu có p = 0,0002 (trung bình) ở 0,001 và 0,0034 ở 0,002, nhưng p = 0,41 ở 0,0005 (34 cặp), tức ở mức thấp nhất chưa phân biệt được với việc dùng chung thương hiệu và tần suất. Hai nhóm còn lại chưa có đối chứng riêng.

![Tỉ lệ cặp có ít nhất 2 token chung](figures/rq2_rules_vs_tokens.png)

*Hình 5.1. Tỉ lệ cặp có ≥ 2 token chung trong 200 cặp (102 ở min_support 0,002) của luật lift cao nhất, so với hoán vị hàng ID và cặp ngẫu nhiên (số liệu Bảng 5.1d; `src/rq2_figures.py`).*

**Kết luận mục 5.1 (RQ2).** Token OPQ phản ánh luật mua kèm ở mức yếu: ở min_support = 0,001, 200 cặp lift cao nhất có trung bình 0,755 token chung trên 32 vị trí so với 0,145 ở cặp ngẫu nhiên (0,185 khi hoán vị), và chỉ 15,5% cặp có ≥ 2 token chung (so với 1,0% ngẫu nhiên, p ≈ 2 × 10⁻⁴), nên 84,5% trong 200 cặp có lift cao nhất không chia sẻ ≥ 2 token trong semantic ID (chênh lệch so với ngẫu nhiên gấp khoảng 16 lần nhưng mức tuyệt đối thấp); AR-Rec trên luật 1 item ⇒ 1 item vượt Popularity 0,0294 NDCG@10 ở validation (sai số chuẩn 0,00105; `ar_rec_sweep.md`) và vượt ItemKNN mặc định 0,0078 và ItemKNN đã chọn trên validation 0,0024 NDCG@10 ở test (p ≈ 1 × 10⁻²⁰ và 2 × 10⁻³; Recall@10 không còn khác biệt có ý nghĩa với bản đã chọn) dù chỉ phủ 23,5% catalog trong top-10 so với 97,8–98,4% của ItemKNN, nên tín hiệu đồng xuất hiện có giá trị dự báo trong khi semantic ID chia sẻ tín hiệu đó ở mức thấp. Căn cứ này ủng hộ việc chốt nâng cấp chính (semantic ID có tín hiệu hành vi) ở Cổng 3.

### 5.2. PrefixSpan và mẫu tuần tự

Mẫu tuần tự ⟨a, b⟩ là cặp item xuất hiện theo thứ tự trong chuỗi train của user, không cần liền kề; support là tỉ lệ chuỗi chứa mẫu (bài giảng "Khai phá mẫu tuần tự – mở rộng của luật kết hợp"). PrefixSpan chạy trên 22.363 chuỗi train có thứ tự với độ dài mẫu ≤ 3, cùng ngưỡng đếm với FP-Growth (nguồn `prefixspan_patterns.md`).

**Bảng 5.2a. Mẫu tuần tự so với tập phổ biến không thứ tự.**

| min_support | Cặp phổ biến (không thứ tự) | Mẫu độ dài 2 | Cặp có cả hai hướng đạt ngưỡng | Tập 3 item phổ biến | Mẫu độ dài 3 |
|---:|---:|---:|---:|---:|---:|
| 0,0005 | 7.070 | 6.086 | 183 | 19.097 | 6.289 |
| 0,001 | 1.423 | 936 | 7 | 1.030 | 190 |
| 0,002 | 102 | 48 | 0 | 12 | 2 |

Số mẫu có thể lớn hơn hoặc nhỏ hơn số tập không thứ tự vì thứ tự chia số đếm của mỗi cặp thành hai phần (không user nào lặp item trong train). Có 55,9% tương tác train thuộc nhóm trùng (user, timestamp), và thứ tự giữa chúng theo số dòng file gốc, trùng với thứ tự ASIN; ở min_support = 0,0005, số mẫu độ dài 2 là 6.086 theo chuỗi, 5.172 khi chỉ tính thứ tự chặt và 5.936–5.974 khi hoán vị ngẫu nhiên thứ tự trong cùng ngày.

**Thứ tự có thêm thông tin không.** Mỗi cặp được xét xem hướng chiếm ưu thế có ≥ 80% số user hay không, so với kỳ vọng nếu mỗi user chọn thứ tự độc lập với xác suất 1/2 (nguồn `sequence_order.md`).

**Bảng 5.2b. Cặp có hướng rõ ràng (mọi user).**

| Cách xác định thứ tự | Đếm tối thiểu | Số cặp | Tỉ lệ hướng ≥ 80% | Kỳ vọng nếu ngẫu nhiên | Cặp có ý nghĩa (BH, FDR 0,05) | Hướng trùng thứ tự thời gian item |
|---|---:|---:|---:|---:|---:|---:|
| theo chuỗi | 12 | 7.070 | 0,747 | 0,017 | 5.506 (77,9%) | 0,96 |
| theo chuỗi | 23 | 1.423 | 0,623 | 0,001 | 1.050 (73,8%) | 0,90 |
| chặt | 12 | 6.171 | 0,778 | 0,018 | 4.889 (79,2%) | 0,98 |
| chặt | 23 | 968 | 0,744 | 0,002 | 776 (80,2%) | 0,96 |

"Hướng trùng thứ tự thời gian item" là tỉ lệ cặp có ý nghĩa mà hướng trùng với việc item có mốc review trung vị sớm hơn đứng trước. Khi phân tầng theo khoảng cách mốc trung vị (đếm tối thiểu 12, thứ tự chặt), tỉ lệ cặp có hướng ≥ 80% tăng từ 0,472 (0–30 ngày) lên 0,880 (30–90 ngày), 0,960 (90–365 ngày) và 1,000 (từ 365 ngày). Ở nhóm user nhẹ (độ dài train ≤ 19) chỉ còn 368 cặp đạt đếm tối thiểu 12 (so với 7.070) và 104 cặp đạt 23 (so với 1.423), nên không so trực tiếp tập cặp; tỉ lệ hướng ≥ 80% là 0,622 (đếm 12) và 0,692 (đếm 23), so với 0,747 và 0,623 ở mọi user.

**Giá trị dự báo của thứ tự (validation, AR-Rec 1 item ⇒ 1 item, đếm tối thiểu 3).** Mọi biến thể dùng cùng tập luật ứng viên và chỉ khác trọng số: "không thứ tự" dùng số đếm {a, b}, "thuận" dùng số user có a trước b cho luật a ⇒ b, "ngược" dùng số user có b trước a (đối chứng).

**Bảng 5.2c. AR-Rec có hướng so với không thứ tự (validation, đếm tối thiểu 3).**

| Biến thể | User có luật | NDCG@10 | NDCG@10, nhãn trùng ngày | NDCG@10, nhãn muộn hơn |
|---|---:|---:|---:|---:|
| không thứ tự | 91,9% | 0,0373 | 0,0519 | 0,0240 |
| thuận (theo chuỗi) | 90,6% | 0,0418 | 0,0607 | 0,0246 |
| thuận (chặt) | 89,5% | 0,0283 | 0,0342 | 0,0229 |
| ngược (theo chuỗi) | 90,6% | 0,0213 | 0,0248 | 0,0182 |

Luật thuận theo chuỗi cao hơn luật không thứ tự 0,0045 NDCG@10 (khoảng tin cậy 95% [+0,0034; +0,0056], p = 4,4 × 10⁻¹⁶; ở đếm tối thiểu 12: +0,0024, p = 1,6 × 10⁻⁹) và cao hơn luật ngược 0,0204. Mức tăng tập trung ở user có nhãn validation trùng ngày với item train cuối (10.662 / 22.363 user), nơi thứ tự do quy tắc phá hòa theo ASIN quyết định (0,0607 so với 0,0519); ở user có nhãn muộn hơn, hai biến thể gần bằng nhau (0,0246 so với 0,0240). Khi hoán vị ngẫu nhiên thứ tự các item trùng ngày, NDCG@10 của luật thuận giảm còn 0,0346–0,0354, thấp hơn luật không thứ tự (0,0373), và luật ngược tăng lên 0,0300–0,0311. Luật thuận chặt (loại cặp trùng ngày) thấp hơn luật không thứ tự 0,0090, nhưng bỏ toàn bộ cặp trùng ngày (55,9% tương tác train).

![NDCG@10 của AR-Rec không thứ tự, thuận, thuận chặt và ngược](figures/rq2_order_prediction.png)

*Hình 5.2. NDCG@10 trên validation của các biến thể AR-Rec (đếm tối thiểu 3), tách theo nhãn validation trùng ngày hoặc muộn hơn item train cuối (số liệu Bảng 5.2c; `src/rq2_figures.py`).*

**Kết luận mục 5.2.** Thứ tự mua mang thông tin về hướng của cặp (ở min_support = 0,0005, 74,7% cặp phổ biến có hướng ≥ 80% theo thứ tự theo chuỗi và 77,8% theo thứ tự chặt, so với kỳ vọng 1,7–1,8% nếu ngẫu nhiên) nhưng hướng này chủ yếu trùng với việc item nào xuất hiện sớm hơn (96% cặp có ý nghĩa ở min_support = 0,0005, 90% ở 0,001), và mức cải thiện +0,0045 NDCG@10 của luật thuận so với không thứ tự đến chủ yếu từ user có nhãn trùng ngày, nơi quy tắc phá hòa theo ASIN quyết định thứ tự, nên chưa chứng minh được thứ tự mua có thêm thông tin dự báo.

**Hạn chế.** Phép đo hướng chỉ cho thấy tương quan với thời điểm review, chưa tách hành vi mua kèm khỏi thời điểm item xuất hiện hoặc thói quen review theo đợt; ở min_support = 0,0005, 1% user (224 user) đóng góp 75,4% lượt (user, cặp) của các cặp có hướng ≥ 80% nên số đếm ≥ 12 không tương đương 12 user độc lập về hành vi. Luật tuần tự có lift và gộp item lên cấp danh mục cho mẫu tuần tự chưa được thực hiện.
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

Tỉ lệ này ở cặp ngẫu nhiên là 1,0–1,1% với ID 32 vị trí và 3,6% với khối 8 vị trí. Kiểm định hoán vị hàng ID giữa các item trong cặp cho p < 0,001 với mọi ID chỉ dùng thông tin gắn đúng item, và p = 0,38–0,76 với khối hành vi đã xáo. Mức tăng của `hyb` nằm hoàn toàn ở khối hành vi. Khối này được sinh từ dữ liệu train, cùng nguồn sinh luật, nên mức khớp tăng một phần do cách tạo; bảng này không cho thấy ID lai gợi ý tốt hơn. Tỉ lệ khi hoán vị của `hyb` (28,2% ở 0,0005) cao hơn hẳn OPQ (3,1%): các item trong luật dùng chung nhiều mã hành vi với nhau (trung bình 1,44 mã trên 8 giữa các cặp ngẫu nhiên trong tập item của luật, so với 0,11 giữa 84 item phổ biến nhất), nên độ phổ biến không giải thích được điều này; nguyên nhân là các item trong luật thuộc cùng vài cụm mua kèm.

**Tỉ lệ phủ của luật trên gợi ý đúng của RPG (T7 28/11).** Một user được phủ khi có luật X ⇒ Y từ train với X nằm trong lịch sử và nhãn test thuộc Y. Top-10 test của `main_s42–44` (OPQ) và `hyb_s42–44` xuất từ checkpoint; NDCG@10 của 6 ranking khớp số đã ghi, lệch không quá 2 × 10⁻⁹. Nguồn: `reports/rule_coverage.md`.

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
