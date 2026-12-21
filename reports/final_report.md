# Báo cáo tổng kết

Khai phá cấu trúc ẩn sau Semantic ID: phân cụm, mẫu mua kèm và hiện tượng hub trong hệ gợi ý sinh RPG (KDD 2025).

Mỗi mục kỹ thuật mở đầu bằng một câu nêu kỹ thuật và bài giảng tương ứng (xem `knowledge_mapping.md`). Số liệu huấn luyện truy được về một dòng trong `experiments/log.csv`; số liệu phân tích truy được về file nguồn trong `reports/` ghi tại mỗi mục. Kết quả lấy từ Pull Request chưa merge được ghi rõ số PR.

## Quy ước ký hiệu và tên bảng

Bảng và hình đánh số theo mục: **Bảng 5.1a** là bảng thứ nhất của mục 5.1; mục chỉ có một bảng không dùng chữ cái. Số thập phân dùng dấu phẩy, giá trị nhiều seed ghi trung bình ± độ lệch chuẩn mẫu. Item được đánh số từ `item_id` = 1.

| Ký hiệu | Nghĩa |
|---|---|
| U, I | Tập user (22.363) và tập item (12.101) |
| X ⇒ Y | Luật kết hợp không thứ tự giữa hai tập item rời nhau |
| ⟨a, b⟩ | Mẫu tuần tự: a đứng trước b trong chuỗi train, không cần liền kề |
| count(·) | Số user có tập item (hoặc mẫu tuần tự) trong phần train |
| supp(X) = count(X) / \|U\| | Support |
| conf(X ⇒ Y) = supp(X ∪ Y) / supp(X) | Confidence |
| lift(X ⇒ Y) = conf(X ⇒ Y) / supp(Y) | Lift |
| m, K | Số vị trí của semantic ID (m = 32, riêng `text24` là 24) và cỡ codebook (K = 256) |
| token | Giá trị trong {0, …, K − 1} tại một vị trí của semantic ID (còn gọi là mã) |
| k | Số cụm (phân cụm) hoặc số láng giềng (ItemKNN, đồ thị kNN), nêu rõ tại chỗ dùng |
| t | Ngưỡng "nhiều token chung": số nhỏ nhất để không quá 5% cặp ngẫu nhiên có ≥ t token chung |
| Đếm tối thiểu | Ngưỡng count(·) tương ứng với min_support |
| Coverage@10 | Tỉ lệ item của catalog xuất hiện trong ít nhất một top-10 |
| Long-tail@10 | Tỉ lệ vị trí top-10 thuộc 80% item ít phổ biến nhất theo train |
| Độ thuần láng giềng @10 | Tỉ lệ cùng nhãn trong 10 item có nhiều vị trí trùng token nhất, trung bình theo item |
| Hit rate (luật cấp nhóm) | Tỉ lệ user được chấm có ít nhất một nhóm của item đích nằm trong tập nhóm dự đoán |
| ρ | Hệ số tương quan hạng Spearman |
| MinPts, eps | Tham số của DBSCAN |
| Recall@N, NDCG@N | Độ đo trên N item đầu, toàn catalog, giữ item đã xem |
| ARI, NMI, AMI | Adjusted Rand Index, Normalized và Adjusted Mutual Information |
| p | p-value; kiểm định được nêu cùng chỗ |

Các biến thể semantic ID: OPQ (ID của code gốc), PQ, RQ, ngẫu nhiên, `hyb` (24 token văn bản và 8 token hành vi), `hybshuf` (`hyb` với khối hành vi xáo giữa các item), `text24` (chỉ 24 token văn bản).

## 1. Câu hỏi nghiên cứu và mục tiêu

_Chưa có bản viết. Phụ trách: C (bản v2). Nguồn số liệu: `docs/project_plan.md` mục 1.1._

## 2. Dữ liệu và tiền xử lý

Mục này áp dụng làm sạch, lọc, chia dữ liệu và thống kê mô tả (bài giảng "Chuẩn bị dữ liệu – Tiền xử lý" và "Hiểu dữ liệu"). Dữ liệu là Amazon Reviews 2014 – Beauty sau lọc 5-core, sắp theo thời gian và chia leave-last-out. Nguồn: `data_quality.md`, `eda_summary.json`.

**Bảng 2. Quy mô và đặc điểm dữ liệu.**

| Đại lượng | Giá trị |
|---|---:|
| User / item | 22.363 / 12.101 |
| Tương tác (toàn bộ / train / validation / test) | 198.502 / 153.776 / 22.363 / 22.363 |
| Độ thưa | 99,93% |
| Độ dài chuỗi đầy đủ (trung bình / trung vị) | 8,88 / 6 |
| Độ dài chuỗi train (trung vị / p95) | 4 / 19 |
| 20% item phổ biến nhất: tỉ lệ tương tác train | 60,39% |
| Item thiếu brand / thiếu description | 2.098 (17,34%) / 941 (7,78%) |

Chia leave-last-out theo thời gian: item cuối của mỗi user làm test, item áp chót làm validation, phần còn lại làm train. Có 33 / 12.101 item không xuất hiện trong train (`cooccurrence_embeddings.json`: 12.068 item có trong train); nhóm tần suất 0–5 ở Bảng 7b gồm cả các item này. Train cộng validation có 176.139 tương tác, là con số đối chiếu với Table 1 của paper. Văn bản mô tả giữ nguyên cách ghép sáu trường của code gốc và bỏ qua trường thiếu, nên 941 item chỉ có văn bản ngắn (`decisions.md` dòng 15/11). Khi nhiều tương tác của một user trùng timestamp, thứ tự theo số dòng gốc, trùng với thứ tự ASIN; 10.662 / 22.363 user có nhãn validation cùng timestamp với item train cuối và 9.719 user có validation và test cùng timestamp (`decisions.md` dòng 23/11).

![Độ dài chuỗi](figures/eda_sequence_lengths.png)

*Hình 2a. Phân bố độ dài chuỗi.*

![Long-tail](figures/eda_long_tail.png)

*Hình 2b. Phân bố độ phổ biến theo item.*

## 3. Nền tảng RPG

_Chưa có bản viết. Phụ trách: A. Nguồn số liệu: `configs/rpg_main.yaml`, `experiments/log.csv` (`main_s42–44`)._

## 4. RQ1 – Semantic ID như phép phân cụm

### 4.1. Độ đo phân cụm của OPQ, PQ, RQ, ngẫu nhiên

Mục này đánh giá semantic ID như một phép phân cụm bằng entropy codebook, tỉ lệ va chạm, AMI và độ thuần láng giềng theo danh mục lá và thương hiệu (bài giảng "Đánh giá phân cụm bằng độ đo ngoài"). PQ và RQ dùng cùng đầu vào với OPQ của code gốc (embedding `sentence-t5-base`, PCA 128 chiều có whiten); ID ngẫu nhiên là hoán vị token OPQ giữa các item theo từng vị trí (`decisions.md` dòng 23/11 và 25/11).

**Bảng 4.1. Độ đo phân cụm theo biến thể.**

| ID | Tỉ lệ va chạm | Entropy codebook (trung bình / nhỏ nhất) | AMI lá | AMI thương hiệu | Độ thuần @10, lá | Độ thuần @10, thương hiệu |
|---|---:|---:|---:|---:|---:|---:|
| OPQ | 0,050% | 0,985 / 0,982 | 0,059 | 0,061 | 0,142 | 0,128 |
| PQ | 0,033% | 0,984 / 0,979 | 0,067 | 0,065 | 0,197 | 0,152 |
| RQ | 0,050% | 0,962 / 0,857 | 0,031 | 0,037 | 0,127 | 0,120 |
| Ngẫu nhiên | 0% | 0,985 / 0,982 | −0,000 | 0,000 | 0,018 | 0,005 |
| Mốc ngẫu nhiên | – | – | 0 | 0 | 0,019 | 0,004 |

AMI là trung bình qua các vị trí. Nhãn danh mục và thương hiệu cũng nằm trong văn bản được encode, nên các độ đo này không hoàn toàn độc lập với đầu vào. Nguồn: `rq1/rq1_cluster_summary.csv`.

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

**Kết luận mục 4.2.** Trên embedding văn bản `sentence-t5-base`, k-means và Ward chưa cho thấy cấu trúc cụm đáng kể theo mốc tham khảo (silhouette 0,09–0,17), DBSCAN không tách được cụm (một cụm chiếm ≥ 95,6% item tại điểm gãy ở mọi cấu hình). ARI giữa phân hoạch toàn vector và từng token của OPQ thấp (token đầu ≤ 0,013), nhưng cặp item cùng cụm chia sẻ nhiều token hơn cặp khác cụm.

### 4.3. Tương quan chất lượng cụm và NDCG

Mục này đặt độ đo cụm cạnh NDCG@10 của RPG khi train với từng ID (seed 42, 43, 44) và tính hệ số Spearman (bài giảng "Đánh giá mô hình").

**Bảng 4.3. Kết quả test của RPG theo biến thể (bộ chấm của code gốc).**

| ID | Recall@10 | NDCG@10 | So với OPQ (NDCG@10, Welch) | Item đồ thị thăm |
|---|---:|---:|---|---:|
| OPQ | 0,0726 ± 0,0036 | 0,0420 ± 0,0018 | – | 6.572 |
| PQ | 0,0752 ± 0,0016 | 0,0440 ± 0,0004 | +5,0%, p = 0,18 | 6.264 |
| RQ | 0,0576 ± 0,0023 | 0,0344 ± 0,0010 | −18,0%, p = 0,007 | 4.563 |
| Ngẫu nhiên | 0,0615 ± 0,0011 | 0,0368 ± 0,0005 | −12,2%, p = 0,03 | 6.810 |

Nguồn: `rq1/rq1_runs.csv`, `decisions.md` dòng 26/11. Ngẫu nhiên train trên Kaggle, ba biến thể còn lại trên Colab; lần chạy lại ngẫu nhiên seed 42 trên Colab cho kết quả trùng. Mỗi biến thể có một bộ ID, nên độ lệch chuẩn chỉ phản ánh nhiễu khi train.

![Độ đo cụm và NDCG@10](rq1/analysis/rq1_scatter_cluster_ndcg.png)

*Hình 4.3. Độ đo cụm và NDCG@10 qua 4 biến thể.*

Spearman giữa độ đo cụm và NDCG@10 là ρ = 0,8 với p hoán vị chính xác 0,33 (n = 4), chỉ có giá trị mô tả. Thông tin danh mục của RQ dồn vào các vị trí đầu: AMI lá bằng 0,491 ở vị trí 0 và trung bình 0,0047 ở vị trí 8–31; độ thuần láng giềng @10 đạt 0,348 khi chỉ dùng token đầu và 0,127 khi dùng đủ 32 token. ID va chạm (OPQ 6 item, PQ 4, RQ 6) đến từ sản phẩm đăng trùng hoặc gần trùng, không phải do mô tả rỗng. Nguồn: `rq1/analysis/`, `decisions.md` dòng 29/11.

**Kết luận mục 4.3.** Trong ba cách lượng tử hóa văn bản, thứ tự theo độ đo cụm trùng với thứ tự theo NDCG@10, nhưng RQ có xu hướng thấp hơn cả ID ngẫu nhiên (−6,6%, Welch p = 0,038, 3 seed); nguyên nhân chưa được xác định.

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

Lift bị chặn trên bởi 1 / max(supp(X), supp(Y)); ở các luật đứng đầu, số đếm X ∪ Y chỉ 12 giao dịch nên lift lớn (tới 1.863,6) không đồng nghĩa với quan hệ mua kèm bền vững. Ở mức 0,001, trong 200 cặp có lift cao nhất có 89 cặp cùng thương hiệu, 19 cặp khác thương hiệu và 92 cặp có ít nhất một item thiếu thương hiệu.

**Luật cấp nhóm.** Khi luật cấp item thưa, item được gộp lên cấp thương hiệu hoặc danh mục (độ sâu d của đường dẫn `categories`). Hit rate là tỉ lệ user, trong số user được phủ và được chấm, có ít nhất một nhóm của item validation nằm trong hợp hậu quả của các luật áp dụng được; Popularity chọn cùng số nhóm phổ biến nhất (nguồn `group_rules.md`, |X ∪ Y| ≤ 3).

**Bảng 5.1b. Luật cấp item và cấp nhóm trên validation.**

| Cấp | Số nhóm | min_support | Luật | Coverage | Hit rate: luật | Hit rate: Popularity cùng kích thước |
|---|---:|---:|---:|---:|---:|---:|
| item | 12.101 | 0,0005 | 119.967 | 0,391 | 0,139 | 0,033 |
| thương hiệu | 2.041 | 0,005 | 978 | 0,676 | 0,251 | 0,241 |
| danh mục, d = 2 | 10 | 0,005 | 123 | 1,000 | 0,909 | 0,992 |
| danh mục, d = 3 | 54 | 0,005 | 3.740 | 1,000 | 0,900 | 0,919 |
| danh mục, d = 4 | 202 | 0,005 | 5.007 | 1,000 | 0,692 | 0,650 |

Luật cấp item phủ ít user (39,1%) nhưng vượt Popularity cùng kích thước rõ rệt (0,139 so với 0,033). Luật danh mục phủ toàn bộ user, luật thương hiệu phủ 67,6%. So với Popularity cùng kích thước, luật cấp nhóm vượt nhẹ ở thương hiệu (+0,010) và d = 4 (+0,042), không vượt ở d = 2 và d = 3; chênh lệch chưa được kiểm định thống kê. Hit rate chỉ tính trên user được phủ và có item validation thuộc ít nhất một nhóm (cấp thương hiệu: 13.197 user), và hậu quả được tính cả khi nhóm đã có trong lịch sử.

**AR-Rec.** AR-Rec xếp hạng hậu quả của các luật có tiền đề nằm trong lịch sử user theo confidence × lift, bổ sung Popularity khi thiếu. Cấu hình được chọn trên validation từ lưới 105 cấu hình: |X ∪ Y| = 2, min_support = 0,0001 (đếm tối thiểu 3 user), min_confidence = 0,05, 84.883 luật. Bảng dưới chấm cấu hình này một lần trên test. ItemKNN có hai bản: bản mặc định (k = 100, shrink = 0, cài lại theo RecBole, sai khác bằng 0 so với số đã lưu) và bản chọn trên validation từ lưới k ∈ {10, 20, 30, 50, 100, 200} × shrink ∈ {0, 10, 50, 100, 200} theo cùng tiêu chí với AR-Rec (k = 20, shrink = 100), để AR-Rec không chỉ được đặt cạnh một mô hình chưa tinh chỉnh. Lưới ban đầu chỉ có k ∈ {50, 100, 200} và chọn ở biên k = 50; phần k ∈ {10, 20, 30} được thêm sau khi đã xem số test của cấu hình đó (NDCG@10 0,0285), việc chọn vẫn chỉ dùng validation (nguồn `arrec_vs_itemknn.md`, toàn catalog, giữ item đã xem).

**Bảng 5.1c. AR-Rec và ItemKNN (test).**

| Mô hình | Recall@10 | NDCG@10 | Coverage@10 | Long-tail@10 |
|---|---:|---:|---:|---:|
| ItemKNN (mặc định) | 0,0444 | 0,0232 | 0,984 | 0,725 |
| ItemKNN (chọn trên validation) | 0,0571 | 0,0297 | 0,947 | 0,289 |
| AR-Rec | 0,0562 | 0,0310 | 0,235 | 0,123 |

Hiệu NDCG@10 theo user (AR-Rec − ItemKNN) là +0,0078 so với bản mặc định (khoảng tin cậy 95% [+0,0061; +0,0094], p = 1,05 × 10⁻²⁰) và +0,0013 so với bản chọn trên validation ([−0,0003; +0,0028], p = 0,11); hiệu Recall@10 là +0,0118 (p = 2,6 × 10⁻¹⁵) và −0,0009 ([−0,0037; +0,0018], p = 0,50). Trên validation, ItemKNN chọn trên validation đạt NDCG@10 0,0400 và AR-Rec đạt 0,0373. AR-Rec có luật khớp cho 94,8% user ở test. Test không dùng để chọn cấu hình nên các hiệu này không chịu thiên lệch do chọn. Tham chiếu: SASRec-BCE đạt 0,0224 ± 0,0002 và RPG (code gốc, 3 seed) đạt 0,0420 ± 0,0018 (`decisions.md`, `experiments/log.csv`).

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

**Kết luận mục 5.1 (RQ2).** Token OPQ phản ánh luật mua kèm ở mức thấp: ở min_support = 0,001, 200 cặp lift cao nhất có trung bình 0,755 token chung trên 32 vị trí (cặp ngẫu nhiên 0,145; hoán vị 0,185) và 15,5% cặp có ≥ 2 token chung (cặp ngẫu nhiên 1,0%; hoán vị 1,9%; p ≈ 2 × 10⁻⁴). Trong khi đó, tín hiệu đồng xuất hiện có giá trị dự báo: trên test, AR-Rec cao hơn ItemKNN mặc định 0,0078 NDCG@10 (p ≈ 1 × 10⁻²⁰), nhưng không khác có ý nghĩa so với ItemKNN chọn trên validation ở cả NDCG@10 (p = 0,11) và Recall@10 (p = 0,50). Mức hơn Popularity 0,0294 NDCG@10 đo trên validation, là tập đã dùng để chọn cấu hình (`ar_rec_sweep.md`).

### 5.2. PrefixSpan và mẫu tuần tự

Mẫu tuần tự ⟨a, b⟩ là cặp item xuất hiện theo thứ tự trong chuỗi train của user, không cần liền kề; support là tỉ lệ chuỗi chứa mẫu (bài giảng "Khai phá mẫu tuần tự – mở rộng của luật kết hợp"). PrefixSpan chạy trên 22.363 chuỗi train có thứ tự với độ dài mẫu ≤ 3, cùng ngưỡng đếm với FP-Growth (nguồn `prefixspan_patterns.md`).

**Bảng 5.2a. Mẫu tuần tự so với tập phổ biến không thứ tự.**

| min_support | Cặp phổ biến (không thứ tự) | Mẫu độ dài 2 | Cặp có cả hai hướng đạt ngưỡng | Tập 3 item phổ biến | Mẫu độ dài 3 |
|---:|---:|---:|---:|---:|---:|
| 0,0005 | 7.070 | 6.086 | 183 | 19.097 | 6.289 |
| 0,001 | 1.423 | 936 | 7 | 1.030 | 190 |
| 0,002 | 102 | 48 | 0 | 12 | 2 |

Số mẫu có thể lớn hơn hoặc nhỏ hơn số tập không thứ tự vì thứ tự chia số đếm của mỗi cặp thành hai phần (không user nào lặp item trong train). Có 55,9% tương tác train thuộc nhóm trùng (user, timestamp), và thứ tự giữa chúng theo số dòng file gốc, trùng với thứ tự ASIN; ở min_support = 0,0005, số mẫu độ dài 2 là 6.086 theo chuỗi, 5.172 khi chỉ tính thứ tự chặt và 5.936–5.974 khi hoán vị ngẫu nhiên thứ tự trong cùng ngày.

**Thông tin từ thứ tự mua.** Mỗi cặp được xét xem hướng chiếm ưu thế có ≥ 80% số user hay không, so với kỳ vọng nếu mỗi user chọn thứ tự độc lập với xác suất 1/2 (nguồn `sequence_order.md`).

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

Luật thuận theo chuỗi cao hơn luật không thứ tự 0,0045 NDCG@10 (khoảng tin cậy 95% [+0,0034; +0,0056], p = 4,4 × 10⁻¹⁶; ở đếm tối thiểu 12: +0,0024, p = 1,6 × 10⁻⁹) và cao hơn luật ngược 0,0204. Mức tăng tập trung ở user có nhãn validation trùng ngày với item train cuối (10.662 / 22.363 user), nơi thứ tự do quy tắc phá hòa theo ASIN quyết định (0,0607 so với 0,0519); ở 11.701 user có nhãn muộn hơn, hiệu ghép cặp là +0,0006 (khoảng tin cậy 95% [−0,0008; +0,0019], p = 0,41) ở đếm tối thiểu 3 và +0,0014 ([+0,0003; +0,0024], p = 9,7 × 10⁻³) ở đếm tối thiểu 12. Khi hoán vị ngẫu nhiên thứ tự các item trùng ngày (3 seed), NDCG@10 của luật thuận giảm còn 0,0346–0,0354, thấp hơn luật không thứ tự (0,0373; hiệu −0,0019 đến −0,0026, p < 0,001; ở đếm tối thiểu 12: −0,0005 đến −0,0008, p từ 0,04 đến 0,26), và luật ngược tăng lên 0,0300–0,0311. Riêng user có nhãn muộn hơn, hiệu sau hoán vị vẫn dương: +0,0008 đến +0,0014 ở đếm tối thiểu 3 (p từ 0,037 đến 0,21) và +0,0018 đến +0,0019 ở đếm tối thiểu 12 (p < 0,001). Luật thuận chặt (loại cặp trùng ngày) thấp hơn luật không thứ tự 0,0090, nhưng bỏ toàn bộ cặp trùng ngày (55,9% tương tác train).

![NDCG@10 của AR-Rec không thứ tự, thuận, thuận chặt và ngược](figures/rq2_order_prediction.png)

*Hình 5.2. NDCG@10 trên validation của các biến thể AR-Rec (đếm tối thiểu 3), tách theo nhãn validation trùng ngày hoặc muộn hơn item train cuối (số liệu Bảng 5.2c; `src/rq2_figures.py`).*

**Kết luận mục 5.2.** Thứ tự mua mang thông tin về hướng của cặp (ở min_support = 0,0005, 74,7% cặp phổ biến có hướng ≥ 80% theo thứ tự theo chuỗi và 77,8% theo thứ tự chặt, so với kỳ vọng 1,7–1,8% nếu ngẫu nhiên) nhưng hướng này chủ yếu trùng với việc item nào xuất hiện sớm hơn (96% cặp có ý nghĩa ở min_support = 0,0005, 90% ở 0,001), và mức cải thiện +0,0045 NDCG@10 của luật thuận so với không thứ tự đến chủ yếu từ user có nhãn trùng ngày, nơi quy tắc phá hòa theo ASIN quyết định thứ tự (hiệu đổi dấu khi hoán vị). Ở user có nhãn muộn hơn còn một mức tăng nhỏ, giữ được qua hoán vị ở đếm tối thiểu 12 (khoảng +0,0018 trên mức 0,0167) nhưng không ổn định ở đếm tối thiểu 3. Mức tăng này đo trên validation, chưa hiệu chỉnh đa so sánh và chưa tách được khỏi thời điểm item xuất hiện, nên chưa đủ cơ sở kết luận thói quen mua theo thứ tự có giá trị dự báo.

**Hạn chế.** Phép đo hướng chỉ cho thấy tương quan với thời điểm review, chưa tách hành vi mua kèm khỏi thời điểm item xuất hiện hoặc thói quen review theo đợt; ở min_support = 0,0005, 1% user (224 user) đóng góp 75,4% lượt (user, cặp) của các cặp có hướng ≥ 80% nên số đếm ≥ 12 không tương đương 12 user độc lập về hành vi. Luật tuần tự có lift và gộp item lên cấp danh mục cho mẫu tuần tự chưa được thực hiện.

### 5.3. Nâng cấp chính: semantic ID có tín hiệu hành vi

Kỹ thuật: embedding đồng xuất hiện bằng SVD (bài giảng "Thu gọn dữ liệu"), luật kết hợp (FP-Growth) và kiểm định hoán vị để đối chiếu luật với semantic ID (bài giảng luật kết hợp, đánh giá phân cụm).

**ID lai `hyb`.** 24 token văn bản (trùng 24 token đầu của PQ) cộng 8 token hành vi, lấy từ embedding SVD của ma trận đồng xuất hiện trên phần train, mỗi phần PCA whiten riêng rồi lượng tử hóa. Cấu hình được chọn chỉ bằng validation (`decisions.md` dòng 27/11). Cách ghép theo trọng số α rồi OPQ của kế hoạch làm mất ngữ nghĩa danh mục; lần train thử `beh` (α = 0,25, 1 seed) đạt NDCG@10 0,0400, thấp hơn PQ cùng seed (0,0441).

**Bảng 5.3a. Kết quả test của nâng cấp chính và đối chứng (3 seed, bộ chấm của code gốc).**

| ID | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| OPQ (cấu hình chính) | 0,0494 ± 0,0019 | 0,0726 ± 0,0036 | 0,0345 ± 0,0013 | 0,0420 ± 0,0018 |
| PQ (mốc cùng cách lượng tử hóa) | 0,0522 ± 0,0007 | 0,0752 ± 0,0016 | 0,0367 ± 0,0003 | 0,0440 ± 0,0004 |
| `hyb` | 0,0540 ± 0,0016 | 0,0795 ± 0,0010 | 0,0373 ± 0,0010 | 0,0455 ± 0,0008 |
| `hybshuf` | 0,0518 ± 0,0009 | 0,0735 ± 0,0024 | 0,0365 ± 0,0007 | 0,0435 ± 0,0012 |
| `text24` | 0,0507 ± 0,0002 | 0,0724 ± 0,0008 | 0,0354 ± 0,0005 | 0,0423 ± 0,0005 |

So với PQ, `hyb` cao hơn 3,3% về NDCG@10 (Welch p = 0,062) và 5,8% về Recall@10 (p = 0,023); so với OPQ, NDCG@10 cao hơn 8,5% (p = 0,063). So với `hybshuf`, NDCG@10 cao hơn 4,6% (p = 0,076; seed 43 gần như không khác). So với `text24`, cao hơn 7,5% (p = 0,006); đối chứng này đổi cả số đầu dự đoán và đồ thị giải mã nên gộp hai hiệu ứng. Các p-value trên 3 seed của một bộ ID chỉ để tham khảo, chưa hiệu chỉnh đa so sánh. Nguồn: `rq1/rq1_runs.csv`, `behavior/hyb_vs_baselines.csv`, `decisions.md` dòng 27/11, 30/11 và 01/12.

**Độ khớp với luật mua kèm.** Với cùng 200 cặp item của luật lift cao nhất, Bảng 5.3b nêu tỉ lệ cặp có từ t token chung trở lên (t là số nhỏ nhất để không quá 5% cặp ngẫu nhiên của chính ID đó đạt; t = 2 với ID 32 vị trí, 1 với khối 8 vị trí). Nguồn: `hybrid_alignment.md`.

**Bảng 5.3b. Tỉ lệ cặp trong luật lift cao nhất có ≥ t token chung.**

| ID | min_support 0,0005 | min_support 0,001 | min_support 0,002 |
|---|---:|---:|---:|
| OPQ | 11,0% | 15,5% | 17,6% |
| PQ | 13,0% | 15,5% | 18,6% |
| `hyb` | 85,5% | 68,5% | 70,6% |
| `hyb`, chỉ 8 token hành vi | 89,0% | 78,0% | 73,5% |
| `hybshuf` | 10,0% | 12,5% | 14,7% |
| `hybshuf`, chỉ 8 token hành vi đã xáo | 3,0% | 3,0% | 4,9% |

Tỉ lệ này ở cặp ngẫu nhiên là 1,0–1,1% với ID 32 vị trí và 3,6% với khối 8 vị trí. Kiểm định hoán vị hàng ID giữa các item trong cặp cho p < 0,001 với mọi ID chỉ dùng thông tin gắn đúng item, và p = 0,38–0,76 với khối hành vi đã xáo. Mức tăng của `hyb` nằm hoàn toàn ở khối hành vi. Khối này được sinh từ dữ liệu train, cùng nguồn sinh luật, nên mức khớp tăng một phần do cách tạo; bảng này không cho thấy ID lai gợi ý tốt hơn. Tỉ lệ khi hoán vị của `hyb` (28,2% ở 0,0005) cao hơn hẳn OPQ (3,1%): các item trong luật dùng chung nhiều token hành vi với nhau (trung bình 1,44 token trên 8 giữa các cặp ngẫu nhiên trong tập item của luật, so với 0,11 giữa 84 item phổ biến nhất), nên độ phổ biến không giải thích được điều này; phần lớn đến từ các item cùng cụm mua kèm (11 thành phần liên thông của đồ thị 200 cặp luật ở 0,0005): cặp cùng cụm, không tính cặp luật, chung trung bình 4,80 trên 8 token, cặp khác cụm 0,46; cặp cùng cụm chiếm 21,7% số cặp nhưng 75,0% số token chung. Phần khác cụm vẫn cao hơn toàn catalog (0,04), nên cụm không giải thích hết.

Tỉ lệ của `hyb` không tăng theo min_support như OPQ, PQ và `hybshuf` vì mỗi ngưỡng cho một tập cặp khác: tập 200 cặp ở 0,001 chỉ trùng 14 cặp với tập ở 0,0005. Ở 0,0005, 200 cặp được lấy từ 7.015 cặp nên có lift rất cao (nhỏ nhất 425, so với 130 ở 0,001), tập trung trên 84 item (so với 109), và các cặp này chung trung bình 5,4 trên 8 token hành vi (so với 3,3). Mức 0,002 chỉ có 102 cặp. Vì vậy ba cột là ba phép đo trên ba tập cặp, không phải một đường theo ngưỡng.

**Tỉ lệ phủ của luật trên gợi ý đúng của RPG.** Một user được phủ khi có luật X ⇒ Y từ train với X nằm trong lịch sử và nhãn test thuộc Y. Top-10 test của `main_s42–44` (OPQ) và `hyb_s42–44` xuất từ checkpoint; NDCG@10 của 6 ranking khớp số tham chiếu của bộ xuất ranking (PR #21), lệch cỡ 2,5 × 10⁻⁹ trở xuống (`experiments/log.csv`, dòng `rule_coverage_s42-44`). Nguồn: `rule_coverage.md`.

**Bảng 5.3c. Tỉ lệ phủ của luật trên user được gợi ý đúng (top-10 test, trung bình 3 seed).**

| Luật | Mốc: phủ trên mọi user test | Phủ trên gợi ý đúng, OPQ | Phủ trên gợi ý đúng, `hyb` |
|---|---:|---:|---:|
| `selected` (84.883 luật; min_support 0,0001, min_confidence 0,05) | 13,3% | 71,2% | 70,7% |
| `strong` (2.837 luật; min_support 0,001, min_confidence 0,1) | 2,3% | 20,2% | 19,2% |

Giá trị là trung bình 3 seed. Số user đúng tăng từ khoảng 1.627 (OPQ) lên khoảng 1.777 (`hyb`), nhưng tỉ lệ phủ không tăng. Nhóm user đúng ở `hyb` mà sai ở OPQ (cùng seed) được phủ 50,7–53,6% với luật `selected`, thấp hơn mức chung, và khác nhóm mất (46,7–49,1%) có ý nghĩa ở một trong ba seed (p = 0,025, 0,33, 0,31); hai checkpoint `hyb` khác seed cũng cho p = 0,031 ở một cặp. Với luật `strong`, p từ 0,19 đến 0,91. Vì vậy chưa có bằng chứng rằng mức tăng của `hyb` đi qua các cặp (lịch sử, nhãn) mà luật train biết. Các user dùng chung luật và chỉ có 3 seed nên khoảng tin cậy và p-value chỉ mang tính mô tả, chưa hiệu chỉnh đa so sánh.

**Kết luận mục 5.3.** `hyb` có NDCG@10 trung bình cao hơn PQ, OPQ và hai đối chứng; chỉ chênh lệch với `text24` đạt p < 0,05 ở NDCG@10, nên đóng góp của tín hiệu hành vi chưa được khẳng định về thống kê. Theo nhóm (mục 7), mức tăng so với PQ nằm ở item đích có 0–20 lượt train (xu hướng, p Holm ≥ 0,11) và phân khúc 2 (p Holm = 0,0028), còn ở item trên 20 lượt và phân khúc 3 `hyb` không hơn PQ. ID lai khớp luật mua kèm mạnh hơn nhiều so với ID văn bản, một phần do khối hành vi và luật cùng lấy từ train. Nhóm user đúng mới được luật phủ cao hơn nhiều mốc 13,3% nhưng thấp hơn mức của toàn bộ gợi ý đúng, và không khác rõ nhóm user bị mất.

## 6. RQ3 – Đồ thị kNN và hiện tượng hub

Số liệu mục 6 và 7 lấy từ các PR chưa merge: #18 (commit `e94da57`), #22 (`52a0d56`), #24 (`9e90d07`); có thể còn đổi khi các PR này được review.

### 6.1. Hubness và gợi ý quá mức

Mục này phân tích đồ thị kNN bằng phân bố bậc vào, độ lệch (skewness) và tương quan Spearman (bài giảng "Khai phá đồ thị"). Đồ thị giải mã được dựng từ ba checkpoint OPQ (seed 42–44), giữ 200 ứng viên mỗi item theo cấu hình Beauty của RPG; N₁₀ là đồ thị 10 láng giềng đầu. Nguồn: `graph_hubness.md` (PR #18, chưa merge).

**Bảng 6.1. Bậc vào của đồ thị giải mã (min–max qua 3 seed).**

| Phạm vi | Đồ thị | Độ lệch chuẩn bậc vào | Skewness | Bậc vào tối đa |
|---|---|---:|---:|---:|
| k = 200 | Trọng số đã train | 28,14–28,69 | 0,365–0,380 | 325–363 |
| k = 200 | Trọng số token ngẫu nhiên | 32,64–33,00 | 0,316–0,339 | 342–364 |
| k = 200 | Ngẫu nhiên cùng bậc ra | 13,81–14,01 | 0,040–0,072 | 248–251 |
| N₁₀ | Trọng số đã train | 4,35–4,40 | 1,070–1,156 | 42–44 |
| N₁₀ | Trọng số token ngẫu nhiên | 4,20–4,24 | 1,019–1,032 | 42–44 |
| N₁₀ | Ngẫu nhiên cùng bậc ra | 3,13–3,18 | 0,282–0,343 | 24–25 |

Bậc vào gần như không tương quan với độ phổ biến train ở k = 200 (ρ = 0,001–0,018) và tương quan yếu ở N₁₀ (ρ = 0,090–0,093). Thay trọng số token bằng mẫu ngẫu nhiên vẫn giữ phần lớn độ lệch phải, và hạng bậc vào của hai đồ thị dùng cùng token OPQ tương quan ρ = 0,577–0,596 ở k = 200, cho thấy cấu trúc token góp phần tạo hub. Với seed 42, bậc vào tương quan với số lần xuất hiện trong top-10 của RPG (ρ = 0,188; SASRec-BCE: 0,017); 20 hub lớn nhất (0,165% catalog) chiếm 0,431% vị trí top-10, riêng hai item chiếm 49,9% số lượt đó và chỉ 9/20 hub vượt mức phân bổ đều (`rq4_analysis.md`, PR #22, chưa merge). Kết quả này là quan sát trên một seed.

**Kết luận mục 6.1.** Ở phạm vi giải mã k = 200, hubness yếu (skewness 0,365–0,380, so với 0,040–0,072 của đồ thị ngẫu nhiên cùng bậc ra); ở N₁₀ hubness ở mức vừa (1,070–1,156). Ở k = 200 hub không gắn với độ phổ biến, và mức được gợi ý nhiều hơn tập trung ở một số ít hub.

### 6.2. Cộng đồng Louvain

Mục này phát hiện cộng đồng bằng Louvain và đối chiếu với danh mục bằng modularity, NMI, AMI (bài giảng "Khai phá đồ thị – phát hiện cộng đồng"). Đồ thị OPQ seed 42 chuyển sang vô hướng có 1.305.638 cạnh; qua 10 seed, Louvain cho 7–9 cộng đồng với modularity 0,1189 ± 0,0010. Nguồn: `graph_hubness.md` (PR #18, chưa merge).

**Bảng 6.2. Cộng đồng so với danh mục.**

| Phương pháp | NMI lá | AMI lá | NMI cấp 3 | AMI cấp 3 |
|---|---:|---:|---:|---:|
| Louvain, 10 seed | 0,222 ± 0,018 | 0,207 ± 0,017 | 0,221 ± 0,021 | 0,217 ± 0,021 |
| K-means văn bản, k = 7 | 0,449 | 0,439 | 0,525 | 0,523 |

Louvain chạy với resolution mặc định 1 và chỉ cho 7–9 cộng đồng trên 12.101 item, trong khi nhãn danh mục có 220 lớp lá; giới hạn độ phân giải của modularity có thể đã gộp các nhóm nhỏ, và resolution lớn hơn 1 chưa được thử. Mốc k-means chỉ chạy một seed.

**Kết luận mục 6.2.** Với resolution mặc định, cộng đồng trên đồ thị giải mã khớp danh mục kém hơn k-means trên embedding văn bản ở cùng số nhóm.

### 6.3. Nâng cấp phụ: đồ thị giảm hub

Mục này cắt cạnh đồ thị kNN (mutual kNN, giới hạn bậc vào) rồi chấm lại cùng checkpoint `main_s42` trên test, kiểm định t ghép cặp theo user (bài giảng "Recommender systems – mô hình đồ thị cho CF"). Nguồn: `rpg_graph_ablation.md` (PR #24, chưa merge).

**Bảng 6.3. Đồ thị giảm hub (một checkpoint, bộ chấm chung).**

| Cấu hình | NDCG@10 | Coverage@10 | Long-tail@10 | Bậc vào tối đa | p so với đồ thị gốc |
|---|---:|---:|---:|---:|---:|
| Đồ thị gốc | 0,03986 | 51,50% | 18,54% | 347 | – |
| Mutual kNN | 0,03980 | 51,67% | 18,57% | 199 | 0,639 |
| Giới hạn bậc vào 200 | 0,03984 | 51,72% | 18,62% | 200 | 0,791 |
| Bỏ đồ thị, lấy mẫu cùng ngân sách | 0,03033 | 59,19% | 23,10% | – | 1,32 × 10⁻³⁰ |

Hàng đồ thị gốc là một checkpoint seed 42 (NDCG@10 0,03986; Coverage@10 51,50%), nên khác trung bình 3 seed của RPG OPQ ở Bảng 7a (0,04194; 41,58%; Coverage@10 của seed 43 và 44 là 39,15% và 34,09%).

**Kết luận mục 6.3.** Cắt cạnh làm giảm hubness về cấu trúc nhưng gần như không đổi NDCG@10 và mức xuất hiện của các hub trong top-10; bỏ đồ thị và lấy mẫu cùng số ứng viên làm NDCG@10 giảm 23,9%.

## 7. RQ4 – Coverage, long-tail, cold-start và phân khúc người dùng

Mục này đánh giá bằng Recall, NDCG, coverage, long-tail, kiểm định t ghép cặp theo user và phân khúc người dùng bằng k-means (bài giảng "Recommender systems", "Phân cụm ứng dụng"). Mọi mô hình dùng bộ chấm chung, giữ item đã xem; SASRec-BCE và RPG lấy trung bình 3 seed. Nguồn: `rq4_analysis.md`; riêng ItemKNN chọn trên validation lấy từ `arrec_vs_itemknn.md` và `arrec_vs_itemknn.json`. RPG PQ là đối chứng của `hyb` (cùng cách lượng tử hóa, 24 mã đầu trùng), xuất lại ranking từ checkpoint RQ1 và chấm bằng cùng bộ chấm (mục "Đối chứng của Hybrid" của `rq4_analysis.md`).

ItemKNN có hai bản như mục 5.1. Bản mặc định (k = 100, shrink = 0) là baseline đã log và là bản PR #22 dùng; shrink = 0 không phạt độ tương đồng tính trên ít user, nên bản này đưa nhiều item hiếm vào top-10 và được đặt cạnh bản chọn trên validation (k = 20, shrink = 100).

**Bảng 7a. Bảng so sánh chung trên test.**

| Mô hình | Recall@10 | NDCG@10 | Coverage@10 | Long-tail@10 | p (NDCG@10 so với RPG OPQ) |
|---|---:|---:|---:|---:|---:|
| Popularity | 0,01145 | 0,00535 | 0,08% | 0,00% | 1,61 × 10⁻²⁵⁴ |
| ItemKNN (mặc định) | 0,04440 | 0,02322 | 98,38% | 72,48% | 3,10 × 10⁻⁷² |
| ItemKNN (chọn trên validation) | 0,05715 | 0,02971 | 94,73% | 28,93% | chưa có |
| SASRec-BCE | 0,05192 | 0,02243 | 91,41% | 26,86% | 1,42 × 10⁻¹⁰⁵ |
| AR-Rec | 0,05621 | 0,03097 | 23,54% | 12,33% | 6,25 × 10⁻²⁵ |
| RPG OPQ | 0,07277 | 0,04194 | 41,58% | 16,30% | – |
| RPG PQ | 0,07521 | 0,04403 | 37,40% | 16,21% | 1,14 × 10⁻⁴ |
| RPG `hyb` | 0,07946 | 0,04548 | 54,09% | 20,30% | 4,00 × 10⁻⁹ |

**Bảng 7b. NDCG@10 theo tần suất train của item đích.**

| Tần suất | User | Popularity | ItemKNN (mặc định) | ItemKNN (chọn trên validation) | SASRec-BCE | AR-Rec | RPG OPQ | RPG PQ | RPG `hyb` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–5 | 6.197 | 0,0000 | 0,0181 | 0,0077 | 0,0060 | 0,0065 | 0,0065 | 0,0066 | 0,0079 |
| 6–10 | 4.261 | 0,0000 | 0,0198 | 0,0166 | 0,0105 | 0,0204 | 0,0130 | 0,0153 | 0,0169 |
| 11–15 | 2.538 | 0,0000 | 0,0180 | 0,0205 | 0,0132 | 0,0343 | 0,0344 | 0,0360 | 0,0390 |
| 16–20 | 1.529 | 0,0000 | 0,0152 | 0,0231 | 0,0139 | 0,0323 | 0,0289 | 0,0272 | 0,0314 |
| > 20 | 7.838 | 0,0153 | 0,0324 | 0,0585 | 0,0466 | 0,0548 | 0,0907 | 0,0951 | 0,0955 |

PR #22 không báo nhóm trên 20 lần; hàng này của các mô hình ngoài cột ItemKNN chọn trên validation được suy từ `rq4_analysis.json` bằng trung bình toàn tập trừ tổng có trọng số của bốn nhóm. Cột RPG PQ lấy trực tiếp từ `rq4_analysis.json`, nhóm "> 20" đã có sẵn trong file này.

**Bảng 7c. NDCG@10 theo phân khúc người dùng (k-means, 3 nhóm, đặc trưng chỉ từ train).**

| Nhóm | User | Popularity | ItemKNN (mặc định) | SASRec-BCE | AR-Rec | RPG OPQ | RPG PQ | RPG `hyb` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1: lịch sử ngắn, ít đa dạng | 2.906 | 0,0076 | 0,0410 | 0,0321 | 0,0403 | 0,0537 | 0,0595 | 0,0608 |
| 2: lịch sử ngắn, đa dạng | 14.671 | 0,0058 | 0,0230 | 0,0188 | 0,0301 | 0,0319 | 0,0334 | 0,0357 |
| 3: lịch sử dài, thiên về item phổ biến | 4.786 | 0,0027 | 0,0130 | 0,0276 | 0,0279 | 0,0657 | 0,0672 | 0,0663 |

**Phân tích nâng cấp chính theo nhóm.** `hyb` có NDCG@10 cao hơn OPQ ở cả năm nhóm tần suất và cả ba phân khúc, nhưng `hyb` lấy 24 mã đầu từ PQ nên phép so với OPQ gộp cả việc đổi cách lượng tử hóa. Cột RPG PQ tách hai phần, và hai thay đổi tác động lên các nhóm khác nhau. Ở item đích trên 20 lượt và phân khúc 1, gần hết mức tăng so với OPQ đã có ở PQ (PQ − OPQ: +0,0044 và +0,0057; p = 0,0012 và 0,0013), còn `hyb` không khác PQ (p = 0,73 và 0,45). Ở item đích 0–20 lượt, `hyb` cao hơn PQ ở cả bốn nhóm (+0,0013 đến +0,0042); riêng nhóm 0–5, PQ gần bằng OPQ (+0,0001, p = 0,71). Ở nhóm 6–10, 11–15 và 16–20, cả ba seed `hyb` cao hơn cả ba seed PQ; ở nhóm 0–5 hai khoảng chạm nhau. Ở phân khúc 3, `hyb` thấp hơn PQ 0,0009 (p = 0,50). Các p-value theo nhóm là paired t-test theo user trên điểm trung bình seed; sau hiệu chỉnh Holm trên 8 nhóm, chênh lệch `hyb` − PQ chỉ còn ý nghĩa ở phân khúc 2 (p = 0,0028), nên mức tăng theo nhóm tần suất là xu hướng. Trên toàn tập, `hyb` cao hơn PQ 0,0015 NDCG@10 (p theo user = 0,0089; Welch theo seed p = 0,080) và phủ thêm 16,7 điểm phần trăm catalog (Coverage@10 của PQ là 37,40%, thấp hơn OPQ; Welch p = 0,044), nên mức phủ thêm của `hyb` không đến từ PQ. So với OPQ, chênh lệch `hyb` có ý nghĩa theo user (Bảng 7a) nhưng chưa đạt 0,05 ở mức seed: Welch p = 0,062 (NDCG@10) và 0,143 (Coverage@10) với bộ chấm chung (PR #22); p = 0,063 ở mục 5.3 là cùng phép so sánh NDCG@10 trên số của bộ chấm trong code gốc. `text24` thấp hơn PQ ở mọi nhóm, nên không dùng làm đối chứng chính; số liệu của nó, khoảng theo seed và Holm từng nhóm ở mục "Đối chứng của Hybrid" của `rq4_analysis.md`.

**Kết luận mục 7.** RPG đạt NDCG@10 trung bình cao nhất toàn tập nhưng không dẫn đầu mọi nhóm tần suất: ở nhóm 6–10 và 16–20 AR-Rec cao nhất, còn `hyb` cao nhất ở nhóm 11–15 và trên 20. Ở item đích xuất hiện 0–5 lần, mức dẫn đầu của ItemKNN phụ thuộc cấu hình: bản mặc định đạt 0,0181, bản chọn trên validation chỉ đạt 0,0077, xấp xỉ `hyb` (0,0079). So với PQ, mức tăng của `hyb` nằm ở item đích 0–20 lượt (xu hướng, p Holm ≥ 0,11) và phân khúc 2; ở item trên 20 lượt và phân khúc 1, phần tăng so với OPQ chủ yếu đến từ việc đổi sang PQ, còn ở phân khúc 3 `hyb` không hơn PQ.

## 8. Thảo luận

### 8.1. Semantic ID nhìn từ góc độ phân cụm

Mục này diễn giải semantic ID bằng phân cụm phẳng (k-means) và các độ đo đánh giá phân cụm trong và ngoài (bài giảng phân cụm và đánh giá thuật toán phân cụm).

**Một ID là nhiều phân hoạch đồng thời.** Với OPQ, PQ và `hyb`, mỗi vị trí là một phép k-means (K = 256) trên một không gian con, nên ID gồm nhiều phân hoạch của cùng tập item chứ không phải một phân hoạch (RQ khác: các tầng k-means nối tiếp trên phần dư). Điều này phù hợp với kết quả mục 4.2: ARI giữa phân hoạch toàn vector (k-means, Ward) và token đầu của OPQ không quá 0,013, trong khi cặp item cùng cụm vẫn có số token chung gấp khoảng 2 lần (k = 64) đến 3,4 lần (k = 256) cặp khác cụm. Vì vậy ARI hay AMI của từng vị trí chỉ đo một phần thông tin; độ thuần láng giềng @10 đo thông tin của cả ID.

**Bảng 8.1. Độ đo phân cụm, độ khớp luật và NDCG@10 theo biến thể.**

| ID | AMI danh mục lá, trung bình theo vị trí | Độ thuần láng giềng @10, danh mục lá | Cặp luật có ≥ 2 token chung | NDCG@10 test (3 seed) |
|---|---:|---:|---:|---:|
| OPQ | 0,059 | 0,142 | 15,5% | 0,0420 ± 0,0018 |
| PQ | 0,067 | 0,197 | 15,5% | 0,0440 ± 0,0004 |
| RQ | 0,031 | 0,127 | – | 0,0344 ± 0,0010 |
| Ngẫu nhiên | −0,000 | 0,018 | – | 0,0368 ± 0,0005 |
| `hyb` | 0,072 | 0,192 | 68,5% | 0,0455 ± 0,0008 |

Mốc ngẫu nhiên của độ thuần láng giềng là 0,019. Cặp luật là 200 cặp lift cao nhất ở min_support = 0,001; "–" là chưa đo. Nguồn: `rq1/rq1_cluster_summary.csv`, `behavior/behavior_trial_split.csv` (dòng `svd_b8`, tức `hyb`), `hybrid_alignment.md`, `rq1/rq1_runs.csv`. Ngẫu nhiên train trên Kaggle, các ID khác trên Colab; lần chạy lại seed 42 trên Colab cho kết quả trùng (`decisions.md` dòng 29/11).

**Chất lượng cụm và NDCG@10.** Giữa ba cách lượng tử hóa văn bản, độ đo cụm và NDCG@10 xếp cùng thứ tự PQ > OPQ > RQ, nhưng quan hệ này chưa đủ để dự báo chất lượng gợi ý. Thứ nhất, Spearman qua 4 biến thể là ρ = 0,8 với p hoán vị 0,33 (mục 4.3), và chênh lệch PQ so với OPQ không có ý nghĩa thống kê (p = 0,18). Thứ hai, RQ có xu hướng thấp hơn ID ngẫu nhiên về NDCG@10 dù độ thuần láng giềng cao hơn nhiều (0,127 so với 0,018). Thông tin danh mục của RQ dồn vào vài vị trí đầu, trong khi RPG dự đoán 32 token song song; liên hệ giữa hai điểm này là giả thuyết, chưa giải thích được vì sao RQ thấp hơn cả ngẫu nhiên.

**Nhãn danh mục chỉ phản ánh một khía cạnh.** Theo danh mục lá, `hyb` gần bằng PQ (độ thuần 0,192 so với 0,197; AMI 0,072 so với 0,067), nhưng tỉ lệ cặp luật có ≥ 2 token chung là 68,5% so với 15,5%, và NDCG@10 trung bình cao hơn 3,3% (Welch p = 0,062, n = 3). Danh mục và thương hiệu đo độ tương đồng nội dung (và đã nằm trong văn bản encode), không đo quan hệ mua kèm. Mức khớp luật của `hyb` tăng một phần do cách tạo, nên không dùng làm bằng chứng độc lập; hai đối chứng ở Bảng 5.3a cho thấy tín hiệu hành vi có thể đóng góp, với bằng chứng còn hạn chế.

**Kết luận mục 8.1.** Semantic ID dạng PQ/OPQ là tổ hợp nhiều phân cụm trên các không gian con, không nên đánh giá như một phân cụm duy nhất. Embedding văn bản chưa cho thấy cấu trúc cụm đáng kể khi phân cụm toàn vector (mục 4.2), còn tổ hợp token của PQ có độ thuần láng giềng theo danh mục lá gấp khoảng 10 lần mốc ngẫu nhiên (0,197 so với 0,019). Độ đo cụm theo nhãn văn bản xếp đúng thứ tự ba cách lượng tử hóa văn bản nhưng chưa đủ để chọn tokenizer: ID ngẫu nhiên không có ngữ nghĩa vẫn cho NDCG@10 cao hơn RQ, và `hyb` có NDCG@10 trung bình cao hơn PQ mà không hơn rõ về độ đo danh mục.

### 8.2. Luật kết hợp nhìn từ góc độ gợi ý tuần tự

Mục này đặt luật kết hợp (FP-Growth) và mẫu tuần tự (PrefixSpan) cạnh các mô hình dùng thứ tự lịch sử, đánh giá bằng NDCG và kiểm định theo user (bài giảng luật kết hợp, recommender systems).

Các mô hình khác nhau ở cách dùng lịch sử. AR-Rec so tiền đề luật với tập item đã xem, không xét thứ tự và khoảng cách thời gian. SASRec-BCE mã hóa chuỗi item bằng Transformer. RPG biểu diễn mỗi item bằng trung bình embedding các token, đưa chuỗi item qua Transformer rồi dự đoán từng token của item kế tiếp. Dự án chưa có thí nghiệm xáo thứ tự đầu vào của SASRec hay RPG, nên phần đóng góp của thứ tự trong hai mô hình này chưa đo được.

**Bảng 8.2. NDCG@10 trên test, cùng bộ chia, giữ item đã xem.**

| Mô hình | Dùng thứ tự lịch sử | NDCG@10 |
|---|---|---:|
| Popularity | Không | 0,0053 |
| ItemKNN (chọn trên validation) | Không | 0,0297 |
| AR-Rec (luật 1 item ⇒ 1 item) | Không | 0,0310 |
| SASRec-BCE | Có | 0,0224 ± 0,0002 |
| RPG, ID OPQ | Có | 0,0420 ± 0,0018 |
| RPG, ID `hyb` | Có | 0,0455 ± 0,0008 |

Nguồn: `experiments/log.csv`, `arrec_vs_itemknn.md`, `behavior/hyb_vs_baselines.csv`. Hai dòng RPG là số của bộ chấm trong code gốc; chấm lại bằng bộ chấm chung cho 0,0419 và 0,0455 (Bảng 7a). SASRec-BCE chọn checkpoint theo quy tắc của S³-Rec (`decisions.md` dòng 21/11); cùng các checkpoint này đạt 0,0317 khi chấm theo cách của S³-Rec (đặt điểm item đã xem về 0). AR-Rec và ItemKNN được quét lưới trên validation, RPG dùng siêu tham số của paper.

**Luật không thứ tự là một mốc mạnh.** AR-Rec không khác có ý nghĩa so với ItemKNN đã chọn trên validation (+0,0013, p = 0,11) và thấp hơn RPG OPQ 0,0110 (p = 6,25 × 10⁻²⁵; PR #22). Giá trị trung bình của AR-Rec cũng cao hơn SASRec-BCE, nhưng thứ hạng này chỉ đúng với bộ checkpoint BCE và cách chấm giữ item đã xem; chênh lệch giữa hai mô hình chưa được kiểm định, và không cho biết thứ tự vô ích vì hai mô hình còn khác nhau về biểu diễn, hàm mất mát và cách chọn cấu hình. Về độ phủ, AR-Rec chỉ đưa 23,5% catalog vào top-10 (ItemKNN chọn trên validation: 94,7%) và 12,3% vị trí thuộc nhóm long-tail. AR-Rec dùng toàn bộ lịch sử, ItemKNN dùng tối đa 50 item gần nhất.

**Thứ tự trong cặp item.** Hướng của các cặp phổ biến lệch rõ (74,7% cặp có một hướng chiếm ≥ 80% số user, kỳ vọng ngẫu nhiên 1,7%; đếm tối thiểu 12), nhưng 96% cặp có ý nghĩa mang hướng trùng với item nào xuất hiện sớm hơn. Trên validation, luật có hướng hơn luật không thứ tự 0,0045 NDCG@10, song phần tăng tập trung ở user có nhãn trùng ngày với item train cuối, nơi thứ tự do quy tắc phá hòa theo ASIN quyết định; hoán vị các item trùng ngày làm luật có hướng thấp hơn luật không thứ tự (0,0346–0,0354 so với 0,0373). Riêng user có nhãn muộn hơn còn mức tăng nhỏ qua hoán vị ở đếm tối thiểu 12 (khoảng +0,0018), không ổn định ở đếm tối thiểu 3 (mục 5.2). Kết quả này chỉ áp dụng cho luật 1 item ⇒ 1 item và không kết luận cho SASRec hay RPG. Quy tắc phá hòa ảnh hưởng cả bộ chia: 10.662 user có nhãn validation trùng ngày với item train cuối và 9.719 user có validation và test trùng ngày, nên số liệu test của mô hình tuần tự cũng chịu yếu tố này.

**Luật và gợi ý của RPG.** Với luật cấu hình AR-Rec, 71,2% user được RPG (OPQ) gợi ý đúng có nhãn nằm trong hậu quả của luật khớp lịch sử, so với 13,3% trên mọi user test: gợi ý đúng của RPG trùng nhiều với các cặp (lịch sử, nhãn) đã có trong đồng xuất hiện của train. Đây là mức trùng lặp, không phải phân tách nguyên nhân. `hyb` có thêm user đúng nhưng tỉ lệ phủ không tăng (70,7%), nên chưa có bằng chứng phần tăng thêm đi qua các cặp mà luật biết (mục 5.3). Về phía ID, 84,5% trong 200 cặp lift cao nhất (min_support = 0,001) không đạt 2 token chung trong ID OPQ: phần lớn quan hệ mua kèm mà luật ghi nhận không được ID văn bản thể hiện.

**Mức gộp.** Khi gộp item lên danh mục độ sâu 2 và 3, luật phủ toàn bộ user nhưng không vượt Popularity cùng kích thước; ở thương hiệu và độ sâu 4, luật hơn nhẹ (+0,010 và +0,042, chưa kiểm định). Ở cấp item, luật chỉ phủ 39,1% user nhưng chênh lệch so với Popularity cùng kích thước lớn nhất (hit rate 0,139 so với 0,033, min_support = 0,0005; Bảng 5.1b). Hit rate giữa các cấp không so trực tiếp vì tập đích khác nhau.

**Kết luận mục 8.2.** Luật đồng xuất hiện không thứ tự là một mốc mạnh trên Beauty: AR-Rec đạt khoảng 74% NDCG@10 của RPG OPQ và phần lớn gợi ý đúng của RPG trùng với cặp mà luật biết. Với luật 1 item ⇒ 1 item, mức tăng của luật có hướng trên toàn bộ user do quy tắc phá hòa; mức tăng nhỏ còn lại ở user có nhãn muộn hơn chưa tách được khỏi thời điểm item, nên chưa chứng minh được thói quen mua theo thứ tự bổ sung thông tin dự báo.

## 9. Hạn chế và hướng tiếp theo

_Chưa có bản viết. Phụ trách: C (bản v2). Nguồn số liệu: đoạn "Hạn chế" của các mục và `decisions.md`._

## Phụ lục

- A. Bảng mapping kiến thức học phần: [knowledge_mapping.md](knowledge_mapping.md)
- B. Bảng kết quả đầy đủ: [experiments/log.csv](../experiments/log.csv)
