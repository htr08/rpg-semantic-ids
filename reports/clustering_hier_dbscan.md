# So sánh phân cụm: Ward, k-means và DBSCAN trên embedding

Embedding 12101 item × 768 chiều, chuẩn hóa L2, PCA 50 chiều (giữ 0.6947 phương sai), seed 42. Silhouette dùng khoảng cách cosine; Davies–Bouldin dùng khoảng cách Euclid. Sinh bởi `python -m src.clustering_compare`.

Nguồn embedding: `data/processed/item_embeddings.npy`, SHA-256 `a2b542bdf8f34b1f6c81695b5cff7f3c3b98d75d06bab51721bd10b54628a836`. File không nằm trong repo (`*.npy` bị `.gitignore`).

Checksum khớp `item_emb_sentence_t5.npy` trong gói chia sẻ do nhóm A gửi (`share-20261125T050341Z-1-001.zip`). Theo `README.txt` của gói, file này là embedding từ code gốc `RPG_KDD2025` commit `7dcf95c`, `sentence-t5-base`, 12101 × 768 float32 trước PCA, hàng i ứng với `item_id` i + 1 (đã đối chiếu với `items.jsonl`). Repo chưa có script tạo lại file (`scripts/build_semantic_ids.py` mới là khung rỗng) và chưa có liên kết tải cố định; người tái lập cần nhận gói từ nhóm A, chép file vào đường dẫn mặc định (hoặc truyền `--embeddings`) và đối chiếu SHA-256.

Semantic ID: `semantic_ids.npy`, SHA-256 `e7b2c233ff44b652e735bde04e5f844ab301bb2a6e8fa2f873ef1f11acfc503b` (OPQ 32 × 256 của code gốc; hàng i ứng với `item_id` i + 1).

## Ward và k-means trên cùng mẫu 5000 item

Cột "Chiều" là số chiều của không gian chạy thuật toán (50 = sau PCA, 768 = chuẩn hóa L2 trước PCA); silhouette và Davies–Bouldin của dòng 768 chiều đo trong không gian 768 chiều nên không so trực tiếp với dòng 50 chiều.

| Thuật toán | Chiều | k | Silhouette | Davies–Bouldin | Kích thước cụm nhỏ nhất | Cụm đơn lẻ | Giây | ARI với token đầu | Token chung: cùng cụm | khác cụm | mọi cặp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ward | 50 | 64 | 0.1123 | 2.6190 | 26 | 0 | 3.86 | 0.0074 | 0.274 | 0.141 | 0.143 |
| kmeans | 50 | 64 | 0.1583 | 2.5082 | 24 | 0 | 27.89 | 0.0072 | 0.283 | 0.141 | 0.143 |
| kmeans | 768 | 64 | 0.0909 | 3.2196 | 22 | 0 | 78.36 | 0.0074 | 0.284 | 0.141 | 0.143 |
| ward | 50 | 256 | 0.1142 | 2.3358 | 4 | 0 | 1.30 | 0.0119 | 0.470 | 0.142 | 0.143 |
| kmeans | 50 | 256 | 0.1183 | 2.4554 | 3 | 0 | 3.45 | 0.0114 | 0.481 | 0.142 | 0.143 |
| kmeans | 768 | 256 | 0.0927 | 2.8034 | 1 | 1 | 40.24 | 0.0125 | 0.487 | 0.142 | 0.143 |
| ward | 50 | 1024 | 0.1699 | 1.6063 | 1 | 14 | 1.38 | 0.0121 | 0.990 | 0.142 | 0.143 |
| kmeans | 50 | 1024 | 0.1108 | 1.6721 | 1 | 92 | 10.79 | 0.0114 | 0.875 | 0.142 | 0.143 |
| kmeans | 768 | 1024 | 0.1139 | 1.7629 | 1 | 155 | 159.92 | 0.0119 | 0.887 | 0.142 | 0.143 |

ARI giữa nhãn cụm và token đầu của semantic ID OPQ; "Token chung" là số vị trí (trong 32) có cùng mã của cặp item, trung bình trên mọi cặp cùng cụm, mọi cặp khác cụm và mọi cặp trong mẫu. Mỗi token OPQ mã hóa một không gian con riêng của vector nên không có lý do để một cụm trên toàn vector trùng với token đầu; mốc so sánh là cột "mọi cặp".

## DBSCAN (cosine) trên toàn bộ item

eps `knee` lấy tại điểm gãy của đường k-distance; `qX` là phân vị X của đường đó. Silhouette và Davies–Bouldin chỉ tính trên điểm không nhiễu (— khi dưới 2 cụm). Silhouette tính trên mẫu tối đa 5000 điểm không nhiễu nên các cụm rất nhỏ có thể không vào mẫu; giá trị giữa các dòng chỉ so sánh được một cách tương đối.

| PCA | MinPts | eps (quy tắc) | eps | Số cụm | Tỉ lệ nhiễu | Cụm lớn nhất / mọi item | Silhouette | Davies–Bouldin | ARI với token đầu | Token chung: cùng cụm | khác cụm | mọi cặp |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 5 | knee | 0.3147 | 4 | 0.0429 | 0.9557 | -0.1379 | 1.7628 | 0.0000 | 0.145 | 0.118 | 0.144 |
| 50 | 5 | q0.50 | 0.2068 | 56 | 0.3468 | 0.4604 | -0.2788 | 1.6066 | 0.0004 | 0.161 | 0.141 | 0.152 |
| 50 | 5 | q0.75 | 0.2632 | 18 | 0.1354 | 0.8519 | -0.2893 | 1.7988 | 0.0001 | 0.147 | 0.123 | 0.147 |
| 50 | 5 | q0.90 | 0.3184 | 4 | 0.0393 | 0.9592 | -0.0727 | 1.7595 | 0.0000 | 0.144 | 0.117 | 0.144 |
| 50 | 10 | knee | 0.3596 | 2 | 0.0179 | 0.9813 | -0.0085 | 1.9522 | 0.0000 | 0.144 | 0.116 | 0.144 |
| 50 | 10 | q0.50 | 0.2431 | 11 | 0.2716 | 0.5505 | -0.1042 | 1.7808 | 0.0002 | 0.157 | 0.141 | 0.151 |
| 50 | 10 | q0.75 | 0.3007 | 2 | 0.0849 | 0.9140 | -0.0051 | 1.6832 | 0.0000 | 0.146 | 0.108 | 0.146 |
| 50 | 10 | q0.90 | 0.3558 | 1 | 0.0207 | 0.9793 | — | — | 0.0000 | 0.144 | — | 0.144 |
| 50 | 20 | knee | 0.4070 | 1 | 0.0064 | 0.9936 | — | — | 0.0000 | 0.143 | — | 0.143 |
| 50 | 20 | q0.50 | 0.2791 | 3 | 0.2113 | 0.7403 | -0.0340 | 1.8615 | -0.0001 | 0.151 | 0.140 | 0.149 |
| 50 | 20 | q0.75 | 0.3397 | 2 | 0.0516 | 0.9474 | 0.0025 | 1.8041 | 0.0000 | 0.145 | 0.114 | 0.145 |
| 50 | 20 | q0.90 | 0.3949 | 1 | 0.0091 | 0.9909 | — | — | 0.0000 | 0.144 | — | 0.144 |
| 20 | 5 | knee | 0.1821 | 2 | 0.0362 | 0.9636 | -0.0154 | 1.3452 | 0.0000 | 0.144 | 0.124 | 0.144 |
| 20 | 5 | q0.50 | 0.1007 | 56 | 0.3472 | 0.3783 | -0.2942 | 1.4544 | 0.0011 | 0.169 | 0.141 | 0.152 |
| 20 | 5 | q0.75 | 0.1380 | 15 | 0.1312 | 0.8122 | -0.3475 | 1.6576 | -0.0000 | 0.148 | 0.136 | 0.146 |
| 20 | 5 | q0.90 | 0.1783 | 3 | 0.0413 | 0.9563 | -0.1490 | 1.8672 | 0.0000 | 0.145 | 0.116 | 0.144 |
| 20 | 10 | knee | 0.2121 | 1 | 0.0186 | 0.9814 | — | — | 0.0000 | 0.144 | — | 0.144 |
| 20 | 10 | q0.50 | 0.1225 | 6 | 0.2879 | 0.5406 | -0.0242 | 1.5226 | 0.0002 | 0.156 | 0.142 | 0.151 |
| 20 | 10 | q0.75 | 0.1645 | 5 | 0.0883 | 0.9084 | -0.2278 | 1.8089 | 0.0000 | 0.146 | 0.133 | 0.146 |
| 20 | 10 | q0.90 | 0.2085 | 1 | 0.0212 | 0.9788 | — | — | 0.0000 | 0.144 | — | 0.144 |
| 20 | 20 | knee | 0.2427 | 1 | 0.0120 | 0.9880 | — | — | 0.0000 | 0.144 | — | 0.144 |
| 20 | 20 | q0.50 | 0.1464 | 6 | 0.2276 | 0.5733 | 0.0312 | 1.5359 | 0.0004 | 0.155 | 0.140 | 0.149 |
| 20 | 20 | q0.75 | 0.1936 | 1 | 0.0571 | 0.9429 | — | — | 0.0000 | 0.145 | — | 0.145 |
| 20 | 20 | q0.90 | 0.2406 | 1 | 0.0135 | 0.9865 | — | — | 0.0000 | 0.144 | — | 0.144 |

Cột ARI và token chung của DBSCAN bỏ điểm nhiễu; "mọi cặp" tính trên các điểm không nhiễu.

## Tóm tắt DBSCAN

- Tại eps ở điểm gãy (6 cấu hình): số cụm 1–4, cụm lớn nhất chiếm 95.6%–99.4% số item, nhiễu 0.6%–4.3%.
- Số cấu hình có ít nhất 2 cụm và cụm lớn nhất dưới 50% số item: 2 / 24 cấu hình đã chạy.
