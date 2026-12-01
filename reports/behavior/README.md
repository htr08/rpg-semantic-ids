# Kết quả nâng cấp chính (ID lai `hyb`)

Các file ở đây là bản sao kết quả gốc trên Drive nhóm (`rpg/share/behavior/`, `rpg/results/`, `rpg/share/ID_MANIFEST.json`), để số trong `reports/decisions.md` truy được về repo (kế hoạch 8.2). Giá trị chép nguyên, không làm tròn; chỉ khác cách xuống dòng và thụt lề JSON.

| File | Nguồn | Nội dung |
|---|---|---|
| `behavior_trial.csv`, `behavior_recommendation.json` | notebook Colab v9.4, `src.behavior_ids trial --mode blend` | Lần thử ghép theo α rồi OPQ (đã bỏ): độ đo cụm, độ khớp hành vi, proxy NDCG@10 trên 5.000 user validation |
| `behavior_trial_split.csv`, `behavior_recommendation_split.json` | notebook Colab v9.5, `src.behavior_ids trial --mode split` | Lần thử chia codebook, mốc PQ của RQ1, proxy trên toàn bộ 22.363 user validation, chênh lệch ghép cặp theo user (sai số chuẩn, z). Đề xuất `svd_b8` = bộ `hyb` |
| `order_check.json` | v9.4 và v9.5 | Kiểm tra thứ tự hàng của embedding đồng xuất hiện của C: 33 hàng 0 trùng 33 item ngoài train; cặp mua liền nhau giống nhau hơn cặp ngẫu nhiên |
| `ID_MANIFEST.json` | `rpg/share/ID_MANIFEST.json` | Mục `hyb` và `beh`: tên file, sha256 đầy đủ, cấu hình, sha256 và nguồn của embedding đồng xuất hiện |
| `run_results/<run>.json`, `run_results/<run>.ids.json` | `rpg/results/` | Kết quả từng lần train (test, epoch tốt nhất, giờ GPU, số item đồ thị duyệt) và bộ ID đã dùng (sha256). Ba lần `hyb` dùng chung một bộ ID |
| `hyb_vs_baselines.csv` | `python -m src.behavior_ids compare --variant hyb --baseline pq opq hybshuf` | Trung bình ± độ lệch chuẩn 4 chỉ số, chênh lệch tương đối, Welch (tham khảo) và chênh lệch theo từng seed |
| `control_hybshuf.json`, `run_results/hybshuf_s4*.json` | notebook Colab v9.6, `src.behavior_ids control` | Thí nghiệm kiểm soát: `hyb` với khối 8 mã hành vi xáo giữa các item (24 mã văn bản giữ nguyên, 0 va chạm): proxy validation và kết quả train 3 seed. Mục `hybshuf` trong `ID_MANIFEST.json` |

Bảng `reports/rq1/rq1_runs.csv` có thêm các hàng `hyb`, `beh` và `hybshuf` (cùng cột với RQ1, gồm `n_visited_items`). Lệnh tạo lại mọi bộ ID: README, mục "Tạo semantic ID và nâng cấp chính".

Thư mục kết quả từng lần train tên `run_results/`, không phải `runs/`, vì `.gitignore` bỏ qua mọi thư mục `runs/`.
