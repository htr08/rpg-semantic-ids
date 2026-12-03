# Kết quả nâng cấp chính (ID lai `hyb`)

Các file ở đây là bản sao kết quả gốc trên Drive nhóm (`rpg/share/behavior/`, `rpg/results/`, `rpg/share/ID_MANIFEST.json`), để số trong `reports/decisions.md` truy được về repo (kế hoạch 8.2). Giá trị chép nguyên, không làm tròn; chỉ khác cách xuống dòng và thụt lề JSON.

| File | Nguồn | Nội dung |
|---|---|---|
| `behavior_trial.csv`, `behavior_recommendation.json` | notebook Colab v9.4, `src.behavior_ids trial --mode blend` | Lần thử ghép theo α rồi OPQ (đã bỏ): độ đo cụm, độ khớp hành vi, proxy NDCG@10 trên 5.000 user validation |
| `behavior_trial_split.csv`, `behavior_recommendation_split.json` | notebook Colab v9.5, `src.behavior_ids trial --mode split` | Lần thử chia codebook, mốc PQ của RQ1, proxy trên toàn bộ 22.363 user validation, chênh lệch ghép cặp theo user (sai số chuẩn, z). Đề xuất `svd_b8` = bộ `hyb` |
| `order_check.json` | v9.4 và v9.5 | Kiểm tra thứ tự hàng của embedding đồng xuất hiện của C: 33 hàng 0 trùng 33 item ngoài train; cặp mua liền nhau giống nhau hơn cặp ngẫu nhiên |
| `ID_MANIFEST.json` | `rpg/share/ID_MANIFEST.json` | Mục `hyb`, `beh`, `hybshuf` và `text24`: tên file, sha256 đầy đủ, cấu hình, sha256 và nguồn của embedding đồng xuất hiện |
| `run_results/<run>.json`, `run_results/<run>.ids.json` | `rpg/results/` | Kết quả từng lần train (test, epoch tốt nhất, giờ GPU, số item đồ thị duyệt) và bộ ID đã dùng (sha256). Ba lần `hyb` dùng chung một bộ ID |
| `hyb_vs_baselines.csv` | `python -m src.behavior_ids compare --variant hyb --baseline pq opq hybshuf text24` | Trung bình ± độ lệch chuẩn 4 chỉ số, chênh lệch tương đối, Welch (tham khảo) và chênh lệch theo từng seed |
| `control_hybshuf.json`, `run_results/hybshuf_s4*.json` | notebook Colab v9.6, `src.behavior_ids control` | Thí nghiệm kiểm soát: `hyb` với khối 8 mã hành vi xáo giữa các item (24 mã văn bản giữ nguyên, 0 va chạm): proxy validation và kết quả train 3 seed. Mục `hybshuf` trong `ID_MANIFEST.json` |
| `control_text24.json`, `run_results/text24_s4*.json` | notebook Colab v9.7, `src.behavior_ids control --mode drop` | Thí nghiệm kiểm soát thứ hai: chỉ 24 mã văn bản của `hyb` (= 24 mã đầu của PQ), bỏ 8 mã hành vi, train với `n_codebook` = 24 (6 item va chạm): proxy validation và kết quả train 3 seed. Mục `text24` trong `ID_MANIFEST.json` |

Bảng `reports/rq1/rq1_runs.csv` có thêm các hàng `hyb`, `beh`, `hybshuf` và `text24` (cùng cột với RQ1, gồm `n_visited_items`). Lệnh tạo lại mọi bộ ID: README, mục "Tạo semantic ID và nâng cấp chính".

Thư mục kết quả từng lần train tên `run_results/`, không phải `runs/`, vì `.gitignore` bỏ qua mọi thư mục `runs/`.

Ghi chú:

- **Tái lập bit-by-bit.** sha256 của một bộ ID chỉ so được khi tạo lại trong cùng môi trường (faiss 1.12.0, scikit-learn 1.6.1, numpy 2.4.6 trên Colab, ghi trong `ID_MANIFEST.json`). `requirements.txt` ghim phiên bản khác (faiss-cpu 1.8.0.post1, scikit-learn 1.5.2, numpy 1.26.4); dựng lại `hyb` ở môi trường đó cho ID gần giống chứ không trùng (review PR #20: 31% ô mã trùng, ARI theo vị trí 0,87–0,96, proxy 0,02167 so với 0,02166). File ID trên Drive (`rpg/share/`, sha256 trong manifest) là bản dùng để train.
- **Múi giờ.** Ngày giờ trong `experiments/log.csv`, `configs/gpu_budget.md` và `reports/decisions.md` là giờ Việt Nam (UTC+7). `created_at` trong `ID_MANIFEST.json` và `finished_at` trong `run_results/*.json` là giờ máy Colab (UTC).
- **`min_z: null`** trong `behavior_recommendation_split.json`: file sinh trước khi có cờ `--min-z`. Kết luận không đổi khi áp ngưỡng 2: `svd_b8` có z = 8,8.

