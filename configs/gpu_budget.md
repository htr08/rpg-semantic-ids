# Ngân sách GPU

Người theo dõi: thành viên A. Cập nhật sau mỗi lần train.

- Thực tế: 1,2–1,6 giờ/lần train RPG trên Colab T4 (trung bình 1,37 giờ qua 3 seed main, 14/11); ước tính ban đầu 3–4 giờ.
- SASRec-BCE theo S³-Rec hoàn tất 3 seed ngày 20/11 với khoảng 0,54 giờ. Tổng thời gian gồm các lần chạy thử và chạy chính là khoảng 5,98/45 giờ, còn khoảng 39,02 giờ.
- Kiểm tra adapter ngày 23/11 (chế độ a 0,11 giờ; Cổng 2 1,71 giờ; chấm lại 0,05 giờ) nâng tổng lên khoảng 7,85/45 giờ, còn khoảng 37,15 giờ.
- RQ1 ngày 24/11 trên Kaggle (PQ bản đầu và ngẫu nhiên, mỗi biến thể 3 seed, 8,66 giờ) nâng tổng lên khoảng 16,51/45 giờ, còn khoảng 28,49 giờ. PQ bản đầu (4,53 giờ) bị bỏ sau review 25/11 (xem `reports/decisions.md`) nhưng giờ GPU vẫn tính.
- RQ1 ngày 26/11 trên Colab (PQ và RQ, mỗi biến thể 3 seed, 8,54 giờ) nâng tổng lên khoảng 25,05/45 giờ, còn khoảng 19,95 giờ. RQ1 đã đủ 4 biến thể × 3 seed.
- 27/11 và 01/12: 6 lượt xuất ranking (`main`, `hyb` × 3 seed, 27/11), 4 lượt ablation đồ thị của `main_s42` (27/11, khoảng 0,10 giờ) và 2 lượt thử seed giải mã của `hyb_s42` (seed 43, 44, 01/12) chấm checkpoint trên RTX 4060 cục bộ, tổng khoảng 0,73 giờ, không tính vào ngân sách 45 giờ.
- Nền tảng: Google Colab (chính) + Kaggle (dự phòng, chạy song song từ Tuần 3). Mọi output ghi vào Drive `MyDrive/rpg/`.
- Ngân sách trần: 45 giờ GPU. Đã dùng khoảng 39,26 giờ (01/12, 87%): RQ1 và nâng cấp chính đã đủ 3 seed, cộng 1 lần kiểm tra nền tảng (`random_colab_s42`, 1,43 giờ) và 6 lần kiểm soát (`hybshuf_s42–44`, 4,10 giờ; `text24_s42–44`, 3,16 giờ). Còn khoảng 5,7 giờ; đóng băng thí nghiệm 5/12.
- Đã vượt ngưỡng cảnh báo 80% (36 giờ) của kế hoạch 1.3 ngày 30/11. Danh sách cắt giảm: mục 1 (encoder mới) không làm; mục 2 (biến thể RQ) và mục 4 (seed nâng cấp chính) không cần cắt vì đã train xong trước khi chạm ngưỡng; mục 3 (Louvain) chạy trên CPU nên không tốn GPU. Sau đó chỉ chạy thêm control `text24` (3 seed, 3,16 giờ, review PR #20); phần GPU còn lại dành cho suy luận lại từ checkpoint cho phân tích cold-start, không train thêm.
- Ngưỡng cảnh báo: 80% ngân sách (36 giờ) → áp dụng danh sách cắt giảm trong `docs/project_plan.md`, mục 1.3.

## Kế hoạch các lần train

| # | Run | Seed | Số lần | Ghi chú |
|---|---|---|---|---|
| 1 | `rpg_main` | 42, 43, 44 | 3 | Cấu hình chính, không cắt giảm. **Xong 14/11** |
| 2 | `pq_s*`, `rq_s*`, `random_s*` | 42, 43, 44 | 12 (9 dùng + 3 PQ bản đầu đã bỏ) | RQ1. 3 seed vì chênh lệch giữa các seed của main khoảng 8%. Ngẫu nhiên xong 24/11; PQ (bản đầu bị bỏ) và RQ xong 26/11 trên Colab |
| 3 | `beh_s42`, `hyb_s*` | 42 (beh); 42, 43, 44 (hyb) | 4 | Nâng cấp chính (`configs/variants_behavior.yaml`). `beh` (ghép α = 0,25 + OPQ) 1 seed ngày 27/11 rồi bỏ; `hyb` (24 mã văn bản + 8 mã hành vi, PQ) **xong 27/11** |
| 3b | `hybshuf_s42–44` | 42, 43, 44 | 3 | Thí nghiệm kiểm soát theo review PR `upgrade/hybrid-ids`: `hyb` với khối 8 mã hành vi xáo giữa các item (notebook v9.6). **Xong 30/11** |
| 3c | `text24_s42–44` | 42, 43, 44 | 3 | Thí nghiệm kiểm soát theo review lần 2 PR `upgrade/hybrid-ids`: chỉ 24 mã văn bản, `n_codebook` = 24 (notebook v9.7). **Xong 01/12** |
| 4 | Dự phòng | – | 2 | Đã dùng 1 lần: `random_colab_s42` (kiểm tra nền tảng, 29/11) |
| 5 | SASRec-BCE theo S³-Rec | 42, 43, 44 | 3 | **Xong 20/11**, best epoch 54/78/54 |
| 6 | Kiểm tra adapter (Cổng 2) | 42 | 1 + 1 thử chế độ (a) | **Xong 23/11**, kết quả giống hệt `main_s42` |

## Nhật ký sử dụng

| Ngày | Run | Seed | Nền tảng / tài khoản | Giờ GPU | Tích lũy (giờ) | Còn lại (giờ) |
|---|---|---|---|---|---|---|
| 14/11 | `smoke` (2 epoch) | 42 | Colab / TK A | 0,18 | 0,18 | 44,82 |
| 14/11 | `main_s42` | 42 | Colab / TK A | 1,60 | 1,78 | 43,22 |
| 14/11 | `main_s42_salvage` (chỉ chấm test) | 42 | Colab / TK A | 0,05 | 1,83 | 43,17 |
| 14/11 | `main_s43` | 43 | Colab / TK A | 1,27 | 3,10 | 41,90 |
| 14/11 | `main_s44` | 44 | Colab / TK A | 1,23 | 4,33 | 40,67 |
| 14/11 | `main_s43_salvage` (chỉ chấm test) | 43 | Colab / TK A | 0,04 | 4,37 | 40,63 |
| 19/11 | `sasrec_ce_s42` | 42 | Kaggle / B | ≈ 0,35 | ≈ 4,72 | ≈ 40,28 |
| 19/11 | `sasrec_ce_s43` | 43 | Kaggle / B | ≈ 0,39 | ≈ 5,11 | ≈ 39,89 |
| 19/11 | `sasrec_ce_s44` | 44 | Kaggle / B | ≈ 0,33 | ≈ 5,44 | ≈ 39,56 |
| 20/11 | `sasrec_paper_s42` | 42 | Kaggle / B | ≈ 0,16 | ≈ 5,60 | ≈ 39,40 |
| 20/11 | `sasrec_paper_s43` | 43 | Kaggle / B | ≈ 0,22 | ≈ 5,82 | ≈ 39,18 |
| 20/11 | `sasrec_paper_s44` | 44 | Kaggle / B | ≈ 0,16 | ≈ 5,98 | ≈ 39,02 |
| 23/11 | `adapter_emb_smoke` (chế độ a, 1 epoch) | 42 | Colab / TK A | 0,11 | ≈ 6,09 | ≈ 38,91 |
| 23/11 | `adapter_opq_s42` (Cổng 2) | 42 | Colab / TK A | 1,71 | ≈ 7,80 | ≈ 37,20 |
| 23/11 | `adapter_opq_s42_salvage` (chỉ chấm test) | 42 | Colab / TK A | 0,05 | ≈ 7,85 | ≈ 37,15 |
| 24/11 | `pq_s42` (RQ1, bản đầu, **đã bỏ**) | 42 | Kaggle / TK A | 1,63 | ≈ 9,48 | ≈ 35,52 |
| 24/11 | `random_s42` (RQ1) | 42 | Kaggle / TK A | 1,41 | ≈ 10,89 | ≈ 34,11 |
| 24/11 | `pq_s43` (RQ1, bản đầu, **đã bỏ**) | 43 | Kaggle / TK A | 1,41 | ≈ 12,30 | ≈ 32,70 |
| 24/11 | `random_s43` (RQ1) | 43 | Kaggle / TK A | 1,22 | ≈ 13,52 | ≈ 31,48 |
| 24/11 | `pq_s44` (RQ1, bản đầu, **đã bỏ**) | 44 | Kaggle / TK A | 1,49 | ≈ 15,01 | ≈ 29,99 |
| 24/11 | `random_s44` (RQ1) | 44 | Kaggle / TK A | 1,50 | ≈ 16,51 | ≈ 28,49 |
| 26/11 | `pq_s42` (RQ1) | 42 | Colab | 1,43 | ≈ 17,94 | ≈ 27,06 |
| 26/11 | `pq_s43` (RQ1) | 43 | Colab | 1,13 | ≈ 19,07 | ≈ 25,93 |
| 26/11 | `pq_s44` (RQ1) | 44 | Colab | 1,32 | ≈ 20,39 | ≈ 24,61 |
| 26/11 | `rq_s42` (RQ1) | 42 | Colab | 1,50 | ≈ 21,89 | ≈ 23,11 |
| 26/11 | `rq_s43` (RQ1) | 43 | Colab | 1,89 | ≈ 23,78 | ≈ 21,22 |
| 26/11 | `rq_s44` (RQ1) | 44 | Colab | 1,27 | ≈ 25,05 | ≈ 19,95 |
| 27/11 | `beh_s42` (nâng cấp chính, thử 1 seed) | 42 | Colab | 1,40 | ≈ 26,45 | ≈ 18,55 |
| 27/11 | `hyb_s42` (nâng cấp chính, thử 1 seed) | 42 | Colab | 1,43 | ≈ 27,88 | ≈ 17,12 |
| 27/11 | `hyb_s43` (nâng cấp chính) | 43 | Colab | 1,54 | ≈ 29,42 | ≈ 15,58 |
| 27/11 | `hyb_s44` (nâng cấp chính) | 44 | Colab | 1,15 | ≈ 30,57 | ≈ 14,43 |
| 29/11 | `random_colab_s42` (kiểm tra nền tảng, review PR `rq1/analysis`) | 42 | Colab | 1,43 | ≈ 32,00 | ≈ 13,00 |
| 30/11 | `hybshuf_s42` (kiểm soát, review PR `upgrade/hybrid-ids`) | 42 | Colab | 1,62 | ≈ 33,62 | ≈ 11,38 |
| 30/11 | `hybshuf_s43` (kiểm soát) | 43 | Colab | 1,20 | ≈ 34,82 | ≈ 10,18 |
| 30/11 | `hybshuf_s44` (kiểm soát) | 44 | Colab | 1,28 | ≈ 36,10 | ≈ 8,90 |
| 01/12 | `text24_s42` (kiểm soát, review lần 2 PR `upgrade/hybrid-ids`) | 42 | Colab | 1,13 | ≈ 37,23 | ≈ 7,77 |
| 01/12 | `text24_s43` (kiểm soát) | 43 | Colab | 1,10 | ≈ 38,33 | ≈ 6,67 |
| 01/12 | `text24_s44` (kiểm soát) | 44 | Colab | 0,93 | ≈ 39,26 | ≈ 5,74 |

Các lượt SASRec dùng `elapsed_seconds / 3600` trong `run.json` hoặc
`run_seconds / 3600` trong `result.json` làm ước tính thời gian chạy
CUDA một tiến trình. Ước tính này tính từ lúc bắt đầu chạy mô hình đến lúc
chấm xong test. Lượt S³-Rec ghi nhận Tesla T4 trong `result.json`.
