# rpg-semantic-ids

Khai phá cấu trúc ẩn sau Semantic ID: phân cụm, mẫu mua kèm và hiện tượng hub trong hệ gợi ý sinh RPG (KDD 2025).

Dự án học phần *Khai phá & Phân tích dữ liệu*, nhóm 3 thành viên, bắt đầu từ 6/11/2026 (hạn nộp ban đầu 10/12 đã được lùi; lịch trong `docs/project_plan.md` là lịch ban đầu). Mô hình RPG (Hou và cộng sự, KDD 2025) được dùng làm công cụ để phân tích dữ liệu sản phẩm Amazon Beauty (2014, 5-core: 22.363 user, 12.101 item, 198.502 tương tác gốc; 176.139 tương tác trong train + validation).

Kế hoạch đầy đủ: [docs/project_plan.md](docs/project_plan.md).

## Câu hỏi nghiên cứu

| Mã | Nội dung |
|---|---|
| RQ1 | Semantic ID (OPQ, PQ, RQ, ngẫu nhiên) có phải là một phép phân cụm tốt không; chất lượng cụm có đi cùng NDCG không. |
| RQ2 | Mẫu mua kèm (FP-Growth, PrefixSpan) có được phản ánh trong semantic ID không; đưa tín hiệu hành vi vào semantic ID có cải thiện gợi ý không. |
| RQ3 | Đồ thị kNN dùng để giải mã có hiện tượng hub không; hub có bị gợi ý quá mức không; cộng đồng Louvain có trùng với danh mục không. |
| RQ4 | Coverage, long-tail, cold-start và phân khúc người dùng: mô hình tốt và kém với nhóm nào. |

## Phần của tác giả và phần tự viết

| Thành phần | Nguồn |
|---|---|
| [RPG_KDD2025](https://github.com/facebookresearch/RPG_KDD2025/tree/7dcf95c) | Code gốc của tác giả bài báo, khóa ở commit `7dcf95c`, không sửa và không commit vào repo này. Clone riêng (trên Colab: `/content/RPG_KDD2025`); `scripts/run_rpg.py` gọi `genrec.pipeline.Pipeline` của nó. |
| RecBole | Thư viện bên ngoài, dùng cho baseline Popularity và ItemKNN. |
| [S³-Rec](https://github.com/aHuiWang/CIKM2020-S3Rec/tree/49a890dcb516c9ed3126564495234ea74d5cd566) | Code gốc huấn luyện SASRec-BCE. Script tải mã đã pin và bộ chấm chung do nhóm viết. |
| `adapters/` | Tự viết: nạp semantic ID hoặc embedding do nhóm tạo vào code gốc. |
| `src/`, `scripts/`, `notebooks/` | Tự viết: pipeline dữ liệu, tokenizer, đánh giá, khai phá mẫu, phân cụm, phân tích đồ thị. |

## Cấu trúc thư mục

```text
.github/workflows/   CI: pytest cho src/ và adapters/
configs/             cấu hình từng thí nghiệm (*.yaml) và gpu_budget.md
data/raw/            dữ liệu thô (không commit)
data/processed/      chuỗi, embedding, semantic_ids.npy (không commit)
data/splits/         chỉ số leave-last-out dùng chung (commit)
third_party/         chỗ đặt bản clone code gốc khi chạy trên máy (không commit)
adapters/            adapter nạp semantic ID / embedding vào code gốc
notebooks/           01_eda.ipynb (EDA) và kaggle_export_rankings.ipynb (xuất ranking test trên Kaggle); các phân tích khác chạy bằng module trong src/
scripts/             tải dữ liệu, tạo semantic ID, chạy baseline và RPG, run_all.sh
src/                 module tự viết (preprocessing, tokenizer, evaluate, patterns, graph, ...)
tests/               unit test
experiments/log.csv  nhật ký thí nghiệm (run, config, seed, giờ GPU, kết quả)
reports/             báo cáo, hình, bảng mapping kiến thức, quyết định của nhóm
docs/                tài liệu kế hoạch
```

## Thiết lập môi trường

Dự án dùng hai bộ phiên bản thư viện, cho hai việc khác nhau. Không cài hai bộ vào cùng một môi trường: chúng ghim `faiss-cpu` và `sentence-transformers` khác nhau, nên cài bộ sau sẽ thay phiên bản của bộ trước.

| Môi trường | Dùng cho | Cài gì | Nơi chạy |
|---|---|---|---|
| Colab (RPG) | Tạo các bộ semantic ID đã dùng để train (`src.tokenizer`, `src.behavior_ids`), train và chấm RPG bằng code gốc qua `scripts/run_rpg.py` và `adapters/` | PyTorch có sẵn trong runtime Colab, cộng dòng `pip install` ở [Chạy RPG bằng code gốc](#chạy-rpg-bằng-code-gốc-và-adapter) | Colab GPU T4 |
| Phân tích | Tiền xử lý, EDA, khai phá mẫu, phân cụm, đánh giá, đồ thị, baseline, hình và bảng; `scripts/run_all.sh`; CI | `requirements.txt` (Python 3.12 đã kiểm tra; CI cài tập con `requirements-ci.txt`) | Máy cá nhân, CPU |

Phiên bản thật lúc tạo semantic ID được ghi trong `reports/rq1/ID_MANIFEST.json` và `reports/behavior/ID_MANIFEST.json` (Python 3.13.18, NumPy 2.4.6, scikit-learn 1.6.1, FAISS 1.12.0), khác bản ghim trong `requirements.txt`. Tạo lại ID trên máy khác không cho đúng từng mã (OPQ nhạy với sai khác số học; chỉ cấu trúc láng giềng được giữ, xem `reports/rq1/id_check.json` và dòng 25/11 của `reports/decisions.md`), nên mọi phân tích dùng đúng file ID đã dùng để train; chặng `ids` của `scripts/run_all.sh` kiểm SHA-256 của file embedding và semantic ID đầu vào thay vì tạo lại. Hai môi trường nối với nhau qua file: semantic ID (`.npy`) qua `adapters.load_ids` thành file của code gốc; lần train ghi checkpoint và `results/<run_id>.json`; môi trường phân tích đọc lại kết quả. Các lượt chấm lại và xuất ranking từ checkpoint (`reports/rpg_ranking_exports.json`, `reports/rpg_graph_ablation.json`) chạy bằng code gốc trên GPU với PyTorch 2.8.0+cu129; mỗi file ghi lại phiên bản PyTorch và thiết bị.

Môi trường phân tích:

```bash
python -m venv venv
# Windows: venv/Scripts/activate      # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Chạy RPG bằng code gốc và adapter

Code gốc không nằm trong repo này. Clone đúng commit đã kiểm tra (trên Colab dùng `/content/RPG_KDD2025`, đường dẫn mặc định của `scripts/run_rpg.py`; ở chỗ khác đặt biến `RPG_KDD2025_DIR`):

```bash
git clone https://github.com/facebookresearch/RPG_KDD2025.git /content/RPG_KDD2025
git -C /content/RPG_KDD2025 checkout 7dcf95c
pip install faiss-cpu==1.12.0 sentence-transformers==5.1.0 accelerate==1.10.1 datasets==4.0.0 tiktoken==0.11.0
```

Cấu hình chính (`configs/rpg_main.yaml`; output vào `--root`, mặc định `/content/drive/MyDrive/rpg`):

```bash
python scripts/run_rpg.py --seed=42                 # run_id main_s42; lần đầu tải dữ liệu, encode và tạo semantic ID OPQ
```

Dùng semantic ID hoặc embedding do nhóm tạo (`adapters/load_ids.py`, không sửa code gốc). Mảng `.npy` theo quy ước hàng i ↔ `item_id` i + 1:

```bash
P=/content/drive/MyDrive/rpg/cache/AmazonReviews2014/Beauty/processed
python -m adapters.load_ids ids --processed-dir $P --npy pq.npy --name pq          # chế độ (b): semantic ID (N, 32), mã 0..255
python scripts/run_rpg.py --sent_emb_model=x/pq --seed=42                          # run_id pq_s42
python -m adapters.load_ids emb --processed-dir $P --npy behav.npy --name behav    # chế độ (a): embedding (N, dim)
python scripts/run_rpg.py --sent_emb_model=x/behav --seed=42                       # code gốc tự PCA 128 + OPQ; dim lấy từ behav.adapter.json
python scripts/run_rpg.py --checkpoint=<root>/ckpt/main_s42/<file>.pth            # chỉ chấm test, run_id main_s42_salvage
```

Mỗi lần chạy ghi `results/<run_id>.json` và một dòng `results/log.csv` dưới `--root`; script dừng trước khi train nếu `run_id` đã có kết quả. Kiểm tra adapter với hàm thật của code gốc: `RPG_KDD2025_DIR=/content/RPG_KDD2025 pytest tests/test_adapter.py`.

Để chấm checkpoint đã chọn và xuất top-10 theo từng user, dùng `--rankings-output` cùng `--checkpoint`. Xem [cách chuẩn bị cache và chấm ranking RPG](docs/evaluation.md#xuất-ranking-test-từ-checkpoint-rpg).

Xóa output notebook trước khi commit:

```bash
nbstripout --install
```

## Tạo semantic ID và nâng cấp chính (phần A)

Mọi lệnh chạy từ thư mục gốc repo; `P` là thư mục `processed` của code gốc (xem mục trên). `scripts/build_semantic_ids.py` chuyển tiếp tới hai module dưới đây.

RQ1 (`src/tokenizer.py`, kết quả ở `reports/rq1/`):

```bash
python -m src.tokenizer pq --processed-dir $P --out semantic_ids_pq.npy              # IVF1,PQ32x8 trên PCA 128 có whiten
python -m src.tokenizer rq --processed-dir $P --backend faiss --out semantic_ids_rq.npy
python -m src.tokenizer random --processed-dir $P --out semantic_ids_random.npy     # xáo từng cột mã OPQ giữa các item
python -m src.rq1_analysis all --help                                                # phân tích theo tầng, va chạm, hình 2D
```

Nâng cấp chính, ID lai `hyb` = 24 mã văn bản + 8 mã hành vi (`src/behavior_ids.py`, `configs/variants_behavior.yaml`, kết quả ở `reports/behavior/`). Cần embedding đồng xuất hiện của C (`item_emb_cooc_svd.npy`, `item_emb_cooc_item2vec.npy`, nhánh `dm/group-rules-cooc-emb` @ `0f3d99e`; sha256 ghi trong `reports/behavior/ID_MANIFEST.json`):

```bash
# 1. Thử nhanh trên validation, chưa train: so b ∈ {8, 16} mã hành vi với PQ của RQ1 (proxy NDCG@10 ghép cặp theo user)
python -m src.behavior_ids trial --mode split --processed-dir $P --items items.jsonl \
    --cooc item2vec=item_emb_cooc_item2vec.npy svd=item_emb_cooc_svd.npy --behavior-codes 8 16 \
    --reference pq_rq1=semantic_ids_pq.npy --proxy-users 30000 --min-z 2 --out-dir out/behavior
# 2. Bộ ID được chọn là out/behavior/trial_ids/svd_b8.npy; ghi cho code gốc rồi train 3 seed
python -m adapters.load_ids ids --processed-dir $P --npy out/behavior/trial_ids/svd_b8.npy --name hyb   # -> hyb_OPQ32,IVF1,PQ32x8.sem_ids
python scripts/run_rpg.py --sent_emb_model=x/hyb --seed=42                                          # run_id hyb_s42 (tương tự 43, 44)
# 3. Thí nghiệm kiểm soát: xáo khối 8 mã hành vi giữa các item, giữ 24 mã văn bản
python -m src.behavior_ids control --ids semantic_ids_hyb.npy --behavior-codes 8 --seed 42 \
    --out semantic_ids_hybshuf.npy --processed-dir $P --reference pq_rq1=semantic_ids_pq.npy
python -m adapters.load_ids ids --processed-dir $P --npy semantic_ids_hybshuf.npy --name hybshuf
python scripts/run_rpg.py --sent_emb_model=x/hybshuf --seed=42                                      # run_id hybshuf_s42
#    Control thứ hai: bỏ hẳn 8 mã hành vi, chỉ giữ 24 mã văn bản (= 24 mã đầu của PQ), train với 24 vị trí mã
python -m src.behavior_ids control --mode drop --ids semantic_ids_hyb.npy --behavior-codes 8 \
    --out semantic_ids_text24.npy --processed-dir $P --reference pq_rq1=semantic_ids_pq.npy
python -m adapters.load_ids ids --processed-dir $P --npy semantic_ids_text24.npy --name text24 --n-codebook 24  # -> text24_OPQ24,IVF1,PQ24x8.sem_ids
python scripts/run_rpg.py --sent_emb_model=x/text24 --n_codebook=24 --seed=42                     # run_id text24_s42
# 4. So các biến thể trên bảng run (Welch trên 3 seed chỉ để tham khảo)
python -m src.behavior_ids compare --variant hyb --baseline pq opq hybshuf text24 --out reports/behavior/hyb_vs_baselines.csv
```

Nhóm chạy các bước này trên Colab bằng notebook v9.5 (thử nhanh, chốt `hyb`), v9.2 (train), v9.6 (kiểm soát `hybshuf`) và v9.7 (kiểm soát `text24`). Các notebook này không nằm trong repo; các lệnh trên là phần tương đương của chúng, chạy theo thứ tự 1 → 4. Cả bốn bước chạy ở môi trường Colab (xem [Thiết lập môi trường](#thiết-lập-môi-trường)).

## Tải dữ liệu Beauty 2014 (phần B)

Script tải dữ liệu chỉ dùng thư viện chuẩn Python, chạy được trước khi cài các thư viện mô hình:

```bash
python scripts/download_data.py
python scripts/download_data.py --verify-only
```

Hai file được lưu nguyên dạng nén trong `data/raw/` (đã gitignore):

| File | Dung lượng nén | Số bản ghi gốc |
|---|---:|---:|
| `reviews_Beauty_5.json.gz` | 44.819.276 byte | 198.502 review |
| `meta_Beauty.json.gz` | 99.156.148 byte | 259.204 sản phẩm |

Nguồn là [Amazon Reviews 2014 của McAuley Lab](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/index_2014.html),
qua cùng URL Stanford mà [loader RPG gốc](https://github.com/facebookresearch/RPG_KDD2025/blob/main/genrec/datasets/AmazonReviews2014/dataset.py) sử dụng.
Đây là Beauty 2014, không phải All Beauty 2018/2023. Đã kiểm tra file reviews:
22.363 user, 12.101 item, 198.502 tương tác; mỗi user và item đều có ít nhất 5 tương tác.
Mốc 176.139 trong kế hoạch bằng 198.502 trừ 22.363 (bỏ một tương tác mỗi user).
Nếu giữ riêng cả validation và test theo kế hoạch, phần train đầy đủ còn 153.776 tương tác
trước khi giới hạn độ dài đầu vào. Cần ghi rõ phạm vi đếm khi đối chiếu Table 1;
không lọc thêm dữ liệu chỉ để ép số tương tác thô về 176.139.

Script kiểm tra kích thước, SHA-256, giải nén toàn bộ để kiểm tra CRC gzip và đếm bản ghi.
File đang tải có đuôi `.part`, chỉ đổi sang tên chính thức sau khi kiểm tra thành công;
file đã có được kiểm tra lại trước khi bỏ qua tải. Nếu file đã có bị lỗi, script dừng để người dùng kiểm tra.
Lỗi mạng/I/O được thử lại tối đa 3 lần; sai checksum, kích thước hoặc số bản ghi thì dừng ngay.
`--verify-only` kiểm tra cục bộ, không cần mạng.

Tham chiếu SHA-256 nằm trong `configs/data_sources.json`, được nhóm ghi nhận từ lần tải HTTPS đầu tiên,
không phải checksum do nhà phát hành công bố. Cờ `--record-checksums` chỉ dùng để ghi các checksum còn thiếu
khi thiết lập manifest lần đầu; không thay thế checksum đã ghi. Có thể đổi thư mục lưu bằng `--output-dir`.

## Tiền xử lý và bộ chia dùng chung (phần B)

```powershell
.\.venv\Scripts\python.exe -m src.preprocessing
.\.venv\Scripts\python.exe -m src.preprocessing --verify-only
```

Có thể dùng `python -m src.preprocessing` khi đang kích hoạt môi trường ảo.
Pipeline lọc 5-core đến hội tụ, sắp timestamp ổn định, ánh xạ ID và tách train/validation/test.
Train đầy đủ được giữ cho khai phá mẫu; lịch sử đầu vào đánh giá lấy tối đa 50 item cuối.
Metadata được xuất theo cùng mapping item, chưa ghép văn bản hay encode.

- `data/processed/`: mapping, bảng tương tác, chuỗi train, validation/test, metadata và thống kê (gitignore).
- `data/splits/leave_last_out.csv`: chỉ số chia theo tương tác dùng chung (commit).
- `data/splits/manifest.json`: nguồn dữ liệu, cấu hình và checksum các đầu ra (commit).

Quy ước từng file, cách đọc bộ chia và đầu vào cho A/B/C: [docs/data_contract.md](docs/data_contract.md).
`scripts/run_all.sh` chạy lại pipeline theo chặng: `data` (tải, tiền xử lý, EDA), `rq2` (khai phá mẫu, AR-Rec, embedding đồng xuất hiện), `ids` (phân cụm và đối chiếu luật ↔ token, cần gói ID của A trong `data/processed/`), `tables` (tạo lại bảng so sánh biến thể RPG từ kết quả đã commit và đối chiếu với bản trong repo), và `gpu` (chỉ in các bước cần GPU, chạy ở đâu). `bash scripts/run_all.sh --help` liệt kê tùy chọn; `--dry-run` chỉ in lệnh, `--skip-slow` bỏ hai bước chậm nhất (embedding đồng xuất hiện, quét AR-Rec). Trên Windows chạy bằng Git Bash.

## EDA tuần 1 của B

```powershell
.\venv\Scripts\python.exe -m src.eda
.\venv\Scripts\python.exe -m pytest -q
```

Môi trường EDA đã kiểm tra với Python 3.12; dùng các bản numpy/pandas/matplotlib/ipykernel đã pin trong `requirements.txt`.
Mở [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb), chọn kernel từ `venv` và Run All.
Notebook dùng chung `src/eda.py` với CLI; output được giữ trống khi commit.

- [Báo cáo EDA tuần 1](reports/data_quality.md): độ dài chuỗi, long-tail, độ thưa, thống kê thiếu metadata và ví dụ mô tả; hai hình trong `reports/figures/`, số liệu trong `reports/eda_summary.json`.

## Khai phá luật kết hợp (phần C)

```powershell
.\venv\Scripts\python.exe -m src.patterns --min-support 0.002   # FP-Growth một mức, in số tập phổ biến
.\venv\Scripts\python.exe -m src.patterns rules                 # quét 0,0005 / 0,001 / 0,002, sinh luật
```

Lệnh `rules` đọc phần train trong `data/processed/interactions.csv` theo `data/splits/leave_last_out.csv`,
chạy FP-Growth (mlxtend) với tập phổ biến và luật giới hạn |X ∪ Y| ≤ 4, `min_confidence` 0,1.
Kết quả: [reports/fpgrowth_sweep.json](reports/fpgrowth_sweep.json) (số tập phổ biến, số luật, thời gian)
và [reports/fpgrowth_top_rules.md](reports/fpgrowth_top_rules.md) (20 luật lift cao nhất mỗi mức, kèm tên sản phẩm).
Chạy cả ba mức cần vài trăm MB RAM trống cho 656.681 luật ở mức 0,0005.

Mẫu tuần tự (PrefixSpan) trên chuỗi train có thứ tự, so với tập phổ biến không thứ tự cùng ngưỡng đếm:

```powershell
.\venv\Scripts\python.exe -m src.patterns prefixspan            # 0,0005 / 0,001 / 0,002, độ dài mẫu ≤ 3
```

Cần thư viện `prefixspan` (có trong `requirements.txt`) và `data/processed/id_mapping.json`. Chạy khoảng 30 giây. Kết quả: [reports/prefixspan_patterns.md](reports/prefixspan_patterns.md) (số mẫu, so sánh cặp có/không thứ tự, độ nhạy với thứ tự các item trùng ngày, hạn chế) và [reports/prefixspan_sweep.json](reports/prefixspan_sweep.json). Thứ tự các item trùng timestamp theo số dòng gốc (thực tế là thứ tự ASIN), nên báo cáo có thêm biến thể thứ tự chặt.

AR-Rec (recommender từ luật kết hợp) và quét tham số. Lệnh đầu dùng mặc định `--max-len 4` và `--min-confidence 0.1`, không phải cấu hình được chọn (`--max-len 2 --min-support 0.0001 --min-confidence 0.05`). Lệnh quét mặc định ghi đè `reports/ar_rec_sweep.json` và `reports/ar_rec_sweep.md`; thêm `--output` và `--markdown` để ghi nơi khác.

```powershell
.\venv\Scripts\python.exe -m src.ar_rec --split validation --min-support 0.001 --output-dir experiments/ar_rec_val
.\venv\Scripts\python.exe -m src.ar_rec_sweep --rankings-output experiments/ar_rec_val_selected/rankings.jsonl
```

`src.ar_rec_sweep` quét `max_len` × `min_support` × `min_confidence` trên validation (105 cấu hình, khoảng 17 phút) và chọn theo NDCG@10 không lọc item đã xem. Kết quả: [reports/ar_rec_sweep.md](reports/ar_rec_sweep.md) (bảng và cấu hình được chọn), [reports/ar_rec_sweep.json](reports/ar_rec_sweep.json) (từng cấu hình) và [reports/ar_rec_sparsity.md](reports/ar_rec_sparsity.md) (phân tích độ thưa của luật). Test chưa được chạy cho cấu hình đã chọn.

## So sánh phân cụm trên embedding (phần C)

```bash
python -m src.clustering_compare
```

Đầu vào: `data/processed/item_embeddings.npy` (12.101 × 768, float32, chuẩn L2; hàng j ứng với `item_id` j + 1), không commit (`*.npy` bị `.gitignore`). Nguồn: gói chia sẻ của nhóm A (`share-20261125T050341Z-1-001.zip`, file `item_emb_sentence_t5.npy`; code gốc `RPG_KDD2025` commit `7dcf95c`, `sentence-t5-base`, PCA 128 có whiten rồi OPQ 32×8 của FAISS cho các file semantic ID). Chép file trong gói vào `data/processed/` và đối chiếu SHA-256 (cũng ghi trong báo cáo):

| File trong gói | Chép thành | SHA-256 |
|---|---|---|
| `item_emb_sentence_t5.npy` | `item_embeddings.npy` | `a2b542bdf8f34b1f6c81695b5cff7f3c3b98d75d06bab51721bd10b54628a836` |
| `semantic_ids_opq.npy` | `semantic_ids.npy` | `e7b2c233ff44b652e735bde04e5f844ab301bb2a6e8fa2f873ef1f11acfc503b` |
| `semantic_ids_pq.npy` | `semantic_ids_pq.npy` | `1041c36d498ce30a750c9d46ca48d7c3f1acaeea6b229183f3450eab8c2e6d90` |
| `semantic_ids_random.npy` | `semantic_ids_random.npy` | `b8e8eab7b77d716c4b06354a675824692ec45e60fe92b162c71bfbda72faa8ab` |

Repo chưa có script tạo lại các file này (`scripts/build_semantic_ids.py` mới là khung rỗng) và chưa có liên kết tải cố định; cần nhận gói từ nhóm A. Lệnh so sánh Ward, k-means (mẫu 5.000 item, k = 64/256/1024) và DBSCAN cosine (toàn bộ item, MinPts 5/10/20, eps theo điểm gãy và phân vị của đường k-distance, PCA 50 và 20 chiều). Cấu hình có eps xấp xỉ 0 (từ MinPts item trùng embedding) hoặc đường k-distance phẳng bị bỏ qua riêng và ghi lý do, các cấu hình còn lại vẫn chạy. Khi `data/processed/semantic_ids.npy` tồn tại (hoặc truyền `--semantic-ids`), mỗi dòng thêm ARI với token đầu và số token chung của cặp cùng cụm / khác cụm / mọi cặp, kèm hình PCA 2 chiều tô theo cụm k-means và token đầu; k-means chạy thêm trên 768 chiều (bỏ bằng `--no-full-dim`; chiếm phần lớn thời gian chạy, khoảng 7 phút trên CPU). Kết quả: [reports/clustering_hier_dbscan.md](reports/clustering_hier_dbscan.md), [reports/clustering_hier_dbscan.json](reports/clustering_hier_dbscan.json), [reports/figures/dbscan_kdistance.png](reports/figures/dbscan_kdistance.png), [reports/figures/embedding_map_clusters_tokens.png](reports/figures/embedding_map_clusters_tokens.png).

## Luật cấp nhóm và embedding đồng xuất hiện (phần C)

```bash
python -m src.group_rules      # luật kết hợp cấp brand và danh mục so với cấp item (khoảng 1 phút)
python -m src.cooccurrence     # item2vec và SVD (PPMI) từ phần train (khoảng 8 phút, chủ yếu item2vec 100 epoch)
```

**Luật cấp nhóm** (`src/group_rules.py`). Item được gộp lên brand hoặc danh mục độ sâu 2, 3, 4 (tiền tố của đường dẫn `categories`), rồi chạy FP-Growth trên giao dịch train. Đo coverage và hit rate trên lịch sử validation, kèm Popularity chọn cùng số nhóm cho mỗi user. Kết quả: [reports/group_rules.md](reports/group_rules.md), [reports/group_rules.json](reports/group_rules.json). Đầu vào: `data/processed/{interactions.csv,items.jsonl,validation.jsonl}` và `data/splits/leave_last_out.csv`.

**Embedding đồng xuất hiện** (`src/cooccurrence.py`). Ghi hai file vào `data/processed/` (không commit): `item_emb_cooc_item2vec.npy` và `item_emb_cooc_svd.npy`, mỗi file là ma trận 12.101 × 128 float32, hàng j ứng với `item_id` j + 1, mỗi hàng chuẩn hóa L2. Item không có vector là hàng toàn 0 (33 item không xuất hiện trong train, ở cả hai file). Báo cáo, SHA-256 hai file và phép thử tín hiệu trên validation: [reports/cooccurrence_embeddings.md](reports/cooccurrence_embeddings.md). Số epoch của item2vec (100) được chọn trên validation trong {5, 20, 50, 100}. Việc ghép với embedding văn bản theo α thuộc phía A; hai file nạp được qua chế độ (a) của adapter:

```bash
python -m adapters.load_ids emb --processed-dir <processed> --npy data/processed/item_emb_cooc_svd.npy --name cooc_svd
```

Phụ thuộc: `gensim==4.3.3` (đã ghim trong `requirements.txt`). Tái lập: item2vec cho cùng kết quả theo seed với `workers = 1` (đã kiểm giữa các giá trị `PYTHONHASHSEED`); SHA-256 của file SVD chỉ khớp khi cùng số luồng BLAS, khác số luồng làm các phần tử lệch cỡ 1e-11.

## Phân tích đồ thị giải mã RPG (phần B)

`src.graph` dựng lại đồ thị OPQ trên CPU. Lấy checkpoint `main_s42` và file OPQ `.sem_ids` từ gói RPG trên Drive của A. Module đối chiếu ASIN với catalog và kiểm tra bộ chia trước khi chạy. Cấu hình Beauty dùng 200 ứng viên mỗi item. [Cấu hình nhóm](configs/rpg_main.yaml#L29) · [Lệnh Beauty của RPG](https://github.com/facebookresearch/RPG_KDD2025/blob/7dcf95ce9e08601810efdd1c850ed6dada5f97c2/README.md)

```bash
python -m src.graph \
  --checkpoint "experiments/graph_hubness/main_s42-run_rpg.py-Nov-14-2026_16-24-f3eab8.pth" \
  --semantic-ids "experiments/graph_hubness/sentence-t5-base_OPQ32,IVF1,PQ32x8.sem_ids" \
  --output reports/graph_hubness.json \
  --figure reports/figures/graph_hubness.png \
  --adjacency-output experiments/graph_hubness/adjacency.npy
```

`src.graph` sinh `experiments/graph_hubness/adjacency.npy` qua `--adjacency-output`. Hàng `i` ứng với `item_id = i + 1`, giá trị là `item_id` theo `id_mapping.json`: mã được xếp theo thứ tự `items.jsonl` của nhóm, và phép đối chiếu với mã gốc không kiểm việc ánh xạ sang ID nội bộ của RPG. Báo cáo có lệnh kiểm tra adjacency với mã gốc, tái tạo hai đồ thị đối chứng và chạy Louvain qua mười seed. [Báo cáo RQ3](reports/graph_hubness.md) · [Mã dựng đồ thị của RPG](https://github.com/facebookresearch/RPG_KDD2025/blob/7dcf95ce9e08601810efdd1c850ed6dada5f97c2/genrec/models/RPG/model.py#L144-L227)

## Đối chiếu luật và k-means với semantic ID (phần C)

```powershell
.\venv\Scripts\python.exe -m src.semantic_alignment
```

Điều kiện đầu vào (không commit `data/processed/*`): `data/processed/semantic_ids.npy` (12.101 × 32, giá trị 0–255) và
`data/processed/item_embeddings.npy` (12.101 × 768) do A tạo (nguồn gói chia sẻ và SHA-256 của từng file: bảng ở mục "So sánh phân cụm trên embedding" phía trên), hàng j ứng với `item_id` j + 1 (quy ước ở
[docs/data_contract.md](docs/data_contract.md) và [reports/decisions.md](reports/decisions.md), dòng 15/11); `interactions.csv`, `items.jsonl`
và `id_mapping.json` do pipeline dữ liệu tạo; `data/splits/leave_last_out.csv` có trong repo. Lệnh dừng nếu số hàng hai file `.npy` khác số item của
`id_mapping.json` hoặc `items.jsonl` không khớp mapping. File `.npy` không chứa asin nên thứ tự hàng không kiểm được từ nội dung. Truyền `--asin-sem-ids <file .sem_ids>` (định dạng `{asin: [32 mã]}` của cache code gốc RPG, ví dụ `sentence-t5-base_OPQ32,IVF1,PQ32x8.sem_ids`) để lệnh đối chiếu từng hàng
semantic ID theo `id_mapping.json` và dừng nếu lệch; embedding không có cách kiểm tương tự. Báo cáo ghi kết quả kiểm và SHA-256 của các file đầu vào (mục "Đầu vào"). Lệnh chỉ dùng phần train để sinh luật (luật một item ⇒ một item, ba mức `min_support`, `min_confidence` 0,1),
lấy 200 cặp có lift cao nhất, đếm số vị trí token trùng nhau của mỗi cặp rồi so với cặp ngẫu nhiên; đồng thời tính ARI giữa k-means (PCA 50 chiều, k = 256, seed 42–44)
và token OPQ. Với cặp cùng thương hiệu, đối chứng hoán vị chỉ dùng item đủ `min_count` và hoán vị trong từng (brand, nhóm tần suất train) để không nhầm tần suất với tín hiệu mua kèm. Kết quả: [reports/semantic_alignment.md](reports/semantic_alignment.md), [reports/semantic_alignment.json](reports/semantic_alignment.json).

## Hình cho mục RQ2 (phần C)

```powershell
.\venv\Scripts\python.exe -m src.rq2_figures
```

Vẽ `reports/figures/rq2_rules_vs_tokens.png` từ `reports/semantic_alignment.json` và `reports/figures/rq2_order_prediction.png` từ `reports/sequence_order.json` (cả hai file JSON do `src.semantic_alignment` và `src.sequence_order` sinh; không tính lại số liệu).

## Kiểm thử

```bash
pytest
```

## Quy ước làm việc

- Branch theo dạng `<role>/<task>`; không commit trực tiếp lên `main`; mọi thay đổi qua Pull Request, có ít nhất 1 approve và CI thành công.
- Commit message theo Conventional Commits (`feat:`, `fix:`, `exp:`, `docs:`).
- Tên file bằng tiếng Anh, không dấu, snake_case; nội dung báo cáo, comment và docstring bằng tiếng Việt.
- Seed cố định {42, 43, 44}; mọi thí nghiệm có file config riêng và một dòng trong `experiments/log.csv`.
- Không commit dữ liệu thô, embedding, checkpoint.

Chi tiết: mục 8 của [docs/project_plan.md](docs/project_plan.md).
