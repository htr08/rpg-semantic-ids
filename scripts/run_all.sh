#!/usr/bin/env bash
# Chạy lại pipeline của đồ án từ một bản clone sạch, theo từng chặng.
#
#   bash scripts/run_all.sh                 # chặng mặc định: data rq2 ids tables, rồi in kế hoạch GPU
#   bash scripts/run_all.sh data rq2        # chỉ các chặng được liệt kê
#   bash scripts/run_all.sh --dry-run       # chỉ in lệnh, không chạy
#   bash scripts/run_all.sh --skip-slow rq2 # bỏ hai bước chậm nhất (AR-Rec sweep, item2vec)
#   bash scripts/run_all.sh gpu             # chỉ in các bước cần GPU và chạy ở đâu
#
# Chặng     | Cần gì                                    | Thời gian (CPU) | Sinh ra
# data      | mạng (khoảng 150 MB)                      | vài phút        | data/raw, data/processed, reports/eda_summary.json
# baselines | chặng data, torch và RecBole              | vài phút        | Popularity, ItemKNN (không chạy mặc định)
# rq2       | chặng data                                | khoảng 35 phút  | khai phá mẫu, AR-Rec, embedding đồng xuất hiện
# ids       | chặng data và gói ID của A trong          | khoảng 15 phút  | so sánh phân cụm, đối chiếu luật ↔ token
#           | data/processed/ (README, mục phần C)      |                 |
# tables    | chỉ repo                                  | dưới 1 phút     | bảng so sánh biến thể RPG và hình RQ1 vào experiments/rerun/,
#           |                                           |                 | rồi so với bản đã commit (báo KHÁC nếu lệch quá sai số số thực)
# gpu       | không chạy gì, chỉ in kế hoạch            | –               | –
#
# Chặng data, rq2, ids ghi đè báo cáo trong reports/: nên chạy ở một bản clone riêng rồi xem `git diff`.
# Khi chạy lại, chỉ các trường đo thời gian (*_seconds) và chữ số cuối của số thực được phép khác.
#
# Trên Windows chạy bằng Git Bash. Đặt PYTHON=... nếu không dùng `python` trong PATH.
# Python in ra UTF-8 kể cả khi đầu ra đi qua pipe, tee hoặc file log (Windows mặc định cp1252).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"
export PYTHONIOENCODING=utf-8
DRY=0
SKIP_SLOW=0
STAGES=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --skip-slow) SKIP_SLOW=1 ;;
    -h|--help) sed -n '/^set -euo/q;2,$p' "$0"; exit 0 ;;
    data|baselines|rq2|ids|tables|gpu) STAGES+=("$arg") ;;
    *) echo "Không hiểu tham số: $arg (xem --help)" >&2; exit 2 ;;
  esac
done
[ ${#STAGES[@]} -eq 0 ] && STAGES=(data rq2 ids tables gpu)

PROC=data/processed
SKIPPED=()
MISMATCH=0

step() {  # step "mô tả" lệnh...
  local desc="$1"; shift
  echo
  echo "==> $desc"
  echo "    $*"
  [ "$DRY" -eq 1 ] && return 0
  local t0=$SECONDS
  "$@"
  echo "    xong sau $((SECONDS - t0)) giây"
}

slow() {  # hai bước chậm nhất (item2vec khoảng 8 phút, AR-Rec sweep khoảng 17 phút); bỏ qua khi có --skip-slow
  if [ "$SKIP_SLOW" -eq 1 ]; then
    SKIPPED+=("$1 (--skip-slow)")
    echo; echo "--  Bỏ qua (chậm): $1"
    return 0
  fi
  step "$@"
}

need() {  # need "chặng" file...: trả về 1 và ghi lý do nếu thiếu file
  local stage="$1"; shift
  local missing=()
  for f in "$@"; do [ -e "$f" ] || missing+=("$f"); done
  [ ${#missing[@]} -eq 0 ] && return 0
  if [ "$DRY" -eq 1 ]; then
    echo; echo "--  (dry-run) $stage cần: ${missing[*]}"
    return 0
  fi
  SKIPPED+=("$stage: thiếu ${missing[*]}")
  echo; echo "--  Bỏ qua $stage: thiếu ${missing[*]}"
  return 1
}

sha_ok() {  # sha_ok file sha256
  [ "$DRY" -eq 1 ] && return 0
  local got
  got=$("$PY" -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$1")
  if [ "$got" != "$2" ]; then
    echo "    SHA-256 của $1 không khớp README ($got)" >&2
    return 1
  fi
  echo "    SHA-256 khớp: $1"
}

stage_data() {
  step "Tải Beauty 2014 và kiểm tra checksum" "$PY" scripts/download_data.py
  step "Tiền xử lý: 5-core, ánh xạ ID, chia leave-last-out" "$PY" -m src.preprocessing
  step "EDA: reports/eda_summary.json, reports/data_quality.md" "$PY" -m src.eda
}

stage_baselines() {
  need baselines "$PROC/interactions.csv" || return 0
  step "Popularity và ItemKNN bằng RecBole, chấm bằng bộ chấm chung" \
    "$PY" -m scripts.run_baselines --models Pop ItemKNN --splits validation test \
    --output-dir experiments/baselines_no_seen_pinned
}

stage_rq2() {
  need rq2 "$PROC/interactions.csv" "$PROC/items.jsonl" "$PROC/id_mapping.json" || return 0
  step "FP-Growth và luật kết hợp ở 3 mức min_support" "$PY" -m src.patterns rules
  step "PrefixSpan, mẫu tuần tự" "$PY" -m src.patterns prefixspan
  step "Thứ tự mua" "$PY" -m src.sequence_order
  step "Luật cấp thương hiệu và danh mục" "$PY" -m src.group_rules
  slow "Embedding đồng xuất hiện item2vec và SVD (khoảng 8 phút)" "$PY" -m src.cooccurrence
  slow "AR-Rec: quét 105 cấu hình trên validation (khoảng 17 phút)" \
    "$PY" -m src.ar_rec_sweep --rankings-output experiments/ar_rec_val_selected/rankings.jsonl
  step "AR-Rec so với ItemKNN" "$PY" -m src.arrec_vs_itemknn
}

stage_ids() {
  # Gói chia sẻ của A (README, mục "So sánh phân cụm trên embedding"): chép vào data/processed/ trước.
  need ids "$PROC/item_embeddings.npy" "$PROC/semantic_ids.npy" "$PROC/interactions.csv" || return 0
  sha_ok "$PROC/item_embeddings.npy" a2b542bdf8f34b1f6c81695b5cff7f3c3b98d75d06bab51721bd10b54628a836
  sha_ok "$PROC/semantic_ids.npy" e7b2c233ff44b652e735bde04e5f844ab301bb2a6e8fa2f873ef1f11acfc503b
  step "So sánh k-means, Ward, DBSCAN trên embedding văn bản (khoảng 7 phút)" "$PY" -m src.clustering_compare
  step "Đối chiếu luật mua kèm và k-means với token OPQ" "$PY" -m src.semantic_alignment
  if [ "$DRY" -eq 1 ] || [ -e "$PROC/item_emb_cooc_svd.npy" ]; then
    step "Láng giềng embedding đồng xuất hiện so với luật" "$PY" -m src.cooc_neighbors
  else
    SKIPPED+=("cooc_neighbors: chạy chặng rq2 trước (cần $PROC/item_emb_cooc_*.npy)")
  fi
  step "Hình RQ2" "$PY" -m src.rq2_figures
  if [ "$DRY" -eq 1 ] || { [ -e "$PROC/semantic_ids_pq.npy" ] && [ -e "$PROC/semantic_ids_hyb.npy" ]; }; then
    step "Độ khớp luật ↔ token của ID lai so với OPQ và PQ" "$PY" -m src.hybrid_alignment \
      --pq "$PROC/semantic_ids_pq.npy" --hyb "$PROC/semantic_ids_hyb.npy"
  else
    SKIPPED+=("hybrid_alignment: cần $PROC/semantic_ids_pq.npy và semantic_ids_hyb.npy (Drive rpg/share/ của A)")
  fi
}

stage_tables() {
  # Ghi vào experiments/rerun/ để không đè file đã commit, rồi so nội dung với bản trong repo.
  local out=experiments/rerun
  step "Hình và bảng độ đo cụm ↔ NDCG@10 (RQ1)" \
    "$PY" -m src.rq1_analysis scatter --out-dir "$out/rq1"
  step "Bảng so sánh hyb với PQ, OPQ, hybshuf, text24 (Welch, tham khảo)" \
    "$PY" -m src.behavior_ids compare --variant hyb --baseline pq opq hybshuf text24 \
    --out "$out/hyb_vs_baselines.csv"
  [ "$DRY" -eq 1 ] && return 0
  echo
  echo "==> Đối chiếu bảng vừa tạo với bản đã commit"
  "$PY" - "$out/rq1/rq1_scatter_table.csv" reports/rq1/analysis/rq1_scatter_table.csv \
          "$out/hyb_vs_baselines.csv" reports/behavior/hyb_vs_baselines.csv <<'PYEOF' || MISMATCH=1
import csv, math, sys

sys.stdout.reconfigure(encoding="utf-8")

def same(x, y):
    if x == y:
        return True
    try:
        a, b = float(x), float(y)
    except ValueError:
        return False
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)  # sai số dấu phẩy động giữa các máy

bad = 0
for new, old in zip(sys.argv[1::2], sys.argv[2::2]):
    a = list(csv.reader(open(new, encoding="utf-8", newline="")))
    b = list(csv.reader(open(old, encoding="utf-8", newline="")))
    ok = len(a) == len(b) and all(len(r) == len(t) and all(same(x, y) for x, y in zip(r, t)) for r, t in zip(a, b))
    bad += not ok
    print(f"    {'trùng' if ok else 'KHÁC'}: {new} so với {old}")
sys.exit(1 if bad else 0)
PYEOF
}

stage_gpu() {
  cat <<'EOF'

Các bước cần GPU hoặc file chỉ có trên Drive; script không chạy các bước này.

Bước                                    | Chạy ở đâu                          | Thời gian           | Lệnh, hướng dẫn
RPG code gốc (ID OPQ), seed 42–44       | Colab T4, code gốc @ 7dcf95c        | 1,2–1,6 giờ/seed    | python scripts/run_rpg.py --seed=42 (README, "Chạy RPG bằng code gốc")
Tạo ID PQ, RQ, ngẫu nhiên               | Colab, CPU đủ; cần cache code gốc   | vài phút            | python -m src.tokenizer pq|rq|random ... (README, phần A)
RPG với ID PQ, RQ, ngẫu nhiên           | Colab T4 hoặc Kaggle                | 1,1–1,9 giờ/seed    | python -m adapters.load_ids ids ...; python scripts/run_rpg.py --sent_emb_model=x/<tên> --seed=<s>
ID lai hyb: thử trên validation, chốt   | CPU; cần embedding đồng xuất hiện   | vài phút            | python -m src.behavior_ids trial --mode split ... (README, phần A)
RPG với hyb, hybshuf, text24            | Colab T4                            | 0,9–1,6 giờ/seed    | README, phần A; text24 thêm --n_codebook=24
SASRec-BCE theo S³-Rec                  | Kaggle GPU                          | 0,2–0,4 giờ/seed | python -m scripts.reproduce_sasrec_paper (docs/evaluation.md)
Xuất ranking từ checkpoint RPG          | GPU bất kỳ (B dùng RTX 4060)        | vài phút/lượt       | python scripts/run_rpg.py --checkpoint=... --rankings-output ... (docs/evaluation.md)
Đồ thị giải mã, hubness (RQ3)           | CPU; cần checkpoint main_s42        | vài phút            | python -m src.graph ... (README, phần B)
Ablation đồ thị, giảm hub (RQ3)         | GPU; cần checkpoint main_s42        | khoảng 0,1 giờ      | python -m scripts.run_graph_ablation ... (reports/rpg_graph_ablation.md)
Coverage, long-tail, cold-start (RQ4)   | CPU; cần ranking đã xuất            | vài phút            | python -m scripts.analyze_rq4 ... (reports/rq4_analysis.md)

Checkpoint, file ID dùng để train và kết quả từng lần chạy nằm trên Drive MyDrive/rpg/ (ckpt/, share/, results/).
Số liệu cuối đã chép vào experiments/log.csv, reports/rq1/rq1_runs.csv và reports/behavior/run_results/.
Giờ GPU đã dùng: configs/gpu_budget.md.
EOF
}

for s in "${STAGES[@]}"; do
  echo
  echo "############ Chặng: $s"
  "stage_$s"
done

echo
if [ ${#SKIPPED[@]} -gt 0 ]; then
  echo "Đã bỏ qua:"
  for x in "${SKIPPED[@]}"; do echo "  - $x"; done
else
  echo "Không bỏ qua bước nào."
fi
if [ "$MISMATCH" -eq 1 ]; then
  echo "CÓ BẢNG TẠO LẠI KHÁC BẢN ĐÃ COMMIT (xem dòng KHÁC ở chặng tables)."
  exit 1
fi
