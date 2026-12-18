#!/usr/bin/env bash
# Chạy theo giai đoạn. Dùng: bash scripts/run_experiments.sh <giai_đoạn> [EXPS...]
#   data       chuẩn bị dữ liệu, EDA, chia Kvasir, chuỗi ClinicDB, hiệu chỉnh tau, cụm tập ngoài
#   lrsearch   tìm tốc độ học (seed 42) cho EXPS (mặc định E1..E8), rồi chạy src.select_lr nếu đủ
#   main       huấn luyện chính EXPS x seeds
#   extra      seed bổ sung đã khai báo trước cho E3, E5 (chỉ khi đủ GPU)
#   e9         E9: tạo phần, huấn luyện 2 sơ đồ x 5 phần, tổng hợp
#   eval_val   đánh giá kvasir_val cho mọi lần chạy đã xong
#   stats_val  thống kê trên kvasir_val
#   test       ĐÁNH GIÁ TẬP KIỂM TRA, ĐÚNG MỘT LẦN, sau họp chốt
#   stats_test thống kê cuối RQ1-RQ3 (+ phân tích độ nhạy cụm)
#   analysis   phân tích màu, phản thực tế, ảnh lỗi
# Thêm RESUME=1 để chạy tiếp sau khi phiên bị ngắt.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
cd "${POLYP_WORKDIR:-$REPO}"   # mọi đường dẫn runs/, splits/ tính từ thư mục làm việc
STAGE=${1:?"thiếu giai đoạn"}; shift || true
EXPS=${*:-"E1 E2 E3 E4 E5 E6 E7 E8"}
PY=${PY:-python}
RES=""; [[ "${RESUME:-0}" == "1" ]] && RES="--resume"
cfg() { $PY -c "from src.utils import base_cfg; import json; print(json.dumps(base_cfg()$1))" | tr -d '[],"'; }
SEEDS=$(cfg '["seeds"]')
LRS=$(cfg '["lr_grid"]')
FOLDS=$($PY -c "from src.utils import base_cfg; print(base_cfg()['e9']['folds'])")
EXTERNAL="clinicdb colondb etis"
has_negatives() { $PY -c "from src.utils import load_index; import sys; sys.exit(0 if (load_index().dataset=='negatives').any() else 1)"; }

case "$STAGE" in
  data)
    $PY -m src.prepare_data
    $PY -m src.eda
    $PY -m src.split_kvasir
    $PY -m src.clinicdb_sequences
    $PY -m src.clinicdb_sequences --calibrate
    echo ">> Ghi best_tau (reports/cluster_calibration.json) vào hashing.tau nếu khác, rồi chạy lại split_kvasir."
    $PY -m src.build_clusters
    $PY -m src.build_clusters --sensitivity
    ;;
  lrsearch)
    for e in $EXPS; do for lr in $LRS; do
      d="runs/lrsearch/$e/lr$($PY -c "print(f'{float(\"$lr\"):g}')")"
      [[ -f "$d/summary.json" && -z "$RES" ]] && { echo "bỏ qua $d"; continue; }
      $PY -m src.train --exp "$e" --mode lrsearch --lr "$lr" $RES
    done; done
    $PY -m src.select_lr
    ;;
  main)
    for e in $EXPS; do for s in $SEEDS; do
      [[ -f "runs/$e/seed$s/summary.json" && -z "$RES" ]] && { echo "bỏ qua $e seed$s"; continue; }
      $PY -m src.train --exp "$e" --seed "$s" $RES
    done; done
    ;;
  extra)
    for e in E3 E5; do for s in $($PY -c "from src.utils import base_cfg; print(*base_cfg()['extra_seeds'].get('$e', []))"); do
      [[ -f "runs/$e/seed$s/summary.json" && -z "$RES" ]] && continue
      $PY -m src.train --exp "$e" --seed "$s" $RES
    done; done
    ;;
  e9)
    [[ -f splits/e9_folds.csv ]] || $PY -m src.e9_leakage folds
    for sch in sequence random; do for f in $(seq 0 $((FOLDS-1))); do
      [[ -f "runs/E9/$sch/fold$f/summary.json" && -z "$RES" ]] && continue
      $PY -m src.train --exp E9 --mode e9 --scheme "$sch" --fold "$f" $RES
    done; done
    $PY -m src.e9_leakage summary
    ;;
  eval_val)
    for d in runs/E[1-8]/seed*; do
      [[ -f "$d/best.pt" && ! -f "$d/eval_kvasir_val.csv" ]] || continue
      e=$(basename "$(dirname "$d")"); s=${d##*seed}
      $PY -m src.evaluate --exp "$e" --seed "$s" --sets kvasir_val
    done
    ;;
  stats_val)
    $PY -m src.stats planned --sets kvasir_val
    $PY -m src.stats table --sets kvasir_val
    ;;
  test)
    echo "ĐÁNH GIÁ TẬP KIỂM TRA - chỉ chạy một lần, sau họp chốt cấu hình theo giao thức đã khai báo."
    ok="${CONFIRM_TEST:-}"
    [[ "$ok" == "XAC NHAN" ]] || read -r -p "Gõ XAC NHAN để tiếp tục: " ok
    [[ "$ok" == "XAC NHAN" ]] || exit 1
    SETS="kvasir_test $EXTERNAL"; has_negatives && SETS="$SETS negatives"
    for d in runs/E[1-8]/seed*; do
      [[ -f "$d/best.pt" ]] || continue
      e=$(basename "$(dirname "$d")"); s=${d##*seed}
      $PY -m src.evaluate --exp "$e" --seed "$s" --sets $SETS --confirm_test --skip_done
    done
    ;;
  stats_test)
    $PY -m src.stats planned --sets kvasir_test $EXTERNAL
    $PY -m src.stats planned --sets kvasir_test $EXTERNAL --suffix _sens
    TS="kvasir_test $EXTERNAL"; has_negatives && TS="$TS negatives"
    $PY -m src.stats table --sets $TS
    $PY -m src.stats rq3
    ;;
  analysis)
    $PY -m src.analysis.color_analysis
    $PY -m src.analysis.color_counterfactual --exp E3
    $PY -m src.analysis.error_overlay --exp E3 --seed 42
    ;;
  *) echo "Giai đoạn không hợp lệ: $STAGE"; exit 1;;
esac
