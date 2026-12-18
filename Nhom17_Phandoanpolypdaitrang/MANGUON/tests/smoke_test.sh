#!/usr/bin/env bash
# Kiểm thử nhanh toàn bộ quy trình trên dữ liệu giả, CPU, vài phút.
# Chạy trong thư mục tạm riêng nên KHÔNG làm bẩn data/, runs/, splits/ của dự án.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TMP="${SMOKE_DIR:-$(mktemp -d)}"
export POLYP_WORKDIR="$TMP" POLYP_DATASETS="$REPO/configs/datasets.yaml" POLYP_OVERRIDES="$REPO/tests/smoke_overrides.yaml" POLYP_NO_PRETRAINED=1
export PYTHONPATH="$REPO" CONFIRM_TEST="XAC NHAN" NO_ALBUMENTATIONS_UPDATE=1 PYTHONWARNINGS=ignore
RUN="bash $REPO/scripts/run_experiments.sh"
step() { echo; echo "=== $* ==="; }

step "1/11 Kiểm tra độ đo và thống kê"
python -m src.metrics
python -m tests.test_stats
step "2/11 Sinh dữ liệu giả"
python "$REPO/tests/make_fake_data.py"
step "3/11 Chuẩn bị dữ liệu, chia tập, cụm"
$RUN data
python -m src.clinicdb_sequences --suggest
step "4/11 Tìm tốc độ học"
$RUN lrsearch
step "5/11 Huấn luyện chính"
$RUN main
step "6/11 Ngắt giữa chừng rồi chạy tiếp bằng --resume"
python -m src.train --exp E1 --seed 77 --lr 2e-4 --stop_after 1
[[ -f "$TMP/runs/E1/seed77/last.pt" && ! -f "$TMP/runs/E1/seed77/summary.json" ]]
python -m src.train --exp E1 --seed 77 --lr 2e-4 --resume | grep -q "Tiếp tục từ epoch 1"
[[ -f "$TMP/runs/E1/seed77/summary.json" && ! -f "$TMP/runs/E1/seed77/last.pt" ]]
rm -rf "$TMP/runs/E1/seed77"
echo "--resume hoạt động đúng"
step "7/11 E9"
$RUN e9
step "8/11 Đánh giá và thống kê trên kvasir_val"
$RUN eval_val
$RUN stats_val
step "9/11 Khóa tập kiểm tra"
if python -m src.evaluate --exp E3 --seed 42 --sets clinicdb 2>/dev/null; then
  echo "LỖI: đánh giá tập kiểm tra mà không có --confirm_test"; exit 1; fi
$RUN test
if python -m src.evaluate --exp E3 --seed 42 --sets clinicdb --confirm_test 2>/dev/null; then
  echo "LỖI: cho phép đánh giá tập kiểm tra lần hai"; exit 1; fi
echo "Khóa tập kiểm tra hoạt động đúng"
step "10/11 Thống kê cuối"
$RUN stats_test
step "11/11 Phân tích"
$RUN analysis

for f in data/index.csv splits/kvasir_split.csv splits/clusters_clinicdb.csv splits/clusters_colondb.csv \
         configs/lr_selected.json reports/stats/planned_kvasir_val.csv \
         reports/stats/planned_kvasir_test_clinicdb_colondb_etis.csv reports/stats/rq3_domain_gap.csv \
         reports/e9_leakage_summary.json reports/color/regression.csv reports/color/counterfactual.csv \
         reports/errors/gan_nhan_nguyen_nhan_loi.csv runs/TEST_EVALUATED.txt; do
  [[ -s "$TMP/$f" ]] || { echo "LỖI: thiếu $f"; exit 1; }
done
n=$(ls -d "$TMP"/runs/E[1-8]/seed*/ | wc -l)
[[ "$n" -eq 16 ]] || { echo "LỖI: có $n thư mục chạy, cần 16"; exit 1; }
echo
echo "KIỂM THỬ NHANH: ĐẠT  (thư mục tạm: $TMP)"
