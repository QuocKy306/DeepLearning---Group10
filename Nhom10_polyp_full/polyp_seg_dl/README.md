# Phân đoạn polyp đại tràng từ một nguồn huấn luyện (Nhóm 10)

Huấn luyện **chỉ trên Kvasir-SEG**, kiểm tra trên **CVC-ClinicDB, CVC-ColonDB, ETIS-LaribPolypDB**.
Mọi suy luận thống kê theo **cụm** (chuỗi video, ảnh gần trùng), có hiệu chỉnh Holm cho năm so sánh khai báo trước.
Cơ sở lý thuyết và thiết kế: xem tài liệu lý thuyết của nhóm (mục 1–11).

> ⚠️ Mã nguồn phục vụ nghiên cứu. Không dùng để chẩn đoán.

## 1. Cài đặt

```bash
git clone <link kho mã nguồn> polyp_seg_dl && cd polyp_seg_dl
pip install -r requirements.txt          # trên Kaggle/Colab: giữ torch có sẵn
bash tests/smoke_test.sh                 # cần thấy: KIỂM THỬ NHANH: ĐẠT
```

Kiểm thử nhanh chạy trong thư mục tạm riêng (dữ liệu giả, CPU, ảnh 64×64, khoảng 10–15 phút trên CPU một nhân), **không** làm bẩn `data/`, `runs/`, `splits/` của dự án, nên không cần dọn sau khi chạy.

## 2. Dữ liệu

Đặt dữ liệu theo `configs/datasets.yaml` (đường dẫn tính từ gốc kho, hoặc từ `POLYP_WORKDIR`).

| Bộ | Nguồn | Ghi chú |
|---|---|---|
| Kvasir-SEG | https://datasets.simula.no/kvasir-seg | |
| CVC-ClinicDB | https://polyp.grand-challenge.org/CVCClinicDB/ | Cần thỏa thuận sử dụng; điền `configs/clinicdb_sequences.csv` theo Bảng 1 |
| CVC-ColonDB | Trung tâm thị giác máy tính, Barcelona | Ghi rõ phiên bản 300 hay 380 ảnh |
| ETIS-LaribPolypDB | https://polyp.grand-challenge.org | |
| Khung âm tính (tùy chọn) | HyperKvasir / PolypGen | Đo báo động giả; chỉ cần ảnh |

Nếu có bảng chuỗi/cụm chính thức cho ColonDB hoặc ETIS, khai báo `clusters_csv` trong `configs/datasets.yaml`.

## 3. Quy trình đầy đủ

```bash
bash scripts/run_experiments.sh data        # index, kiểm tra, EDA, chia Kvasir theo cụm, cụm tập ngoài, hiệu chỉnh tau
bash scripts/run_experiments.sh lrsearch    # 8 cấu hình x 3 tốc độ học, seed 42 -> configs/lr_selected.json
bash scripts/run_experiments.sh main        # E1..E8 x seed 42, 123, 2024
bash scripts/run_experiments.sh e9          # E9: 2 sơ đồ x 5 phần trên CVC-ClinicDB
bash scripts/run_experiments.sh eval_val
bash scripts/run_experiments.sh stats_val
#  --- họp chốt cấu hình ngày 14 + đăng ký trước trên OSF ---
bash scripts/run_experiments.sh test        # ĐÚNG MỘT LẦN; cần gõ XAC NHAN
bash scripts/run_experiments.sh stats_test
bash scripts/run_experiments.sh analysis
```

Có thể chia việc giữa các tài khoản Kaggle: `bash scripts/run_experiments.sh main E1 E2 E3`.
Phiên bị ngắt: chạy lại đúng lệnh với `RESUME=1`, ví dụ `RESUME=1 bash scripts/run_experiments.sh main E3`.
Chạy đơn lẻ: `python -m src.train --exp E3 --seed 42 [--resume]`.

## 4. Thí nghiệm

| Mã | Mô hình | Khởi tạo | Tăng cường ngoại quan | Vai trò |
|---|---|---|---|---|
| E1 | U-Net, ResNet-34 | ImageNet | không | RQ1 |
| E2 | FPN, MiT-B2 | ngẫu nhiên | không | RQ2 |
| E3 | FPN, MiT-B2 | ImageNet | không | tham chiếu |
| E4 | FPN, MiT-B2 | ImageNet | rung màu | RQ3 đối chứng |
| E5 | FPN, MiT-B2 | ImageNet | trao đổi màu Lab | RQ3 (H3b) |
| E6 | FPN, MiT-B2 | ImageNet | hoán đổi biên độ Fourier | cơ sở DG |
| E7 | FPN, MiT-B2 | ImageNet | RandConv | cơ sở DG |
| E8 | DeepLabV3+, ResNet-50 | ImageNet | không | RQ1 |
| E9 | FPN, MiT-B2 | ImageNet | không | rò rỉ theo chuỗi (ClinicDB) |

Số tham số: E1 24,4 M; E2/E3–E7 26,1 M; E8 26,7 M.
Năm so sánh khai báo trước (Holm trong mỗi tập): C1 E3−E1, C2 E3−E8, C3 E3−E2, C4 E5−E3, C5 E5−E4.

## 5. Bản đồ câu hỏi → lệnh → file

| Câu hỏi | Lệnh | File kết quả |
|---|---|---|
| RQ1, RQ2 trên tập kiểm định | `python -m src.stats planned --sets kvasir_val` | `reports/stats/planned_kvasir_val.csv` |
| RQ1–RQ3 trên tập kiểm tra và tập ngoài | `python -m src.stats planned --sets kvasir_test clinicdb colondb etis` | `reports/stats/planned_kvasir_test_clinicdb_colondb_etis.csv` |
| Độ nhạy theo ngưỡng cụm | `... planned ... --suffix _sens` | `reports/stats/planned_..._sens.csv` |
| Bảng tổng hợp (± sd giữa seed) | `python -m src.stats table --sets ...` | `reports/stats/table_*.csv` |
| H3a, H3b | `python -m src.stats rq3` | `reports/stats/rq3_domain_gap.csv`, `rq3_color.csv` |
| Cơ chế màu, quan sát | `python -m src.analysis.color_analysis` | `reports/color/regression.csv`, `spearman.csv`, `lab_means.png` |
| Cơ chế màu, can thiệp | `python -m src.analysis.color_counterfactual --exp E3` | `reports/color/counterfactual.csv` |
| Phân tích lỗi | `python -m src.analysis.error_overlay` | `reports/errors/`, `gan_nhan_nguyen_nhan_loi.csv` |
| E9 | `python -m src.e9_leakage summary` | `reports/e9_leakage_summary.json` |

Cột `RQ` = RQ1/RQ2/RQ3: so sánh chính, có `p_holm`. Cột `RQ` = `phu`: mô tả. Cột `unit`: đơn vị lấy mẫu lại.

## 6. Các cơ chế bảo vệ

- Tập kiểm tra: cần `--confirm_test`; mỗi (thí nghiệm, seed, tập) chỉ đánh giá một lần, ghi `runs/TEST_EVALUATED.txt`.
- `splits/*.csv` có file `.sha256`; huấn luyện và đánh giá dừng nếu file chia tập bị sửa.
- `summary.json` mỗi lần chạy lưu cấu hình, mã băm commit, phiên bản thư viện, GPU.
- Độ phân giải 352 cố định. Thứ tự cắt giảm khi thiếu GPU: seed bổ sung → E8 → E9 còn 3 phần → giảm epoch tối đa cho mọi cấu hình.

## 7. Dung lượng

Sau khi một lần chạy xong, chỉ giữ `best.pt` (~100 MB với MiT-B2) cho E1–E8; lrsearch và E9 không giữ checkpoint.
24 checkpoint chính ≈ 2,5 GB. Thêm `--keep_last` nếu cần giữ trạng thái bộ tối ưu.

## 8. Chạy trên Kaggle và điền kết quả

`notebooks/kaggle_run.ipynb` chạy toàn bộ giai đoạn, chia việc giữa các tài khoản bằng `EXPS`, lưu/khôi phục trạng thái giữa các phiên qua `state.tar`.
Sau khi gộp trạng thái: `python scripts/fill_results.py --latex <thư mục LaTeX>` điền mọi bảng và số liệu vào bản LaTeX; mục còn thiếu ghi ở `results/missing.txt`.

## 9. Checkpoint

Đường dẫn Google Drive: `<điền sau khi tải lên>`.

## 10. Demo

```bash
pip install gradio
python -m app.app --exp E3 --seed 42
```
