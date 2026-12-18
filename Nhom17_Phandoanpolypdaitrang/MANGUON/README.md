# Mã nguồn: phân đoạn polyp đại tràng huấn luyện từ một nguồn (Nhóm 17)

Mã PyTorch của đề tài. Hướng dẫn cài đặt, cấu trúc gói và dữ liệu nằm ở `../README.md`.

## Chạy

```bash
pip install -r requirements.txt
python run_all.py --nhanh      # chạy thử mọi bước (1 epoch, 64 px)
python run_all.py              # đầy đủ như trong báo cáo (160 px, 12 epoch, seed 42)
```

## Các file chính

| File | Nội dung |
|---|---|
| `run_all.py` | chạy toàn bộ: kiểm tra môi trường và dữ liệu, huấn luyện, đánh giá, phân tích, tổng hợp |
| `configs/base.yaml` | siêu tham số của thiết kế đầy đủ (352 px, 100 epoch, ba seed) |
| `configs/quy_mo_thu_nho.yaml` | ghi đè cho quy mô thu nhỏ dùng trong báo cáo (160 px, 12 epoch, seed 42) |
| `configs/kiem_thu_nhanh.yaml` | ghi đè cho chế độ `--nhanh` |
| `configs/experiments.yaml` | định nghĩa E1–E9 (thiết kế đầy đủ) và P1–P9, P3N, P3NM (quy mô thu nhỏ) |
| `configs/du_lieu_dong_kem.yaml` | đường dẫn dữ liệu trong `../du_lieu` |
| `configs/datasets.yaml` | đường dẫn dữ liệu theo tên gốc của các bộ, dùng cho thiết kế đầy đủ |
| `src/prepare_data.py` | kiểm tra cặp ảnh và mặt nạ, nhị phân hóa mặt nạ, lập chỉ mục, mã băm cảm nhận |
| `src/hashing.py`, `src/build_clusters.py` | gom ảnh gần trùng thành cụm (dHash + pHash vùng trung tâm, hợp và tìm) |
| `src/split_kvasir.py` | chia Kvasir-SEG 80/10/10 theo cụm |
| `src/clinicdb_sequences.py` | chuỗi video của CVC-ClinicDB, hiệu chỉnh ngưỡng băm |
| `src/dataset.py`, `src/color.py` | nạp dữ liệu; tăng cường hình học và bốn phép tăng cường ngoại quan (rung màu, trao đổi Lab, FDA, RandConv) |
| `src/models.py`, `src/losses.py` | U-Net, FPN, DeepLabV3+; mất mát BCE + Dice mềm |
| `src/train.py` | huấn luyện, dừng sớm, chạy tiếp sau khi bị ngắt (`--resume`) |
| `src/evaluate.py`, `src/inference.py`, `src/metrics.py` | đánh giá có khóa tập kiểm tra; Dice, IoU, HD95, NSD, độ đo mức polyp, báo động giả |
| `src/stats.py` | bootstrap theo cụm, kiểm định hoán dấu theo cụm, hiệu chỉnh Holm |
| `src/e9_leakage.py` | E9: so sánh chia theo khung và theo chuỗi trên CVC-ClinicDB |
| `src/checkpoints.py` | nạp và đóng gói checkpoint, dự đoán xác suất cho một ảnh |
| `src/analysis/` | các phân tích trong báo cáo (bảng dưới) |
| `scripts/predict.py` | phân đoạn mọi ảnh trong một thư mục bằng checkpoint đóng kèm |
| `scripts/make_k384.py` | sinh bản Kvasir-SEG cạnh dài 384 px |
| `scripts/run_experiments.sh`, `scripts/fill_results.py` | chạy thiết kế đầy đủ theo giai đoạn trên GPU; điền bảng vào LaTeX |
| `app/app.py` | ứng dụng minh họa Gradio |
| `notebooks/demo_checkpoint_va_ket_qua.ipynb` | demo trên CPU: nạp checkpoint, vẽ kết quả, dựng lại bảng |
| `notebooks/colab_chay_tren_gpu.ipynb` | chạy `run_all.py` trên Google Colab |
| `notebooks/kaggle_thiet_ke_day_du.ipynb` | thiết kế đầy đủ trên Kaggle (chưa chạy) |
| `tests/test_stats.py` | mô phỏng kiểm chứng sai lầm loại I và độ phủ khoảng tin cậy |
| `tests/smoke_test.sh` | kiểm thử toàn bộ quy trình thiết kế đầy đủ trên dữ liệu giả (cần bash) |

## Phân tích (`src/analysis/`) và file kết quả

| Module | Phân tích | Kết quả trong `../ket_qua/reports/` |
|---|---|---|
| `reduced_scale` | mDice từng cấu hình, năm so sánh C1–C5 có Holm | `reduced_scale/means.csv`, `planned.csv`, `false_alarm.csv` |
| `false_alarms` | báo động giả trên khung âm tính, đánh đổi theo ngưỡng | `negatives_results.json`, `negatives_threshold_tradeoff.csv` |
| `negatives_training` | P3N so với P3, kiểm tra lối tắt qua dấu thiết bị | `negatives_training.json` |
| `masked_negatives` | P3, P3N, P3NM trên 150 khung giữ riêng | `masked_negatives.json` |
| `ablation` | đổi một yếu tố so với P3 | `ablation/ablation.csv` |
| `error_analysis` | phân loại lỗi, độ nhạy theo kích thước polyp | `error_analysis/` |
| `color_counterfactual` | chuẩn hóa màu ảnh đích, tỉ lệ khoảng cách khôi phục | `color/counterfactual.csv` |
| `color_analysis` | hồi quy Dice theo khoảng cách màu và kích thước polyp | `color/regression.csv`, `spearman.csv` |
| `shift_robustness` | độ bền dưới dịch chuyển màu, độ mờ, nén JPEG | `robustness/` |
| `feature_domain` | mức tách miền của đặc trưng, t-SNE | `feature_domain/` |
| `journal_stats` | CR2, wild cluster bootstrap, TOST, mô phỏng theo số cụm | `journal/` |
| `reproduction` | so sánh checkpoint đóng kèm với lần chạy gốc | `ket_qua_tham_chieu/reports/reproduction/` |
| `seed_summary`, `error_overlay` | tổng hợp qua nhiều seed; ảnh lỗi để gán nhãn thủ công | `reduced_scale/seed_*.csv`, `errors/` |

## Các cơ chế bảo vệ

- Đánh giá tập kiểm tra cần `--confirm_test`; mỗi cặp (mô hình, tập) chỉ được đánh giá một lần và được ghi vào `runs/TEST_EVALUATED.txt`.
- Mỗi file trong `splits/` có file `.sha256`; huấn luyện và đánh giá dừng nếu file chia tập bị sửa.
- Mỗi lần huấn luyện ghi `summary.json` gồm cấu hình, phiên bản thư viện, mã băm file chia tập và thiết bị.
