# Nhóm 10 — Phân đoạn polyp đại tràng: gói mã nguồn và dữ liệu đầy đủ

Gói này chứa mọi thứ cần để chạy lại các thí nghiệm của bài: mã nguồn, dữ liệu, file chia tập, kết quả tham chiếu và mã nguồn bài báo.

## Chạy trên Google Colab
1. Mở https://colab.research.google.com → File → Upload notebook → chọn `colab_run_all.ipynb`.
2. Runtime → Change runtime type → T4 GPU.
3. Tải `Nhom10_polyp_full.zip` lên Colab (thanh Files) hoặc để trong Google Drive.
4. Runtime → Run all.

## Cấu trúc
- `colab_run_all.ipynb`: notebook chạy toàn bộ.
- `polyp_seg_dl/`: mã nguồn. `scripts/run_reduced.py` điều phối cả quy trình; `src/analysis/` chứa các phân tích.
- `workspace/`: không gian làm việc (biến `POLYP_WORKDIR`).
  - `data/raw/Kvasir-SEG/`: 1000 ảnh và mặt nạ gốc.
  - `data/raw/{clinicdb,colondb,etis,cvc300,negatives}/`: 612, 380, 196, 60 ảnh có mặt nạ và 450 khung không polyp; đã thu nhỏ cạnh dài 384 px (JPEG 95), đúng như dùng trong bài.
  - `data/index.csv`, `data/hashes.npz`: chỉ mục và mã băm đã tính.
  - `data/kvasir_sessile_ids.txt`: 196 mã ảnh Kvasir-Sessile (tập con của Kvasir-SEG).
  - `splits/`: chia Kvasir-SEG theo cụm, cụm của từng bộ, các phần E9, chia khung âm tính; mỗi file kèm mã SHA-256.
  - `configs/`: `pilot.yaml` (quy mô thu nhỏ), `datasets_ext.yaml`, bảng chuỗi ClinicDB tái dựng.
- `reference_results/`: kết quả của lần chạy gốc trên CPU (báo cáo, kết quả theo từng ảnh, nhật ký huấn luyện, nhật ký khóa tập kiểm tra).
- `paper/`: mã nguồn LaTeX và PDF của bài báo (39 trang) và bản thảo tạp chí.

## Đã kiểm thử
- Bản Kvasir thu nhỏ sinh lại từ gói trùng từng điểm ảnh với bản dùng trong bài (0/2000 file khác).
- Huấn luyện từ gói trên CPU cho đúng từng chữ số so với lần chạy gốc (epoch 0 của P3).
- Script điều phối bỏ qua bước đã xong và chạy tiếp lần huấn luyện dở.

## Thí nghiệm khung không polyp
- `P3N`: thêm 300 khung không polyp vào huấn luyện; `P3NM`: như P3N nhưng đổi ô xanh thiết bị thành đen trên mọi ảnh (`mask_corner: true`). Phân tích: `python -m src.analysis.negatives_training` và `python -m src.analysis.masked_negatives`.
- Huấn luyện: `python -m src.train --exp P3NM --seed 42 --lr 2e-4`, rồi `python -m src.evaluate --exp P3NM --seed 42 --sets kvasir_test clinicdb colondb etis negatives --confirm_test`.

## Thiết bị
Mã tự chọn CUDA, rồi MPS (Apple Silicon M1–M5), rồi CPU. MPS chưa được chạy thử.

## Chưa kiểm thử
- Notebook chưa được chạy trên Colab thật. Trên GPU, kết quả sẽ lệch nhẹ so với tham chiếu.
- Thiết kế đầy đủ (mục 9 của notebook) chưa từng được chạy.

## Lưu ý về dữ liệu
- Kvasir-SEG và HyperKvasir: giấy phép CC BY 4.0.
- CVC-ClinicDB, CVC-ColonDB, ETIS-LaribPolypDB có điều khoản sử dụng riêng. Gói này chỉ dùng trong nhóm; **không đăng công khai**.
- CVC-300 nằm trọn trong CVC-ColonDB và không được dùng làm tập kiểm tra; đóng kèm để tái lập phép kiểm tra trùng lặp.
- Không có checkpoint trong gói (để giữ dung lượng); notebook huấn luyện lại.

Công cụ nghiên cứu, không dùng để chẩn đoán.
