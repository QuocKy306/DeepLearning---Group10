# Phân đoạn polyp đại tràng khi huấn luyện từ một nguồn duy nhất

**Đồ án cuối kỳ môn Học sâu · Nhóm 17 · Trường Đại học Sài Gòn**

[**Mở notebook trên Kaggle**](https://www.kaggle.com/code/kquc123/notebookmain/notebook) · [Báo cáo](BAOCAO/BaoCao.pdf) · [Slide](SLIDE_POSTER/Nhom17_Slide_Beamer.pdf) · [Poster](SLIDE_POSTER/Nhom17_Poster.pdf) · [Video demo](DEMO/VIDEO_DEMO.mp4)

Mô hình học từ ảnh nội soi của một trung tâm có phân đoạn chính xác polyp trên ảnh từ nơi khác không? Nhóm huấn luyện mô hình trên Kvasir-SEG, sau đó đo độ trùng khớp giữa vùng dự đoán và mặt nạ chuẩn trên ba bộ dữ liệu ngoài. Nhóm cũng kiểm tra báo động giả trên ảnh không có polyp và ảnh hưởng của cách chia dữ liệu video.

**Giảng viên hướng dẫn** — TS. Đỗ Như Tài  
**Thành viên** — Nguyễn Quốc Kỳ (nhóm trưởng), Nguyễn Hiếu Ngân và Nguyễn Đức Quang

## Chạy demo trên trình duyệt

1. Tải toàn bộ thư mục [DEMO](DEMO/) về máy. Giữ nguyên `data/` và `data_mau/` bên cạnh `index.html`.
2. Mở `DEMO/index.html` bằng Chrome. Trang tự chạy mô hình P3 trên ảnh mẫu đầu tiên. Mô hình và thư viện đã được đóng gói để chạy ngoại tuyến.
3. Chọn ảnh mẫu hoặc tải ảnh JPG/PNG rồi bấm **Phân đoạn**. Nếu có mặt nạ chuẩn, ứng dụng sẽ tính Dice và IoU. Màu đỏ thể hiện vùng dự đoán, viền xanh lá thể hiện nhãn chuẩn.

**Thử với polyp nhỏ.** Chọn `kvasir_test_05`, giữ P3 và bắt đầu ở ngưỡng 0,5. Hạ dần ngưỡng rồi quan sát vùng đỏ và điểm Dice. Sau đó chọn `khong_polyp_01` để so sánh báo động giả giữa P3 và P1. Xem thêm [hướng dẫn demo](DEMO/README.md).

> Ứng dụng phục vụ học tập và nghiên cứu. Không sử dụng để chẩn đoán hoặc ra quyết định lâm sàng.

## Kết quả thực nghiệm

Nhóm chia 1.000 ảnh Kvasir-SEG theo cụm ảnh gần trùng thành 800 ảnh huấn luyện, 100 ảnh xác thực và 100 ảnh kiểm tra. Bảng dưới trích [kết quả mDice](KETQUA/reports/reduced_scale/means.csv) ở quy mô 160 × 160 pixel, 12 epoch, seed 42. Điểm càng gần 1, vùng dự đoán càng khớp với mặt nạ chuẩn.

| Cấu hình | Kvasir-SEG | ClinicDB | ColonDB | ETIS | Gộp ba tập ngoài |
| --- | ---: | ---: | ---: | ---: | ---: |
| P1 · U-Net / RegNetX-800MF | 0,860 | 0,782 | 0,660 | 0,478 | 0,693 |
| P2 · FPN / MiT-B0, khởi tạo ngẫu nhiên | 0,556 | 0,456 | 0,279 | 0,293 | 0,372 |
| P3 · FPN / MiT-B0, khởi tạo từ ImageNet | 0,850 | 0,814 | 0,673 | 0,584 | 0,731 |
| P5 · P3 kết hợp trao đổi màu Lab | 0,861 | 0,812 | 0,684 | 0,578 | 0,732 |

- **Khả năng tổng quát hóa.** P3 đạt 0,850 trên Kvasir-SEG và giảm còn 0,584 trên ETIS. Trao đổi màu Lab chỉ tăng khoảng 0,001 mDice trên ba tập ngoài gộp lại.
- **Báo động giả.** P3 đạt mDice cao hơn P1 trên cả ba tập ngoài, nhưng trên 450 ảnh HyperKvasir không có polyp, [tỷ lệ báo động giả](KETQUA/reports/reduced_scale/false_alarm.csv) của P3 là 63,3% so với 36,9% của P1.
- **Cách chia video.** Trên 612 ảnh thuộc 29 chuỗi ClinicDB, [thí nghiệm E9](KETQUA/reports/e9_leakage_summary.json) cho Dice 0,873 khi chia ngẫu nhiên từng khung và 0,823 khi chia theo chuỗi. Các khung gần giống nhau có thể xuất hiện ở cả tập huấn luyện và tập kiểm tra nếu chia theo khung.

Các checkpoint trong demo đến từ một lần huấn luyện khác. Vì vậy, điểm hiển thị trong ứng dụng có thể chênh nhẹ so với bảng trên.

## Chạy mã nguồn

Có thể mở [notebook Kaggle của nhóm](https://www.kaggle.com/code/kquc123/notebookmain/notebook) hoặc chạy bằng Python trên máy. Các lệnh sau dành cho macOS/Linux, bắt đầu từ thư mục chứa README này.

```bash
# run_all.py tìm dữ liệu ở du_lieu, trong khi gói nộp bài dùng DULIEU
[ -e du_lieu ] || ln -s DULIEU du_lieu
cd MANGUON
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Kiểm tra môi trường và dữ liệu trước khi huấn luyện
python run_all.py --giai_doan moi_truong du_lieu

# Chạy thử ở 64 × 64 pixel, 1 epoch
python run_all.py --nhanh

# Chạy cấu hình dùng trong báo cáo
python run_all.py
```

Bước chuẩn bị tạo bản Kvasir-SEG có cạnh dài tối đa 384 pixel và kiểm tra mã băm dữ liệu. Lần chạy đầu có thể cần Internet để tải trọng số ImageNet. Kết quả chạy thử nằm trong `ket_qua_chay_nhanh/`, kết quả chạy tiêu chuẩn nằm trong `ket_qua/`. Thư mục [KETQUA](KETQUA/) lưu kết quả nhóm đã nộp.

## Tài liệu và mã nguồn

| Thư mục | Nội dung |
| --- | --- |
| [BAOCAO](BAOCAO/) | Báo cáo PDF và [mã nguồn LaTeX](BAOCAO/SOURCE_BAOCAO.zip) |
| [CAPNHATIENDO](CAPNHATIENDO/) | [Bảng theo dõi tiến độ](CAPNHATIENDO/09.CAPNHATTIENDO.xlsx) |
| [CHECKPOINT](CHECKPOINT/) | Trọng số PyTorch và cấu hình JSON của P1, P2, P3, P5 |
| [DEMO](DEMO/) | Giao diện ngoại tuyến, mô hình ONNX, ảnh mẫu và video |
| [DULIEU](DULIEU/) | [Chỉ mục ảnh](DULIEU/data/index.csv), mặt nạ, [cách chia tập](DULIEU/splits/) và mã băm |
| [KETQUA](KETQUA/) | Kết quả từng lần chạy, bảng thống kê và phân tích sai số |
| [MANGUON](MANGUON/README.md) | Mã PyTorch, cấu hình, kiểm thử và [notebook](MANGUON/notebooks/) |
| [SLIDE_POSTER](SLIDE_POSTER/) | Slide thuyết trình và poster |
| [TAILIEUTHAMKHAO](TAILIEUTHAMKHAO/TaiLieuThamKhao.md) | Tài liệu tham khảo của đồ án |
