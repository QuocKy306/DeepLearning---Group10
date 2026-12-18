# Học sâu · Nhóm 17

**Trường Đại học Sài Gòn · Khoa Toán – Ứng dụng · Khoa học dữ liệu DDU1231**  
Giảng viên hướng dẫn **TS. Đỗ Như Tài**

[Đồ án cuối kỳ](Nhom17_Phandoanpolypdaitrang/) · [Báo cáo PDF](Nhom17_Phandoanpolypdaitrang/BAOCAO/BaoCao.pdf) · [Notebook Kaggle](https://www.kaggle.com/code/kquc123/notebookmain/notebook) · [Nhật ký GitHub](NHAT_KY_GITHUB.md) · [Bảng tiến độ](Nhom17_Phandoanpolypdaitrang/CAPNHATIENDO/09.CAPNHATTIENDO.xlsx)

## Nội dung học phần

| Hạng mục | Bài toán | Tài liệu |
| --- | --- | --- |
| [Lab 02](Tuan02/Lab02/) | Dự đoán giá nhà bằng MLP trên bộ House Prices | [Notebook](Tuan02/Lab02/Lab02_House_Prices_PyTorch.ipynb) · [Báo cáo](Tuan02/Lab02/docs/Bao_cao_Lab02.pdf) |
| [BTL01](BTL01/) | Xấp xỉ hàm Gaussian hai chiều bằng MLP | [Báo cáo](BTL01/BTL01_Nhom10_BaoCao.docx) · [Slide](BTL01/BTL01_Nhom10_Slide.pptx) · [Mã nguồn](BTL01/mlp_gauss/) |
| [BTL02](BTL02/) | Nhận diện bảy biểu cảm khuôn mặt trên FER2013 | [Báo cáo](BTL02/01_BaoCao/Report_BTL02.pdf) · [Slide](BTL02/02_Slide/Slide_BTL02.pdf) · [Nhật ký](BTL02/03_NhatKy/Nhat_ky_thuc_nghiem.xlsx) |
| [BTL03](BTL03/) | Chuyển các mô hình TensorFlow/Keras sang PyTorch | [Báo cáo](BTL03/BTL03_Baocao.pdf) · [Hướng dẫn](BTL03/README.md) |
| [Đồ án cuối kỳ](Nhom17_Phandoanpolypdaitrang/) | Phân đoạn polyp đại tràng khi huấn luyện từ một nguồn duy nhất | [Đề cương](Nhom17_PhanDoanPolypDaiTrang_Proposal.pdf) · [Slide](Nhom17_Phandoanpolypdaitrang/SLIDE_POSTER/Nhom17_Slide_Beamer.pdf) · [Poster](Nhom17_Phandoanpolypdaitrang/SLIDE_POSTER/Nhom17_Poster.pdf) |

## Đồ án cuối kỳ

**Mô hình học từ một nguồn ảnh nội soi có phân đoạn tốt trên ảnh của trung tâm khác không?** Nhóm chia 1.000 ảnh Kvasir-SEG theo cụm ảnh gần trùng thành 800 ảnh huấn luyện, 100 ảnh xác thực và 100 ảnh kiểm tra. Sau đó, nhóm đánh giá trên ba bộ dữ liệu ngoài và đo báo động giả trên 450 ảnh HyperKvasir không có polyp.

### Kết quả chính

Điểm mDice đo mức trùng khớp trung bình giữa vùng dự đoán và mặt nạ chuẩn. Điểm càng gần 1, hai vùng càng khớp. Bảng trích từ [kết quả thực nghiệm](Nhom17_Phandoanpolypdaitrang/KETQUA/reports/reduced_scale/means.csv) với ảnh 160 × 160 pixel, 12 epoch và seed 42.

| Mô hình | Kvasir-SEG | ClinicDB | ColonDB | ETIS | Gộp ba tập ngoài |
| --- | ---: | ---: | ---: | ---: | ---: |
| P1 · U-Net / RegNetX-800MF | 0,860 | 0,782 | 0,660 | 0,478 | 0,693 |
| P3 · FPN / MiT-B0 | 0,850 | 0,814 | 0,673 | 0,584 | 0,731 |
| P5 · P3 kết hợp trao đổi màu Lab | 0,861 | 0,812 | 0,684 | 0,578 | 0,732 |

P3 đạt mDice cao hơn P1 trên cả ba tập ngoài, nhưng [tỷ lệ báo động giả](Nhom17_Phandoanpolypdaitrang/KETQUA/reports/reduced_scale/false_alarm.csv) cũng cao hơn, 63,3% so với 36,9%. Trong [thí nghiệm E9](Nhom17_Phandoanpolypdaitrang/KETQUA/reports/e9_leakage_summary.json), Dice trên ClinicDB đạt 0,873 khi chia ngẫu nhiên theo khung hình và 0,823 khi chia theo chuỗi video. Kết quả cho thấy cách chia dữ liệu ảnh hưởng đến ước lượng hiệu năng.

### Xem demo và chạy lại thí nghiệm

1. **Xem nhanh** qua [video demo](Nhom17_Phandoanpolypdaitrang/DEMO/VIDEO_DEMO.mp4) hoặc mở [notebook trên Kaggle](https://www.kaggle.com/code/kquc123/notebookmain/notebook).
2. **Chạy ngoại tuyến** bằng cách tải đủ [thư mục DEMO](Nhom17_Phandoanpolypdaitrang/DEMO/), giữ nguyên cấu trúc và mở `index.html` bằng Chrome. Chọn ảnh mẫu, đổi giữa P1 và P3 rồi điều chỉnh ngưỡng để so sánh vùng dự đoán. Điểm trong demo có thể chênh nhẹ với báo cáo vì dùng checkpoint từ lần huấn luyện khác.
3. **Chạy lại bằng Python** theo [hướng dẫn cài đặt](Nhom17_Phandoanpolypdaitrang/README.md). Kiểm tra đường dẫn `du_lieu` mà `run_all.py` sử dụng với thư mục thực tế `DULIEU` trước khi chạy.

| Thành phần | Nơi tra cứu |
| --- | --- |
| Dữ liệu và cách chia tập | [Chỉ mục ảnh](Nhom17_Phandoanpolypdaitrang/DULIEU/data/index.csv) · [Các tập dữ liệu](Nhom17_Phandoanpolypdaitrang/DULIEU/splits/) |
| Huấn luyện và đánh giá | [Mã nguồn](Nhom17_Phandoanpolypdaitrang/MANGUON/) · [Cấu hình](Nhom17_Phandoanpolypdaitrang/MANGUON/configs/) · [Notebook](Nhom17_Phandoanpolypdaitrang/MANGUON/notebooks/) |
| Trọng số và kết quả | [Checkpoint P1, P2, P3, P5](Nhom17_Phandoanpolypdaitrang/CHECKPOINT/) · [Kết quả từng lần chạy](Nhom17_Phandoanpolypdaitrang/KETQUA/runs/) · [Phân tích](Nhom17_Phandoanpolypdaitrang/KETQUA/reports/) |
| Hồ sơ nghiên cứu | [Mã nguồn LaTeX](Nhom17_Phandoanpolypdaitrang/BAOCAO/SOURCE_BAOCAO.zip) · [Tài liệu tham khảo](Nhom17_Phandoanpolypdaitrang/TAILIEUTHAMKHAO/TaiLieuThamKhao.md) |

> Demo dùng cho học tập và nghiên cứu. Không sử dụng để chẩn đoán hoặc ra quyết định lâm sàng.

## Hướng dẫn từng bài thực hành

### Lab 02 · Hồi quy giá nhà

Mở [notebook House Prices](Tuan02/Lab02/Lab02_House_Prices_PyTorch.ipynb) và chạy lần lượt các ô từ bước nạp dữ liệu. Nhóm biến đổi giá nhà bằng `log1p(SalePrice)` để giảm độ lệch phải, huấn luyện MLP bằng Adam và dùng RMSE trên thang log làm chỉ số chính.

### BTL01 · Xấp xỉ hàm Gaussian

Nhóm khảo sát ba yếu tố gồm số mẫu huấn luyện, số nơ-ron mỗi tầng ẩn và số tầng ẩn. Các thí nghiệm đối chứng kiểm tra ảnh hưởng của số bước cập nhật và cơ chế dừng sớm. Sau khi kích hoạt môi trường Python riêng, chạy từ thư mục gốc của kho.

```bash
cd BTL01
python -m pip install -r requirements.txt
python main.py all --quick --results results_quick
```

Để chạy đầy đủ, dùng `python main.py all`. Xem [các nhóm thí nghiệm và tham số](BTL01/README.md).

### BTL02 · Nhận diện biểu cảm

Bốn cấu hình TN01–TN04 so sánh CNN cơ sở, phép lật ngang và hai cách khởi tạo VGG16. Nhóm [chọn TN04 trên PublicTest](BTL02/04_Code/results/selection.json) ở epoch 4. Trên [PrivateTest](BTL02/04_Code/results/private/metrics.json), mô hình đạt accuracy **66,29%** và macro-F1 **0,6342**.

Để chạy lại, chuẩn bị `fer2013.csv` theo [hướng dẫn dữ liệu](BTL02/04_Code/data/DOC_TRUOC.txt). Tệp CSV gốc không đi kèm kho. Xem [lệnh huấn luyện](BTL02/04_Code/README.md), [nhật ký từng lần chạy](BTL02/04_Code/runs/) và [ma trận nhầm lẫn](BTL02/04_Code/results/private/confusion.csv).

### BTL03 · Chuyển đổi sang PyTorch

Chín notebook được chia thành bốn phần. Bắt đầu với [kiểm tra môi trường](BTL03/0.%20Getting%20Started/getting_started.ipynb), sau đó xem [MLP](BTL03/1.%20MLP/), [CNN và MLP](BTL03/2.%20CNN%20%2B%20MLP/) và [tiện ích huấn luyện](BTL03/4.%20Training%20Utilities/). Các ví dụ bao gồm Iris, MNIST, phân loại giới tính và nhận diện biểu cảm. Một số ảnh chụp và thời gian chạy được giữ từ tài liệu gốc để tham khảo.

## Phân công đồ án

| Thành viên | MSSV | Phần việc |
| --- | --- | --- |
| Nguyễn Quốc Kỳ · Nhóm trưởng | 3123580020 | Điều phối, quản lý và chia dữ liệu, thí nghiệm E9, phân tích màu |
| Nguyễn Hiếu Ngân | 3123580027 | Cài đặt mô hình, tăng cường dữ liệu, huấn luyện và quản lý kết quả |
| Nguyễn Đức Quang | 3123580037 | Cài đặt độ đo, kiểm định thống kê, tổng hợp kết quả, xây dựng demo và biên soạn báo cáo |

## Nhật ký GitHub

Đầu kỳ nhóm chưa được phân nhóm nên nhóm để tên là **Nhóm 10** để thuận tiện nộp Bài Tập Lớn và ghi vào báo cáo. Nhóm dùng **Nhóm 17** cho bản nộp cuối kỳ sau khi đã được phân nhóm. Có thể xem lại [toàn bộ phiên bản ngày 03/12](https://github.com/QuocKy306/DeepLearning---Group10/tree/15043161ff2b1876a35eb2bca36cded04131cdbe/Nhom10_polyp_full) .

| Ngày | Nội dung | Commit |
| --- | --- | --- |
| 12/11/2026 | Đưa báo cáo, slide BTL01 và đề cương đồ án lên GitHub | [`4ebdf18`](https://github.com/QuocKy306/DeepLearning---Group10/commit/4ebdf18810610ddd8eb03ae1d1cdbcaf06c0956e) · [`d0acebc`](https://github.com/QuocKy306/DeepLearning---Group10/commit/d0acebc0ad68eaee744035a023b87bd207247e1c) |
| 26/11/2026 | Thêm mã nguồn phân đoạn, nhật ký P3, Lab 02 và mã BTL01 | [`54ebaff`](https://github.com/QuocKy306/DeepLearning---Group10/commit/54ebaff38ced44707c1fe0b28ee1f979fe1db685) · [`c920384`](https://github.com/QuocKy306/DeepLearning---Group10/commit/c920384048f3aa1534a79750f0e4fe2528509e17) · [`54b2031`](https://github.com/QuocKy306/DeepLearning---Group10/commit/54b203113c25b8c32bb8b9a3e2af6eb61fe11c4e) |
| 29/11/2026 | Bổ sung báo cáo BTL02 và bộ notebook BTL03 | [`3f0a5a1`](https://github.com/QuocKy306/DeepLearning---Group10/commit/3f0a5a1b81842806380155cd443e8a6dca9c2b91) · [`aa1834c`](https://github.com/QuocKy306/DeepLearning---Group10/commit/aa1834c5691089755e53afade1d88da4479d1cf1) |
| 03/12/2026 | Cập nhật BTL02, chuẩn hóa tên BTL03 và đưa bản đồ án đầu tháng lên kho | [`98eeaa8`](https://github.com/QuocKy306/DeepLearning---Group10/commit/98eeaa8298c5645e2bff2bef8ba3f67bdc09b9f7) · [`aa4596e`](https://github.com/QuocKy306/DeepLearning---Group10/commit/aa4596ecff09044d491207c6cf07fb7dd84db399) · [`1504316`](https://github.com/QuocKy306/DeepLearning---Group10/commit/15043161ff2b1876a35eb2bca36cded04131cdbe) |
| 19/12/2026 | Thêm README kèm Kaggle, đổi tên đề cương và nộp bộ đồ án Nhóm 17 | [`9ae7a8b`](https://github.com/QuocKy306/DeepLearning---Group10/commit/9ae7a8b7bb80e093a05005098402eeb70afc4c96) · [`24f96b8`](https://github.com/QuocKy306/DeepLearning---Group10/commit/24f96b834a425b1089a5c631500f9bae63bdc9b1) |

[Xem nhật ký chi tiết](NHAT_KY_GITHUB.md) · [Lịch sử nhánh main](https://github.com/QuocKy306/DeepLearning---Group10/commits/main/) · [Bảng phân công và tiến độ](Nhom17_Phandoanpolypdaitrang/CAPNHATIENDO/09.CAPNHATTIENDO.xlsx)
