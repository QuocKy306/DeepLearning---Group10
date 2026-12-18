# Tổng quát hóa liên trung tâm của phân đoạn polyp đại tràng khi huấn luyện từ một nguồn duy nhất

**Đồ án cuối kỳ môn Học sâu · Nhóm 17 · Trường Đại học Sài Gòn**  
Khoa Toán – Ứng dụng · Khoa học dữ liệu DDU1231 · Giảng viên hướng dẫn **TS. Đỗ Như Tài**

[**Mở notebook trên Kaggle**](https://www.kaggle.com/code/kquc123/notebookmain/notebook) · [Báo cáo PDF](BAOCAO/BaoCao.pdf) · [Slide](SLIDE_POSTER/Nhom17_Slide_Beamer.pdf) · [Poster](SLIDE_POSTER/Nhom17_Poster.pdf) · [Video demo](DEMO/VIDEO_DEMO.mp4) · [Nhật ký GitHub](../NHAT_KY_GITHUB.md)

Mô hình đã học trên ảnh nội soi từ một nguồn sẽ phân đoạn polyp chính xác đến đâu khi chuyển sang nguồn ảnh khác? Nhóm huấn luyện tám cấu hình trên cùng 800 ảnh Kvasir-SEG, sau đó đánh giá trên 1.188 ảnh từ ba bộ dữ liệu ngoài. Nhóm kiểm tra riêng ảnh không có polyp để đo mức độ báo động giả.

**Kết quả chính.** Mô hình tham chiếu P3 đạt mDice 0,850 trên Kvasir-SEG, giảm còn 0,731 trên ba tập ngoài gộp lại và 0,584 trên ETIS. P3 phân đoạn tốt hơn P1 trên cả ba tập ngoài nhưng cũng báo nhầm thường xuyên hơn trên ảnh không có polyp. Vì vậy, nhóm báo cáo cả độ chính xác của vùng phân đoạn lẫn tỷ lệ báo động giả.

> Đồ án phục vụ học tập và nghiên cứu. Các mô hình chưa được thẩm định lâm sàng. Không dùng kết quả demo để chẩn đoán hoặc quyết định điều trị.

## Bắt đầu từ đâu?

| Mục đích | Tài liệu hoặc thao tác |
| --- | --- |
| Xem mô hình hoạt động | [Video](DEMO/VIDEO_DEMO.mp4) hoặc [demo ngoại tuyến](#demo-ngoại-tuyến) |
| Kiểm tra số liệu báo cáo | [Bảng kết quả](#kết-quả-thực-nghiệm) · [So sánh thống kê](KETQUA/reports/reduced_scale/planned.csv) · [Kết quả từng ảnh](KETQUA/runs/) |
| Thử mô hình với ảnh mới | [Chạy bằng Python](#chạy-bằng-python) với trọng số có sẵn |
| Huấn luyện lại | [Quy trình thực nghiệm](#huấn-luyện-lại) · [Mã nguồn](MANGUON/README.md) |
| Theo dõi công việc của nhóm | [Đề cương](../Nhom17_PhanDoanPolypDaiTrang_Proposal.pdf) · [Bảng tiến độ](CAPNHATIENDO/09.CAPNHATTIENDO.xlsx) · [Nhật ký commit](../NHAT_KY_GITHUB.md) |

## Demo ngoại tuyến

Tải toàn bộ [thư mục DEMO](DEMO/) về máy, giữ `index.html`, `data/` và `data_mau/` cùng cấp. Mở `DEMO/index.html` bằng Chrome trên máy. Trang tự nạp P3 và ảnh đầu tiên. Các mô hình ONNX và thư viện chạy trong trình duyệt đã được đóng gói sẵn.

| Ảnh nội soi mẫu | Mặt nạ chuẩn tương ứng |
| :---: | :---: |
| ![Ảnh nội soi Kvasir test 05](DEMO/data_mau/kvasir_seg/anh/kvasir_test_05.jpg) | ![Mặt nạ chuẩn của ảnh Kvasir test 05](DEMO/data_mau/kvasir_seg/mat_na/kvasir_test_05.png) |

*Ảnh mẫu `kvasir_test_05`. Vùng trắng bên phải là nhãn chuẩn do bộ dữ liệu cung cấp.*

1. **Thử polyp nhỏ.** Chọn `kvasir_test_05` và P3. Bắt đầu ở ngưỡng 0,5, sau đó hạ ngưỡng. Quan sát vùng đỏ thay đổi so với viền xanh lá của nhãn chuẩn và theo dõi Dice, IoU.
2. **Thử ảnh không có polyp.** Đặt lại ngưỡng 0,5, chọn `khong_polyp_01` và chuyển giữa P3 và P1. So sánh số vùng dự đoán và tỷ lệ diện tích ảnh bị đánh dấu.
3. **Thử ảnh của bạn.** Kéo ảnh JPG hoặc PNG vào ô ảnh nội soi rồi bấm **Phân đoạn**. Nếu có mặt nạ chuẩn, tải thêm để tính Dice và IoU. Khi thiếu nhãn, bản đồ xác suất chỉ thể hiện dự đoán của mô hình.

[Danh sách mẫu](DEMO/data_mau/danh_sach.csv) có 10 ảnh Kvasir-SEG kèm mặt nạ và 2 ảnh HyperKvasir không có polyp. Xem thêm [hướng dẫn giao diện](DEMO/README.md).

## Dữ liệu và cách chia tập

[Chỉ mục dữ liệu](DULIEU/data/index.csv) có **2.698 ảnh**. Một số ảnh xuất hiện trong nhiều bộ, nên con số này không đại diện cho số ca bệnh độc lập.

| Bộ dữ liệu | Số ảnh | Vai trò |
| --- | ---: | --- |
| Kvasir-SEG | 1.000 | Nguồn huấn luyện chính. Chia theo cụm ảnh gần trùng thành 800 ảnh huấn luyện, 100 ảnh xác thực và 100 ảnh kiểm tra. |
| CVC-ClinicDB | 612 | Đánh giá ngoài nguồn. Thí nghiệm E9 dùng riêng 29 chuỗi video tái dựng để kiểm tra rò rỉ. |
| CVC-ColonDB | 380 | Đánh giá ngoài nguồn và đối chiếu ảnh trùng với CVC-300. |
| ETIS-LaribPolypDB | 196 | Đánh giá ngoài nguồn và phân tích độ nhạy theo kích thước polyp. |
| CVC-300 | 60 | Kiểm tra trùng lặp. Loại khỏi kết quả gộp để tránh đếm lại ảnh của ColonDB. |
| HyperKvasir | 450 | Đánh giá báo động giả. Thí nghiệm bổ sung chia riêng 300 khung để huấn luyện và 150 khung để kiểm tra. |

Nhóm tính dHash và pHash ở vùng trung tâm ảnh để tìm các khung gần trùng. Khi chia Kvasir-SEG, các ảnh trong cùng cụm đi cùng nhau để hạn chế việc mô hình gặp lại ảnh gần giống ở tập kiểm tra. Các tệp chia tập có mã SHA-256 để đối chiếu trước khi chạy.

[Chia Kvasir-SEG](DULIEU/splits/kvasir_split.csv) · [Chia khung âm tính](DULIEU/splits/negatives_split.csv) · [Các phần kiểm định E9](DULIEU/splits/e9_folds.csv) · [Ảnh trùng giữa các bộ](KETQUA/reports/cross_dataset_duplicates.csv)

## Kết quả thực nghiệm

### Tám cấu hình chính

Bảng dùng [mDice trong báo cáo](KETQUA/reports/reduced_scale/means.csv) và [tỷ lệ báo động giả](KETQUA/reports/reduced_scale/false_alarm.csv) ở seed 42. P2–P7 dùng FPN với bộ mã hóa MiT-B0. P2 khởi tạo ngẫu nhiên, các cấu hình còn lại trong bảng dùng trọng số khởi tạo ImageNet.

| Mã | Kiến trúc hoặc thay đổi | Kvasir-test | ClinicDB | ColonDB | ETIS | Gộp ngoài | Báo động giả |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | U-Net / RegNetX-800MF | 0,860 | 0,782 | 0,660 | 0,478 | 0,693 | 36,9% |
| P2 | Khởi tạo ngẫu nhiên | 0,556 | 0,456 | 0,279 | 0,293 | 0,372 | 93,1% |
| P3 | Mô hình tham chiếu | 0,850 | 0,814 | 0,673 | 0,584 | 0,731 | 63,3% |
| P4 | Biến đổi màu ngẫu nhiên | 0,859 | 0,812 | 0,687 | 0,614 | 0,739 | 72,2% |
| P5 | Trao đổi màu Lab | 0,861 | 0,812 | 0,684 | 0,578 | 0,732 | 68,2% |
| P6 | Thích nghi miền Fourier (FDA) | 0,857 | 0,793 | 0,662 | 0,553 | 0,712 | 65,3% |
| P7 | Tích chập ngẫu nhiên (RandConv) | 0,849 | 0,803 | 0,697 | 0,555 | 0,728 | 88,7% |
| P8 | DeepLabV3+ / RegNetX-800MF | 0,843 | 0,781 | 0,632 | 0,454 | 0,679 | 38,2% |

- **mDice** là trung bình Dice theo ảnh. Điểm 1 biểu thị hai vùng trùng khớp hoàn toàn. Cột gộp ngoài tính trên 1.188 ảnh của ClinicDB, ColonDB và ETIS, nên bộ nhiều ảnh có trọng số lớn hơn.
- **Báo động giả** là tỷ lệ khung không có polyp mà diện tích dự đoán vượt 0,1% diện tích ảnh. Cột này tính trên 450 khung ở ngưỡng nhị phân 0,5. Giá trị thấp hơn là tốt hơn.
- **Độ nhạy theo polyp** tính một polyp được phát hiện khi IoU đạt ít nhất 0,5. Trên ETIS, P3 phát hiện 22/68 polyp nhỏ dưới 1% diện tích ảnh và 48/50 polyp lớn trên 5%. Xem [bảng theo kích thước](KETQUA/reports/error_analysis/by_size.csv) và [các trường hợp lỗi](KETQUA/reports/error_analysis/worst_cases.csv).

### Các so sánh chính

Nhóm so sánh hai mô hình trên cùng ảnh, lấy mẫu lại theo cụm để ước lượng khoảng tin cậy 95% và dùng phép kiểm định hoán dấu theo cụm. Giá trị p được hiệu chỉnh Holm cho năm so sánh trong mỗi tập. Bảng dưới lấy từ [kết quả gộp ngoài](KETQUA/reports/reduced_scale/planned.csv), gồm 55 cụm.

| Hiệu mDice | Chênh lệch | Khoảng tin cậy 95% | p sau hiệu chỉnh |
| --- | ---: | --- | ---: |
| P3 − P1 | +0,038 | [0,021 đến 0,058] | < 0,001 |
| P3 − P8 | +0,052 | [0,036 đến 0,069] | < 0,001 |
| P3 − P2 | +0,358 | [0,305 đến 0,406] | < 0,001 |
| P5 − P3 | +0,001 | [−0,009 đến 0,014] | 0,821 |
| P5 − P4 | −0,007 | [−0,020 đến 0,006] | 0,731 |

Chênh lệch lớn nhất trong năm so sánh đến từ việc dùng trọng số ImageNet cho cùng kiến trúc FPN / MiT-B0. Trao đổi màu Lab chỉ thay đổi mDice khoảng 0,001 so với P3. P4 có điểm gộp cao nhất trong bảng, nhưng năm phép so sánh trên chưa kiểm định trực tiếp P4 với P3.

### Hai kiểm tra về độ tin cậy

**Rò rỉ giữa các khung video.** Trong [E9](KETQUA/reports/e9_leakage_summary.json), nhóm huấn luyện P9 theo hai cách chia ClinicDB, mỗi cách ba phần. Chia ngẫu nhiên từng khung cho Dice 0,873, còn chia theo chuỗi cho 0,823. Chênh lệch 0,050 có khoảng tin cậy 95% từ 0,031 đến 0,070. Các khung liền nhau có thể rất giống nhau, khiến cách chia ngẫu nhiên cho điểm cao hơn.

**Dấu hiệu từ thiết bị.** P3N học thêm 300 khung không có polyp. Trên 150 khung giữ riêng, tỷ lệ báo động giả của P3N tăng từ 0% lên 26% khi ô xanh ở góc ảnh được tô đen. Nhóm thử P3NM với thao tác đồng nhất màu góc ảnh ngay khi huấn luyện. Kết quả này cho thấy cần kiểm tra mức độ mô hình dựa vào đặc điểm của thiết bị. Xem [thí nghiệm che góc ảnh](KETQUA/reports/masked_negatives.json) và [bảng so sánh từng thay đổi](KETQUA/reports/ablation/ablation.csv).

**Giới hạn.** Bảng chính dùng một seed và ảnh 160 × 160 pixel. Chỉ P3 và P5 có thêm seed 123 trong [bảng tổng hợp nhiều seed](KETQUA/reports/reduced_scale/seed_means.csv). Một số chuỗi video được tái dựng từ ảnh. Khi diễn giải kết quả, cần tính đến cả độ bất định của cách gom cụm và khác biệt giữa các nguồn ảnh.

## Chạy bằng Python

Các lệnh dưới đây dành cho macOS hoặc Linux. Bắt đầu tại thư mục chứa README này, nơi có `MANGUON/`, `DULIEU/` và `CHECKPOINT/`. Dùng Python 3.11 theo [môi trường Conda](MANGUON/environment.yml) hoặc tạo môi trường riêng bằng `venv`.

```bash
cd MANGUON
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export POLYP_CKPT_DIR="$PWD/../CHECKPOINT"
```

Biến `POLYP_CKPT_DIR` trỏ đến thư mục trọng số đi kèm. Đặt lại biến này nếu mở Terminal mới. Các lệnh tiếp theo chạy từ `MANGUON/` trong môi trường đã kích hoạt.

### Suy luận với trọng số có sẵn

Để mở [ứng dụng Gradio](MANGUON/app/app.py) trên máy, chạy lệnh sau. Dùng **Ctrl+C** để dừng trước khi chạy lệnh khác trong cùng Terminal.

```bash
python -m app.app --inbrowser
```

Để xử lý cả thư mục ảnh mẫu bằng [mã dự đoán hàng loạt](MANGUON/scripts/predict.py), chạy lệnh sau.

```bash
python scripts/predict.py --ckpt P3_seed42 --input ../DEMO/data_mau/kvasir_seg/anh --output ../du_doan_P3 --threshold 0.5 --overlay
```

Thư mục `du_doan_P3/` sẽ chứa mặt nạ PNG, ảnh chồng vùng dự đoán `*_overlay.jpg` và `predictions.csv` ghi phần trăm diện tích dự đoán, số vùng và xác suất lớn nhất. Có thể thay `P3_seed42` bằng `P1_seed42`, `P2_seed42` hoặc `P5_seed42`.

**Vì sao điểm trên demo khác báo cáo?** Bốn [checkpoint](CHECKPOINT/) được đóng gói từ lần huấn luyện lại. Ví dụ, [P3 đi kèm demo](CHECKPOINT/P3_seed42.json) đạt mDice 0,846 trên Kvasir-test, còn lần chạy trong báo cáo đạt 0,850. Xem [bảng đối chiếu hai lần chạy](KETQUA/reports/reproduction/reproduction.csv) và [kết quả đánh giá checkpoint](CHECKPOINT/danh_gia/).

## Huấn luyện lại

[run_all.py](MANGUON/run_all.py) tìm dữ liệu trong `../du_lieu`. Gói nộp bài dùng tên `../DULIEU`. Từ `MANGUON/`, tạo liên kết đến thư mục dữ liệu nếu chưa có, rồi kiểm tra môi trường và dữ liệu.

```bash
[ -e ../du_lieu ] || ln -s DULIEU ../du_lieu
python run_all.py --giai_doan moi_truong du_lieu
```

Bước này chạy kiểm thử độ đo và thống kê, tạo bản Kvasir-SEG có cạnh dài tối đa 384 pixel, đối chiếu MD5 của ảnh với chỉ mục và kiểm tra SHA-256 của các tệp chia tập. Ảnh 384 pixel là bản trung gian trước khi đưa vào mô hình.

| Mục đích | Lệnh trong `MANGUON/` | Cấu hình |
| --- | --- | --- |
| Kiểm tra quy trình | `python run_all.py --nhanh` | [64 × 64 pixel, 1 epoch](MANGUON/configs/kiem_thu_nhanh.yaml) |
| Chạy theo quy mô báo cáo | `python run_all.py` | [160 × 160 pixel, tối đa 12 epoch, seed 42](MANGUON/configs/quy_mo_thu_nho.yaml) |
| Chọn nơi lưu khác | `python run_all.py --ket_qua ../lan_chay_moi` | Tách kết quả lần mới để đối chiếu |

Ở quy mô báo cáo, nhóm dùng batch 8, AdamW với tốc độ học ban đầu 0,0002, [hàm mất mát BCE kết hợp Dice mềm](MANGUON/src/losses.py) và dừng sớm theo Dice xác thực sau 5 epoch không cải thiện. Lần đầu có thể cần Internet để tải trọng số ImageNet. [Thiết kế gốc](MANGUON/configs/base.yaml) đặt 352 × 352 pixel và tối đa 100 epoch. Lệnh mặc định của `run_all.py` áp dụng cấu hình thu nhỏ.

<details>
<summary>Tám giai đoạn của run_all.py và cách xem kết quả</summary>

| Giai đoạn | Công việc |
| --- | --- |
| `moi_truong` | Kiểm tra thư viện, thiết bị, độ đo và các hàm thống kê. |
| `du_lieu` | Chuẩn bị ảnh, kiểm tra cặp ảnh và nhãn, đối chiếu mã băm. |
| `huan_luyen` | Huấn luyện P1–P8 theo [cấu hình thí nghiệm](MANGUON/configs/experiments.yaml). |
| `khung_am_tinh` | Huấn luyện P3N và P3NM với ảnh không có polyp. |
| `e9` | Chạy P9 với cách chia theo chuỗi và theo khung ngẫu nhiên. |
| `danh_gia` | Đánh giá các mô hình đã huấn luyện và ghi kết quả từng ảnh. |
| `phan_tich` | Tổng hợp thống kê, phân tích màu, độ bền, lỗi và báo động giả. |
| `tong_hop` | Tạo bảng kết quả trong `TOM_TAT.md`. |

Kết quả mới nằm trong `../ket_qua_chay_nhanh/` hoặc `../ket_qua/`. Theo dõi `nhat_ky_run_all.txt` trong thư mục đầu ra. Mã có thể bỏ qua bước huấn luyện đã hoàn tất hoặc tiếp tục từ `last.pt`. Tùy chọn `--tu_dau` xóa thư mục kết quả đã chọn trước khi chạy.

</details>

### Notebook và đường dẫn

| Notebook | Mục đích |
| --- | --- |
| [Demo checkpoint](MANGUON/notebooks/demo_checkpoint_va_ket_qua.ipynb) | Nạp trọng số, dự đoán trên ảnh mẫu và xem lại kết quả tham chiếu. |
| [Google Colab](MANGUON/notebooks/colab_chay_tren_gpu.ipynb) | Gọi quy trình huấn luyện trên GPU của Colab và đối chiếu kết quả. |
| [Kaggle trong gói mã nguồn](MANGUON/notebooks/kaggle_thiet_ke_day_du.ipynb) | Xem thiết kế thí nghiệm đầy đủ cùng danh sách đầu vào cần gắn trên Kaggle. |

Một số ô trong notebook demo và Colab dùng tên của gói cũ. Đặt `ROOT` trỏ tới thư mục đồ án sau khi giải nén và đối chiếu các đường dẫn sau trước khi chạy.

| Tên trong mã hoặc notebook | Thư mục trong gói nộp |
| --- | --- |
| `ma_nguon` | [MANGUON](MANGUON/) |
| `du_lieu` | [DULIEU](DULIEU/) |
| `checkpoints` | [CHECKPOINT](CHECKPOINT/) |
| `ket_qua_tham_chieu` | [KETQUA](KETQUA/) |

Giữ `ket_qua` làm nơi ghi kết quả mới. Nếu chạy Colab, tạo liên kết `du_lieu` sau khi giải nén vì `run_all.py` tự xác định đường dẫn này.

## Đối chiếu báo cáo và nhật ký

[Hồ sơ báo cáo](BAOCAO/) gồm bản PDF và [mã nguồn LaTeX](BAOCAO/SOURCE_BAOCAO.zip). Chương 3 trình bày dữ liệu và kiểm soát rò rỉ, chương 4 mô tả phương pháp, chương 5 phân tích kết quả, chương 6–7 thảo luận giới hạn và hướng phát triển.

| Nội dung cần kiểm tra | Minh chứng |
| --- | --- |
| Phân công và tiến độ | [Sổ theo dõi 9 trang tính](CAPNHATIENDO/09.CAPNHATTIENDO.xlsx), gồm nhật ký hạng mục, huấn luyện, đánh giá và nghiệm thu |
| Lần chạy P3 | [Cấu hình và môi trường](KETQUA/runs/P3/seed42/summary.json) · [Log theo epoch](KETQUA/runs/P3/seed42/log.csv) · [Kết quả từng ảnh ETIS](KETQUA/runs/P3/seed42/eval_etis.csv) |
| Kiểm soát đánh giá | [Nhật ký đánh giá tập kiểm tra](KETQUA/TEST_EVALUATED.txt) · [Mã tính độ đo](MANGUON/src/metrics.py) · [Kiểm định thống kê](MANGUON/src/stats.py) |
| Phân tích bổ sung | [Chuẩn hóa màu](KETQUA/reports/color/counterfactual.csv) · [Độ bền trước biến đổi ảnh](KETQUA/reports/robustness/shift_curves.csv) · [Đặc trưng theo nguồn](KETQUA/reports/feature_domain/summary.json) |
| Tài liệu và trình bày | [Tài liệu tham khảo](TAILIEUTHAMKHAO/TaiLieuThamKhao.md) · [Slide và poster](SLIDE_POSTER/) |

## Thành viên thực hiện

| Thành viên | MSSV | Phần việc |
| --- | --- | --- |
| Nguyễn Quốc Kỳ · Nhóm trưởng | 3123580020 | Điều phối, quản lý và chia tập dữ liệu, thực hiện E9 và phân tích màu |
| Nguyễn Hiếu Ngân | 3123580027 | Cài đặt mô hình, tăng cường dữ liệu, huấn luyện và quản lý kết quả |
| Nguyễn Đức Quang | 3123580037 | Cài đặt độ đo và kiểm định thống kê, tổng hợp kết quả, xây dựng demo và biên soạn báo cáo |

[Trở về trang học phần](../README.md) · [Xem nhật ký GitHub](../NHAT_KY_GITHUB.md)
