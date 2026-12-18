# Tổng quát hóa liên trung tâm của phân đoạn polyp đại tràng khi huấn luyện từ một nguồn duy nhất

**Đồ án cuối kỳ môn Học sâu · Nhóm 17 · Trường Đại học Sài Gòn**  
Khoa Toán – Ứng dụng · Khoa học dữ liệu DDU1231 · Giảng viên hướng dẫn **TS. Đỗ Như Tài**

[**Mở notebook trên Kaggle**](https://www.kaggle.com/code/kquc123/notebookmain/notebook) · [Báo cáo PDF](BAOCAO/BaoCao.pdf) · [Slide](SLIDE_POSTER/Nhom17_Slide_Beamer.pdf) · [Poster](SLIDE_POSTER/Nhom17_Poster.pdf) · [Video demo](DEMO/VIDEO_DEMO.mp4) · [Nhật ký GitHub](../NHAT_KY_GITHUB.md)

Mô hình đã học trên ảnh nội soi từ một nguồn sẽ phân đoạn polyp chính xác đến đâu khi chuyển sang nguồn ảnh khác? Nhóm huấn luyện tám cấu hình trên cùng 800 ảnh Kvasir-SEG, sau đó đánh giá trên 1.188 ảnh từ ba bộ dữ liệu ngoài. Nhóm kiểm tra riêng ảnh không có polyp để đo mức độ báo động giả.

**Kết quả chính.** Trong lần chạy dùng cho báo cáo, mô hình tham chiếu P3 đạt mDice 0,850 trên Kvasir-test, 0,731 trên ba tập ngoài gộp lại và 0,584 trên ETIS. Trên 450 khung không có polyp, P3 báo động giả ở 63,3% số khung, so với 36,9% của P1. Khi nhóm huấn luyện lại để đóng gói demo, thứ hạng P1 và P3 trên tập gộp ngoài đảo chiều. Vì vậy, cần đọc kết quả cùng với cấu hình và lần chạy tương ứng.

> Đồ án phục vụ học tập và nghiên cứu. Các mô hình chưa được thẩm định lâm sàng. Không dùng kết quả demo để chẩn đoán hoặc quyết định điều trị.

## Bắt đầu từ đâu?

| Mục đích | Tài liệu hoặc thao tác |
| --- | --- |
| Xem mô hình hoạt động | [Video](DEMO/VIDEO_DEMO.mp4) hoặc [demo ngoại tuyến](#demo-ngoại-tuyến) |
| Kiểm tra số liệu báo cáo | [Bảng kết quả](#kết-quả-thực-nghiệm) · [So sánh thống kê](KETQUA/reports/reduced_scale/planned.csv) · [Kết quả từng ảnh](KETQUA/runs/) |
| Thử mô hình với ảnh mới | [Chạy bằng Python](#chạy-bằng-python) với trọng số có sẵn |
| Huấn luyện lại | [Quy trình thực nghiệm](#huấn-luyện-lại) · [Mã nguồn](MANGUON/README.md) |
| Theo dõi công việc của nhóm | [Đề cương](../Nhom17_PhanDoanPolypDaiTrang_Proposal.pdf) · [Bảng tiến độ](CAPNHATIENDO/09.CAPNHATTIENDO.xlsx) · [Nhật ký commit](../NHAT_KY_GITHUB.md) |

[Câu hỏi nghiên cứu](#câu-hỏi-nghiên-cứu) · [Dữ liệu](#dữ-liệu-và-cách-chia-tập) · [Thiết kế](#thiết-kế-thực-nghiệm) · [Kết quả](#kết-quả-thực-nghiệm) · [Hai lần chạy](#đối-chiếu-hai-lần-huấn-luyện) · [Hồ sơ](#đối-chiếu-báo-cáo-và-nhật-ký)

## Câu hỏi nghiên cứu

Trong phân đoạn nhị phân, mô hình gán cho mỗi điểm ảnh một xác suất thuộc vùng polyp. Nhóm chuyển bản đồ xác suất thành mặt nạ ở ngưỡng 0,5 rồi so sánh với nhãn chuẩn. Với mỗi tập ngoài, khoảng cách tổng quát hóa được tính bằng mDice trên Kvasir-test trừ mDice trên tập đó.

[Chương 1 của báo cáo](BAOCAO/BaoCao.pdf) đặt ra năm câu hỏi. Các mã dưới đây theo cách đánh số trong báo cáo. C1–C5 là năm so sánh chính. Nhóm xem xét riêng rò rỉ, mức phục hồi sau chuẩn hóa màu và các kiểu lỗi.

| Câu hỏi | Giả thuyết hoặc đại lượng cần kiểm tra | Cách kiểm tra ở quy mô thu nhỏ |
| --- | --- | --- |
| RQ1 · Chia dữ liệu video | Điểm Dice thay đổi bao nhiêu khi các khung cùng chuỗi có thể nằm ở hai tập? | So sánh hai cách chia ClinicDB trong E9 và đối chiếu độ rộng khoảng tin cậy theo ảnh với theo cụm. |
| RQ2 · Kiến trúc và tiền huấn luyện | H1 dự đoán FPN/MiT đạt Dice ngoài miền cao hơn hai kiến trúc CNN. H2 dự đoán lợi ích từ ImageNet lớn hơn ở ngoài miền. | C1 và C2 so sánh P3 với P1 và P8. C3 so sánh P3 với P2 trong và ngoài miền. |
| RQ3 · Tăng cường màu | H3b dự đoán trao đổi màu Lab tốt hơn cả cấu hình gốc và rung màu thông thường. | C4 và C5 so sánh P5 với P3 và P4. P6 và P7 là đối chứng bổ sung. |
| RQ4 · Màu toàn cục | H3a dự đoán màu càng xa phân bố nguồn thì Dice càng thấp và chuẩn hóa màu sẽ khôi phục một phần khoảng cách. | Hồi quy có kiểm soát kích thước polyp, sau đó so sánh P3 trên cùng ảnh trước và sau chuẩn hóa. |
| RQ5 · Trường hợp thất bại | Khi nào mô hình bỏ sót polyp hoặc dự đoán có polyp trên ảnh âm tính? | Phân tích theo kích thước, kiểu lỗi và thử thay đổi dấu hiệu thiết bị trên góc ảnh. |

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

### Kiểm tra trùng lặp và đơn vị phân tích

- [Kvasir-SEG](DULIEU/splits/kvasir_split.csv) có 996 cụm trên 1.000 ảnh. Đối chiếu cột `cluster` với `split` cho thấy không cụm nào xuất hiện ở nhiều phần. Seed chia tập là 20240601, tách biệt với seed huấn luyện.
- Ba tập ngoài gồm [29 chuỗi ClinicDB](DULIEU/splits/clusters_clinicdb.csv), [9 cụm ColonDB](DULIEU/splits/clusters_colondb.csv) và [17 cụm ETIS](DULIEU/splits/clusters_etis.csv). Các cụm tái dựng giúp xử lý sự phụ thuộc giữa ảnh, nhưng không xác nhận danh tính bệnh nhân.
- [Kết quả kiểm tra dữ liệu](KETQUA/reports/data_check.json) ghi nhận 34 cặp trùng MD5 trong ColonDB và 3 cặp trong ETIS. [Danh sách Kvasir-Sessile](DULIEU/data/kvasir_sessile_ids.txt) gồm 196 mã ảnh thuộc Kvasir-SEG, dùng để phân tích nhóm polyp không cuống.
- HyperKvasir có 428 cụm. Ba lớp `bbps-2-3`, `cecum` và `retroflex-rectum` đóng góp mỗi lớp 150 khung. Xem [phân bố lớp](DULIEU/splits/negatives_split.csv) và [thống kê cụm](KETQUA/reports/clusters_summary.json).

## Thiết kế thực nghiệm

Các bảng kết quả chính dùng cấu hình P trong lần chạy thu nhỏ. Cấu hình E mô tả thiết kế đầy đủ để tham khảo khi có thêm tài nguyên. Tên E9 cũng được dùng cho thư mục lưu thí nghiệm rò rỉ chạy bằng P9.

| Thành phần | Thiết kế đầy đủ | Lần chạy chính trong báo cáo |
| --- | --- | --- |
| U-Net và DeepLabV3+ | E1 dùng ResNet-34, E8 dùng ResNet-50 | P1 và P8 dùng RegNetX-800MF |
| FPN | MiT-B2 | MiT-B0 |
| Ảnh đầu vào và số ảnh mỗi lô | 352 × 352, lô 16 | 160 × 160, lô 8 |
| Số epoch tối đa và số epoch chờ dừng sớm | 100 và 15 | 12 và 5 |
| Tốc độ học | Chọn trong 0,00005, 0,0002 và 0,0008 | Khởi đầu 0,0002, điều chỉnh theo lịch cosine |
| Seed chính | 42, 123, 2024 | 42 cho bảng chính, thêm 123 cho P3 và P5 trong phân tích bổ sung |
| Thí nghiệm E9 | 5 phần, 60 epoch | 3 phần, tối đa 12 epoch mỗi lần huấn luyện |

**Cách đọc log.** P3 đã chạy đủ 12 epoch, đánh số từ 0 đến 11. Mô hình đạt Dice xác thực cao nhất tại dòng `epoch = 9`. Tham số `patience = 5` quy định thời gian chờ khi điểm xác thực không cải thiện. Xem [log P3](KETQUA/runs/P3/seed42/log.csv), [tóm tắt P3](KETQUA/runs/P3/seed42/summary.json) và [lịch tốc độ học](MANGUON/src/train.py).

[Cấu hình gốc](MANGUON/configs/base.yaml) · [Cấu hình thu nhỏ](MANGUON/configs/quy_mo_thu_nho.yaml) · [Định nghĩa các mô hình](MANGUON/configs/experiments.yaml)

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

### RQ2 và RQ3 · Kiến trúc, tiền huấn luyện và tăng cường màu

Nhóm so sánh hai mô hình trên cùng ảnh, lấy mẫu lại theo cụm để ước lượng khoảng tin cậy 95% và dùng phép kiểm định hoán dấu theo cụm. Giá trị p được hiệu chỉnh Holm cho năm so sánh trong mỗi tập. Bảng dưới lấy từ [kết quả gộp ngoài](KETQUA/reports/reduced_scale/planned.csv), gồm 55 cụm.

| Hiệu mDice | Chênh lệch | Khoảng tin cậy 95% | p sau hiệu chỉnh |
| --- | ---: | --- | ---: |
| P3 − P1 | +0,038 | [0,021 đến 0,058] | < 0,001 |
| P3 − P8 | +0,052 | [0,036 đến 0,069] | < 0,001 |
| P3 − P2 | +0,358 | [0,305 đến 0,406] | < 0,001 |
| P5 − P3 | +0,001 | [−0,009 đến 0,014] | 0,821 |
| P5 − P4 | −0,007 | [−0,020 đến 0,006] | 0,731 |

[Mã phân tích](MANGUON/src/analysis/reduced_scale.py) dùng 10.000 lần bootstrap theo cụm, phân tầng theo bộ dữ liệu khi gộp. [Phép hoán dấu](MANGUON/src/stats.py) xét hết các khả năng khi có tối đa 15 cụm và dùng 20.000 lượt lấy mẫu khi số cụm lớn hơn. Trên ColonDB, khoảng tin cậy theo cụm của hiệu P3 − P2 rộng gấp 4,07 lần khoảng tính theo từng ảnh. [Bảng phân tích bổ sung](KETQUA/reports/journal/core.csv) cho phép đối chiếu các cách ước lượng.

Chênh lệch lớn nhất trong năm so sánh đến từ việc dùng trọng số ImageNet cho cùng kiến trúc FPN / MiT-B0. Trao đổi màu Lab chỉ thay đổi mDice khoảng 0,001 so với P3. P4 có điểm gộp cao nhất trong bảng, nhưng năm phép so sánh trên chưa kiểm định trực tiếp P4 với P3.

**Diễn giải H2.** Lợi ích quan sát được của tiền huấn luyện là +0,294 trên Kvasir-test và +0,358 trên tập gộp ngoài. C3 kiểm định riêng hiệu P3 − P2 ở từng tập. Hai ước lượng này chưa đủ để kết luận phần chênh lệch giữa hai mức tăng có ý nghĩa thống kê. Ngân sách 12 epoch cũng có thể làm bất lợi cho mô hình khởi tạo ngẫu nhiên.

**Kiểm định tương đương.** Theo chương 5 của [báo cáo](BAOCAO/BaoCao.pdf), với biên ±0,02 Dice, phương pháp hai kiểm định một phía (TOST) cho kết quả tương đương trên tập gộp đối với C4 và C5. Nhóm chọn biên sau khi xem số liệu. Biên nhỏ nhất được dữ liệu hỗ trợ lần lượt là 0,012 và 0,019. Kết luận trên tập gộp không áp dụng đồng loạt cho từng bộ.

### RQ4 · Chuẩn hóa màu khôi phục được bao nhiêu?

Nhóm giữ nguyên mô hình P3 và điều chỉnh thống kê màu Lab của ảnh đích theo miền nguồn. Tỷ lệ phục hồi R bằng phần tăng mDice sau chuẩn hóa chia cho khoảng cách ban đầu giữa Kvasir-test và tập đích. R âm nghĩa là điểm giảm sau chuẩn hóa.

| Tập đích | mDice gốc | Sau chuẩn hóa | R | Khoảng tin cậy 95% của R |
| --- | ---: | ---: | ---: | --- |
| ClinicDB | 0,814 | 0,809 | −0,150 | [−1,479 đến 1,244] |
| ColonDB | 0,673 | 0,686 | 0,075 | [−0,116 đến 0,222] |
| ETIS | 0,584 | 0,584 | 0,001 | [−0,149 đến 0,143] |

Các tỷ lệ được tính trước khi làm tròn mDice. Mức phục hồi ước lượng cao nhất là khoảng 7,5% ở ColonDB. Cả ba khoảng tin cậy đều chứa 0. Trong mô hình hồi quy của P3, hệ số khoảng cách màu là −0,022 với p = 0,167. Kết quả chưa cho thấy màu toàn cục giải thích phần lớn suy giảm hiệu năng.

[Dữ liệu trước và sau chuẩn hóa](KETQUA/reports/color/counterfactual.csv) · [Hồi quy](KETQUA/reports/color/regression.csv) · [Phân tích theo ảnh](KETQUA/reports/color/per_image.csv)

### RQ1 · Ảnh hưởng của cách chia video

**Rò rỉ giữa các khung video.** Trong [E9](KETQUA/reports/e9_leakage_summary.json), nhóm huấn luyện P9 theo hai cách chia ClinicDB, mỗi cách ba phần. Chia ngẫu nhiên từng khung cho Dice 0,873, còn chia theo chuỗi cho 0,823. Chênh lệch 0,050 có khoảng tin cậy 95% từ 0,031 đến 0,070. Các khung liền nhau có thể rất giống nhau, khiến cách chia ngẫu nhiên cho điểm cao hơn.

### RQ5 · Báo động giả và bỏ sót polyp

**Dấu hiệu từ thiết bị.** P3N học thêm 300 khung không có polyp. Trên 150 khung giữ riêng, tỷ lệ báo động giả của P3N tăng từ 0% lên 26% khi ô xanh ở góc ảnh được tô đen. Nhóm thử P3NM với thao tác đồng nhất màu góc ảnh ngay khi huấn luyện. Kết quả này cho thấy cần kiểm tra mức độ mô hình dựa vào đặc điểm của thiết bị. Xem [thí nghiệm che góc ảnh](KETQUA/reports/masked_negatives.json) và [bảng so sánh từng thay đổi](KETQUA/reports/ablation/ablation.csv).

| Mô hình | Báo động giả trên 150 khung gốc | Sau khi tô đen ô xanh |
| --- | ---: | ---: |
| P3 | 64,7% | 64,7% |
| P3N | 0,0% | 26,0% |
| P3NM | 15,3% | 9,3% |

Hai cột trên dùng cùng 150 khung giữ riêng. Trên ảnh **có polyp**, P3NM trả về mặt nạ rỗng ở 18,7% ảnh ColonDB và 21,9% ảnh ETIS, so với 5,0% và 6,1% của P3. Đánh giá riêng báo động giả sẽ bỏ qua sự đánh đổi này. Xem thêm [phân loại lỗi](KETQUA/reports/error_analysis/taxonomy.csv) và [ảnh hưởng của ngưỡng](KETQUA/reports/negatives_threshold_tradeoff.csv).

## Đối chiếu hai lần huấn luyện

Bốn mô hình trong demo có kết quả đánh giá riêng. Bảng dưới đặt hai lần chạy cạnh nhau trên cùng ba bộ ngoài và 450 khung âm tính.

| Mô hình | mDice gộp trong báo cáo | mDice gộp khi chạy lại | Báo động giả trong báo cáo | Báo động giả khi chạy lại |
| --- | ---: | ---: | ---: | ---: |
| P1 | 0,693 | 0,744 | 36,9% | 51,1% |
| P2 | 0,372 | 0,375 | 93,1% | 95,3% |
| P3 | 0,731 | 0,739 | 63,3% | 71,1% |
| P5 | 0,732 | 0,741 | 68,2% | 62,2% |

Trong lần chạy lại, P1 cao hơn P3 khoảng 0,005 mDice. Khoảng tin cậy 95% của hiệu P1 − P3 là [−0,014 đến 0,023]. Ưu thế ban đầu của P3 so với P1 không lặp lại rõ ràng. Bộ checkpoint đi kèm không có P8 nên bảng này chỉ đối chiếu bốn mô hình đã đóng gói.

[Nguồn P3 chạy lại](KETQUA/reports/reproduction/ablation_retrained/ablation_meta.json) · [Nguồn P1, P2 và P5 chạy lại](KETQUA/reports/reproduction/ablation_retrained/ablation.csv) · [Đối chiếu theo tập](KETQUA/reports/reproduction/reproduction.csv)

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

## Cấu trúc thư mục đồ án

| Thư mục | Nội dung và tệp nên mở trước |
| --- | --- |
| [BAOCAO](BAOCAO/) | [Báo cáo](BAOCAO/BaoCao.pdf) và mã nguồn LaTeX gồm `main.tex`, bảy chương, phụ lục và tài liệu tham khảo. |
| [CAPNHATIENDO](CAPNHATIENDO/) | [Bảng tiến độ](CAPNHATIENDO/09.CAPNHATTIENDO.xlsx) ghi phân công, nhật ký thực nghiệm và nghiệm thu. |
| [CHECKPOINT](CHECKPOINT/) | Mỗi bộ trọng số PyTorch `.pt` có tệp `.json` cùng tên ghi kiến trúc, ngưỡng, mã SHA-256 và điểm đánh giá. |
| [DEMO](DEMO/) | [Hướng dẫn](DEMO/README.md), giao diện HTML, mô hình ONNX, ảnh mẫu và video. |
| [DULIEU](DULIEU/) | [Ảnh và nhãn](DULIEU/data/raw/), chỉ mục, mã băm và [cách chia tập](DULIEU/splits/). |
| [KETQUA](KETQUA/) | [Kết quả từng lần chạy](KETQUA/runs/) và [phân tích tổng hợp](KETQUA/reports/). |
| [MANGUON](MANGUON/) | [Chương trình điều phối](MANGUON/run_all.py), [mã mô hình](MANGUON/src/), [kiểm thử](MANGUON/tests/), notebook và ứng dụng Gradio. |
| [SLIDE_POSTER](SLIDE_POSTER/) | [Slide thuyết trình](SLIDE_POSTER/Nhom17_Slide_Beamer.pdf) và [poster](SLIDE_POSTER/Nhom17_Poster.pdf). |
| [TAILIEUTHAMKHAO](TAILIEUTHAMKHAO/) | [Danh mục tài liệu](TAILIEUTHAMKHAO/TaiLieuThamKhao.md) về dữ liệu, mô hình và phương pháp nghiên cứu. |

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
