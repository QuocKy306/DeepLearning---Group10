# Tổng quát hóa liên trung tâm trong phân đoạn polyp đại tràng

**Kiểm soát rò rỉ theo chuỗi video · Suy luận thống kê theo cụm · Can thiệp màu Lab**

<p align="center">
  <strong>Đồ án cuối kỳ – Học phần Học sâu (Deep Learning)</strong><br>
  Nhóm 17 · DDU1231 · Lớp Khoa học dữ liệu · Khoa Toán ứng dụng<br>
  Trường Đại học Sài Gòn
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Task-Polyp%20Segmentation-blue" alt="Task">
  <img src="https://img.shields.io/badge/Training%20Domain-Kvasir--SEG-green" alt="Training domain">
  <img src="https://img.shields.io/badge/Evaluation-External%20Domains-orange" alt="External evaluation">
  <img src="https://img.shields.io/badge/Status-Research%20Prototype-lightgrey" alt="Research prototype">
</p>

[**Mở notebook trên Kaggle**](https://www.kaggle.com/code/kquc123/notebookmain/notebook) · [Báo cáo PDF](BAOCAO/BaoCao.pdf) · [Slide](SLIDE_POSTER/Nhom17_Slide_Beamer.pdf) · [Poster](SLIDE_POSTER/Nhom17_Poster.pdf) · [Video demo](DEMO/VIDEO_DEMO.mp4) · [Nhật ký GitHub](../NHAT_KY_GITHUB.md)

> Đồ án phục vụ học tập và nghiên cứu. Các mô hình chưa được thẩm định lâm sàng. Không dùng kết quả demo để chẩn đoán hoặc quyết định điều trị.

---

## Mục lục

1. [Tổng quan](#1-tổng-quan)
2. [Bối cảnh và vấn đề khoa học](#2-bối-cảnh-và-vấn-đề-khoa-học)
3. [Mục tiêu, câu hỏi nghiên cứu và giả thuyết](#3-mục-tiêu-câu-hỏi-nghiên-cứu-và-giả-thuyết)
4. [Dữ liệu và kiểm toán rò rỉ](#4-dữ-liệu-và-kiểm-toán-rò-rỉ)
5. [Thiết kế thực nghiệm](#5-thiết-kế-thực-nghiệm)
6. [Phương pháp thống kê](#6-phương-pháp-thống-kê)
7. [Kết quả thực nghiệm quy mô thu nhỏ](#7-kết-quả-thực-nghiệm-quy-mô-thu-nhỏ)
8. [Diễn giải và giới hạn](#8-diễn-giải-và-giới-hạn)
9. [Cấu trúc repository](#9-cấu-trúc-repository)
10. [Cài đặt và chuẩn bị dữ liệu](#10-cài-đặt-và-chuẩn-bị-dữ-liệu)
11. [Chạy thí nghiệm](#11-chạy-thí-nghiệm)
12. [Suy luận và ứng dụng demo](#12-suy-luận-và-ứng-dụng-demo)
13. [Tái lập, kiểm soát tập kiểm tra và quản lý kết quả](#13-tái-lập-kiểm-soát-tập-kiểm-tra-và-quản-lý-kết-quả)
14. [Quy tắc báo cáo tối thiểu](#14-quy-tắc-báo-cáo-tối-thiểu)
15. [Nhóm thực hiện và học phần](#15-nhóm-thực-hiện-và-học-phần)
16. [Tài liệu và nguồn dữ liệu](#16-tài-liệu-và-nguồn-dữ-liệu)

---

## 1. Tổng quan

Mô hình đã học trên ảnh nội soi từ một nguồn sẽ phân đoạn polyp chính xác đến đâu khi chuyển sang nguồn ảnh khác? Nhóm huấn luyện tám cấu hình trên cùng 800 ảnh Kvasir-SEG, sau đó đánh giá trên 1.188 ảnh từ ba bộ dữ liệu ngoài. Nhóm kiểm tra riêng ảnh không có polyp để đo mức độ báo động giả.

**Kết quả chính.** Trong lần chạy dùng cho báo cáo, mô hình tham chiếu P3 đạt mDice 0,850 trên Kvasir-test, 0,731 trên ba tập ngoài gộp lại và 0,584 trên ETIS. Trên 450 khung không có polyp, P3 báo động giả ở 63,3% số khung, so với 36,9% của P1. Khi nhóm huấn luyện lại để đóng gói demo, thứ hạng P1 và P3 trên tập gộp ngoài đảo chiều. Vì vậy, cần đọc kết quả cùng với cấu hình và lần chạy tương ứng.

### Phạm vi thực nghiệm: hai mức thiết kế không được đánh đồng

**Quy mô thu nhỏ đã chạy.** Các thí nghiệm P1–P8 sử dụng ảnh 160 × 160 pixel, tối đa 12 epoch và seed 42 cho bảng chính. Nhóm chạy thêm seed 123 cho P3 và P5. Thí nghiệm E9 dùng P9 trên ClinicDB. Hai biến thể P3N và P3NM khảo sát tác động của việc thêm khung âm tính vào huấn luyện.

**Thiết kế GPU đầy đủ.** [Cấu hình gốc](MANGUON/configs/base.yaml) đặt kích thước ảnh 352 × 352 pixel và tối đa 100 epoch. Bảng ở mục 7 chỉ trình bày các lần chạy thu nhỏ có kết quả lưu trong [KETQUA](KETQUA/).

> Xem [mục 12](#12-suy-luận-và-ứng-dụng-demo) để thử ảnh mẫu hoặc [mục 13](#13-tái-lập-kiểm-soát-tập-kiểm-tra-và-quản-lý-kết-quả) để kiểm tra kết quả theo từng lần chạy.

---

## 2. Bối cảnh và vấn đề khoa học

Trong phân đoạn nhị phân, mô hình gán cho mỗi điểm ảnh một xác suất thuộc vùng polyp. Nhóm chuyển bản đồ xác suất thành mặt nạ ở ngưỡng 0,5 rồi so sánh với nhãn chuẩn. Với mỗi tập ngoài, khoảng cách tổng quát hóa được tính bằng mDice trên Kvasir-test trừ mDice trên tập đó.

Bốn yếu tố ảnh hưởng đến cách diễn giải kết quả khi chuyển từ một trung tâm nội soi sang trung tâm khác.

1. **Nguồn huấn luyện.** Nếu trộn ảnh của trung tâm đích vào tập huấn luyện, kết quả sẽ trả lời một câu hỏi khác với bài toán tổng quát hóa từ một nguồn.
2. **Khung hình gần trùng.** Hai khung liền nhau trong một video có thể chứa cùng một polyp ở góc nhìn gần như giống hệt nhau.
3. **Sự phụ thuộc giữa ảnh.** Nhiều khung hình cùng chuỗi cung cấp ít thông tin độc lập hơn cùng số ảnh từ nhiều chuỗi khác nhau.
4. **Khác biệt ngoại quan.** Màu sắc, độ nét, kích thước polyp và dấu hiệu thiết bị có thể cùng thay đổi giữa các bộ dữ liệu.

### Nguyên tắc nghiên cứu

- Trong so sánh chính P1–P8, nhóm huấn luyện và chọn mô hình trên Kvasir-SEG. Ba bộ ngoài dùng để đánh giá.
- E9 huấn luyện riêng trên ClinicDB để thay đổi cách chia dữ liệu. P3N và P3NM dùng thêm ảnh HyperKvasir. Nhóm báo cáo các thí nghiệm này riêng.
- Khi so sánh mô hình, nhóm ghép kết quả trên cùng ảnh và xét sự phụ thuộc trong từng cụm hoặc chuỗi.
- Đánh giá đồng thời chất lượng mặt nạ trên ảnh có polyp và báo động giả trên ảnh âm tính.

---

## 3. Mục tiêu, câu hỏi nghiên cứu và giả thuyết

[Chương 1 của báo cáo](BAOCAO/BaoCao.pdf) đặt ra năm câu hỏi. Các mã dưới đây theo cách đánh số trong báo cáo. C1–C5 là năm so sánh chính. Nhóm xem xét riêng rò rỉ, mức phục hồi sau chuẩn hóa màu và các kiểu lỗi.

| Câu hỏi | Giả thuyết hoặc đại lượng cần kiểm tra | Cách kiểm tra ở quy mô thu nhỏ |
| --- | --- | --- |
| RQ1 · Chia dữ liệu video | Điểm Dice thay đổi bao nhiêu khi các khung cùng chuỗi có thể nằm ở hai tập? | So sánh hai cách chia ClinicDB trong E9 và đối chiếu độ rộng khoảng tin cậy theo ảnh với theo cụm. |
| RQ2 · Kiến trúc và tiền huấn luyện | H1 dự đoán FPN/MiT đạt Dice ngoài miền cao hơn hai kiến trúc CNN. H2 dự đoán lợi ích từ ImageNet lớn hơn ở ngoài miền. | C1 và C2 so sánh P3 với P1 và P8. C3 so sánh P3 với P2 trong và ngoài miền. |
| RQ3 · Tăng cường màu | H3b dự đoán trao đổi màu Lab tốt hơn cả cấu hình gốc và rung màu thông thường. | C4 và C5 so sánh P5 với P3 và P4. P6 và P7 là đối chứng bổ sung. |
| RQ4 · Màu toàn cục | H3a dự đoán màu càng xa phân bố nguồn thì Dice càng thấp và chuẩn hóa màu sẽ khôi phục một phần khoảng cách. | Hồi quy có kiểm soát kích thước polyp, sau đó so sánh P3 trên cùng ảnh trước và sau chuẩn hóa. |
| RQ5 · Trường hợp thất bại | Khi nào mô hình bỏ sót polyp hoặc dự đoán có polyp trên ảnh âm tính? | Phân tích theo kích thước, kiểu lỗi và thử thay đổi dấu hiệu thiết bị trên góc ảnh. |

### Các giả thuyết được mã hóa trong giao thức

H1 và H2 thuộc RQ2. H3b kiểm tra hiệu quả tăng cường màu trong RQ3. H3a xét mối liên hệ giữa màu toàn cục và hiệu năng trong RQ4. Bảng dưới đối chiếu [thiết kế ban đầu](MANGUON/configs/experiments.yaml) với [mã phân tích thu nhỏ](MANGUON/src/analysis/reduced_scale.py).

| Mã | Thiết kế đầy đủ | Quy mô thu nhỏ | Nội dung |
| --- | --- | --- | --- |
| C1 | E3 − E1 | P3 − P1 | FPN/MiT so với U-Net |
| C2 | E3 − E8 | P3 − P8 | FPN/MiT so với DeepLabV3+ |
| C3 | E3 − E2 | P3 − P2 | Khởi tạo từ ImageNet so với khởi tạo ngẫu nhiên |
| C4 | E5 − E3 | P5 − P3 | Trao đổi màu Lab so với mô hình tham chiếu |
| C5 | E5 − E4 | P5 − P4 | Trao đổi màu Lab so với rung màu |

---

## 4. Dữ liệu và kiểm toán rò rỉ

### 4.1. Các bộ dữ liệu và vai trò

[Chỉ mục dữ liệu](DULIEU/data/index.csv) có **2.698 ảnh**. Một số ảnh xuất hiện trong nhiều bộ, nên con số này không đại diện cho số ca bệnh độc lập.

| Bộ dữ liệu | Số ảnh | Vai trò |
| --- | ---: | --- |
| Kvasir-SEG | 1.000 | Nguồn huấn luyện chính. Chia theo cụm ảnh gần trùng thành 800 ảnh huấn luyện, 100 ảnh xác thực và 100 ảnh kiểm tra. |
| CVC-ClinicDB | 612 | Đánh giá ngoài nguồn. Thí nghiệm E9 dùng riêng 29 chuỗi video tái dựng để kiểm tra rò rỉ. |
| CVC-ColonDB | 380 | Đánh giá ngoài nguồn và đối chiếu ảnh trùng với CVC-300. |
| ETIS-LaribPolypDB | 196 | Đánh giá ngoài nguồn và phân tích độ nhạy theo kích thước polyp. |
| CVC-300 | 60 | Kiểm tra trùng lặp. Loại khỏi kết quả gộp để tránh đếm lại ảnh của ColonDB. |
| HyperKvasir | 450 | Đánh giá báo động giả. Thí nghiệm bổ sung chia riêng 300 khung để huấn luyện và 150 khung để kiểm tra. |

- HyperKvasir có 428 cụm. Ba lớp `bbps-2-3`, `cecum` và `retroflex-rectum` đóng góp mỗi lớp 150 khung. Xem [phân bố lớp](DULIEU/splits/negatives_split.csv) và [thống kê cụm](KETQUA/reports/clusters_summary.json).

### 4.2. Chia miền nguồn

Nhóm tính dHash và pHash ở vùng trung tâm ảnh để tìm các khung gần trùng. Khi chia Kvasir-SEG, các ảnh trong cùng cụm đi cùng nhau để hạn chế việc mô hình gặp lại ảnh gần giống ở tập kiểm tra. Các tệp chia tập có mã SHA-256 để đối chiếu trước khi chạy.

- [Kvasir-SEG](DULIEU/splits/kvasir_split.csv) có 996 cụm trên 1.000 ảnh. Đối chiếu cột `cluster` với `split` cho thấy không cụm nào xuất hiện ở nhiều phần. Seed chia tập là 20240601, tách biệt với seed huấn luyện.

[Chia Kvasir-SEG](DULIEU/splits/kvasir_split.csv) · [Chia khung âm tính](DULIEU/splits/negatives_split.csv) · [Các phần kiểm định E9](DULIEU/splits/e9_folds.csv) · [Ảnh trùng giữa các bộ](KETQUA/reports/cross_dataset_duplicates.csv)

### 4.3. Các phát hiện kiểm toán dữ liệu quan trọng

- Ba tập ngoài gồm [29 chuỗi ClinicDB](DULIEU/splits/clusters_clinicdb.csv), [9 cụm ColonDB](DULIEU/splits/clusters_colondb.csv) và [17 cụm ETIS](DULIEU/splits/clusters_etis.csv). Các cụm tái dựng giúp xử lý sự phụ thuộc giữa ảnh, nhưng không xác nhận danh tính bệnh nhân.
- [Kết quả kiểm tra dữ liệu](KETQUA/reports/data_check.json) ghi nhận 34 cặp trùng MD5 trong ColonDB và 3 cặp trong ETIS. [Danh sách Kvasir-Sessile](DULIEU/data/kvasir_sessile_ids.txt) gồm 196 mã ảnh thuộc Kvasir-SEG, dùng để phân tích nhóm polyp không cuống.

[Cấu hình băm](MANGUON/configs/base.yaml) dùng 60% vùng trung tâm, ngưỡng chính 8 và ngưỡng 11 cho phân tích độ nhạy. [Danh sách ảnh trùng giữa các bộ](KETQUA/reports/cross_dataset_duplicates.csv) giúp kiểm tra vì sao CVC-300 được loại khỏi phép gộp.

### 4.4. Hiện tượng shortcut ở khung âm tính

Một số khung HyperKvasir có ô xanh ở góc ảnh. Mô hình có thể dựa vào ô màu để nhận biết nguồn ảnh thay vì học đặc điểm của polyp. Nhóm kiểm tra khả năng này bằng cách [thay đổi màu ô thiết bị](MANGUON/src/analysis/negatives_training.py) và [huấn luyện với màu góc ảnh được đồng nhất](MANGUON/src/analysis/masked_negatives.py). Mục 7.4 trình bày kết quả trên 150 khung giữ riêng.

---

## 5. Thiết kế thực nghiệm

### 5.1. Các kiến trúc trong giao thức GPU

| Mã | Kiến trúc | Encoder | Khởi tạo | Vai trò |
|---|---|---|---|---|
| E1 | U-Net | ResNet-34 | ImageNet | Đối chứng CNN |
| E2 | FPN | MiT-B2 | Ngẫu nhiên | Đối chứng không tiền huấn luyện |
| E3 | FPN | MiT-B2 | ImageNet | Mô hình tham chiếu |
| E4 | FPN | MiT-B2 | ImageNet | Rung màu |
| E5 | FPN | MiT-B2 | ImageNet | Trao đổi màu Lab |
| E6 | FPN | MiT-B2 | ImageNet | Fourier amplitude adaptation (FDA) |
| E7 | FPN | MiT-B2 | ImageNet | RandConv |
| E8 | DeepLabV3+ | ResNet-50 | ImageNet | Đối chứng CNN |
| E9 | FPN | MiT-B2 | ImageNet | Thí nghiệm rò rỉ theo chuỗi |

### 5.2. Các biến thể quy mô thu nhỏ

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

[Cấu hình gốc](MANGUON/configs/base.yaml) · [Cấu hình thu nhỏ](MANGUON/configs/quy_mo_thu_nho.yaml) · [Định nghĩa các mô hình](MANGUON/configs/experiments.yaml)

### 5.3. Quy trình huấn luyện đầy đủ

Thông số thiết kế lấy từ [base.yaml](MANGUON/configs/base.yaml).

| Thành phần | Thiết lập |
|---|---|
| Kích thước ảnh | 352 × 352 |
| Batch size | 16 |
| Epoch tối đa | 100 |
| Early stopping | Patience = 15 |
| Warm-up | 3 epoch |
| Weight decay | 1e-4 |
| Gradient clipping | 1,0 |
| Mixed precision | Bật |
| Learning-rate grid | 5e-5; 2e-4; 8e-4 |
| Seed tìm LR | 42 |
| Seed chính | 42, 123, 2024 |
| Seed bổ sung | 7, 31415 cho E3 và E5 nếu đủ GPU |

### 5.4. Thiết lập thực nghiệm CPU đã chạy

Ở quy mô báo cáo, nhóm dùng batch 8, AdamW với tốc độ học ban đầu 0,0002, [hàm mất mát BCE kết hợp Dice mềm](MANGUON/src/losses.py) và dừng sớm theo Dice xác thực sau 5 epoch không cải thiện. Lần đầu có thể cần Internet để tải trọng số ImageNet. [Thiết kế gốc](MANGUON/configs/base.yaml) đặt 352 × 352 pixel và tối đa 100 epoch. Lệnh mặc định của `run_all.py` áp dụng cấu hình thu nhỏ.

**Cách đọc log.** P3 đã chạy đủ 12 epoch, đánh số từ 0 đến 11. Mô hình đạt Dice xác thực cao nhất tại dòng `epoch = 9`. Tham số `patience = 5` quy định thời gian chờ khi điểm xác thực không cải thiện. Xem [log P3](KETQUA/runs/P3/seed42/log.csv), [tóm tắt P3](KETQUA/runs/P3/seed42/summary.json) và [lịch tốc độ học](MANGUON/src/train.py).

---

## 6. Phương pháp thống kê

### 6.1. Đơn vị suy luận

Nhóm dùng chuỗi video tái dựng cho ClinicDB và cụm ảnh cho ColonDB, ETIS. Khi gộp ba tập, nhóm giữ phân tầng theo bộ dữ liệu. Phân tích chính có 1.188 ảnh thuộc 55 cụm.

### 6.2. Cấu hình thống kê trong mã nguồn

[Mã phân tích](MANGUON/src/analysis/reduced_scale.py) dùng 10.000 lần bootstrap theo cụm, phân tầng theo bộ dữ liệu khi gộp. [Phép hoán dấu](MANGUON/src/stats.py) xét hết các khả năng khi có tối đa 15 cụm và dùng 20.000 lượt lấy mẫu khi số cụm lớn hơn. Trên ColonDB, khoảng tin cậy theo cụm của hiệu P3 − P2 rộng gấp 4,07 lần khoảng tính theo từng ảnh. [Bảng phân tích bổ sung](KETQUA/reports/journal/core.csv) cho phép đối chiếu các cách ước lượng.

### 6.3. Quy tắc diễn giải

- **mDice** là trung bình Dice theo ảnh. Điểm 1 biểu thị hai vùng trùng khớp hoàn toàn. Cột gộp ngoài tính trên 1.188 ảnh của ClinicDB, ColonDB và ETIS, nên bộ nhiều ảnh có trọng số lớn hơn.
- **Báo động giả** là tỷ lệ khung không có polyp mà diện tích dự đoán vượt 0,1% diện tích ảnh. Cột này tính trên 450 khung ở ngưỡng nhị phân 0,5. Giá trị thấp hơn là tốt hơn.

- **Hiệu mDice** được tính theo thứ tự A − B trong mục 3. Giá trị dương nghiêng về A. Nhóm hiệu chỉnh Holm cho C1–C5 trong từng tập.
- **Tính tương đương** cần xét biên tương đương và khoảng tin cậy. Chỉ riêng giá trị p lớn hơn 0,05 chưa đủ để kết luận hai cấu hình tương đương.

---

## 7. Kết quả thực nghiệm quy mô thu nhỏ

> **Phạm vi số liệu.** Các bảng chính dùng lần huấn luyện thu nhỏ trong báo cáo. Bảng ở mục 8.2 dùng thêm lần huấn luyện lại để đóng gói demo.

### 7.1. RQ1 – Rò rỉ theo chuỗi video (E9)

**Rò rỉ giữa các khung video.** Trong [E9](KETQUA/reports/e9_leakage_summary.json), nhóm huấn luyện P9 theo hai cách chia ClinicDB, mỗi cách ba phần. Chia ngẫu nhiên từng khung cho Dice 0,873, còn chia theo chuỗi cho 0,823. Chênh lệch 0,050 có khoảng tin cậy 95% từ 0,031 đến 0,070. Các khung liền nhau có thể rất giống nhau, khiến cách chia ngẫu nhiên cho điểm cao hơn.

### 7.2. RQ2 – Kiến trúc và tiền huấn luyện (H1, H2)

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

Nhóm so sánh hai mô hình trên cùng ảnh, lấy mẫu lại theo cụm để ước lượng khoảng tin cậy 95% và dùng phép kiểm định hoán dấu theo cụm. Giá trị p được hiệu chỉnh Holm cho năm so sánh trong mỗi tập. Bảng dưới lấy từ [kết quả gộp ngoài](KETQUA/reports/reduced_scale/planned.csv), gồm 55 cụm.

| Hiệu mDice | Chênh lệch | Khoảng tin cậy 95% | p sau hiệu chỉnh |
| --- | ---: | --- | ---: |
| P3 − P1 | +0,038 | [0,021 đến 0,058] | < 0,001 |
| P3 − P8 | +0,052 | [0,036 đến 0,069] | < 0,001 |
| P3 − P2 | +0,358 | [0,305 đến 0,406] | < 0,001 |
| P5 − P3 | +0,001 | [−0,009 đến 0,014] | 0,821 |
| P5 − P4 | −0,007 | [−0,020 đến 0,006] | 0,731 |

**Diễn giải H2.** Lợi ích quan sát được của tiền huấn luyện là +0,294 trên Kvasir-test và +0,358 trên tập gộp ngoài. C3 kiểm định riêng hiệu P3 − P2 ở từng tập. Hai ước lượng này chưa đủ để kết luận phần chênh lệch giữa hai mức tăng có ý nghĩa thống kê. Ngân sách 12 epoch cũng có thể làm bất lợi cho mô hình khởi tạo ngẫu nhiên.

### 7.3. RQ3 và RQ4 – Can thiệp ngoại quan và vai trò màu toàn cục (H3a, H3b)

Chênh lệch lớn nhất trong năm so sánh đến từ việc dùng trọng số ImageNet cho cùng kiến trúc FPN / MiT-B0. Trao đổi màu Lab chỉ thay đổi mDice khoảng 0,001 so với P3. P4 có điểm gộp cao nhất trong bảng, nhưng năm phép so sánh trên chưa kiểm định trực tiếp P4 với P3.

**Kiểm định tương đương.** Theo chương 5 của [báo cáo](BAOCAO/BaoCao.pdf), với biên ±0,02 Dice, phương pháp hai kiểm định một phía (TOST) cho kết quả tương đương trên tập gộp đối với C4 và C5. Nhóm chọn biên sau khi xem số liệu. Biên nhỏ nhất được dữ liệu hỗ trợ lần lượt là 0,012 và 0,019. Kết luận trên tập gộp không áp dụng đồng loạt cho từng bộ.

Nhóm giữ nguyên mô hình P3 và điều chỉnh thống kê màu Lab của ảnh đích theo miền nguồn. Tỷ lệ phục hồi R bằng phần tăng mDice sau chuẩn hóa chia cho khoảng cách ban đầu giữa Kvasir-test và tập đích. R âm nghĩa là điểm giảm sau chuẩn hóa.

| Tập đích | mDice gốc | Sau chuẩn hóa | R | Khoảng tin cậy 95% của R |
| --- | ---: | ---: | ---: | --- |
| ClinicDB | 0,814 | 0,809 | −0,150 | [−1,479 đến 1,244] |
| ColonDB | 0,673 | 0,686 | 0,075 | [−0,116 đến 0,222] |
| ETIS | 0,584 | 0,584 | 0,001 | [−0,149 đến 0,143] |

Các tỷ lệ được tính trước khi làm tròn mDice. Mức phục hồi ước lượng cao nhất là khoảng 7,5% ở ColonDB. Cả ba khoảng tin cậy đều chứa 0. Trong mô hình hồi quy của P3, hệ số khoảng cách màu là −0,022 với p = 0,167. Kết quả chưa cho thấy màu toàn cục giải thích phần lớn suy giảm hiệu năng.

[Dữ liệu trước và sau chuẩn hóa](KETQUA/reports/color/counterfactual.csv) · [Hồi quy](KETQUA/reports/color/regression.csv) · [Phân tích theo ảnh](KETQUA/reports/color/per_image.csv)

### 7.4. RQ5 – Điểm thất bại và báo động giả

**Độ nhạy theo polyp** tính một polyp được phát hiện khi IoU đạt ít nhất 0,5. Trên ETIS, P3 phát hiện 22/68 polyp nhỏ dưới 1% diện tích ảnh và 48/50 polyp lớn trên 5%. Xem [bảng theo kích thước](KETQUA/reports/error_analysis/by_size.csv) và [các trường hợp lỗi](KETQUA/reports/error_analysis/worst_cases.csv).

**Dấu hiệu từ thiết bị.** P3N học thêm 300 khung không có polyp. Trên 150 khung giữ riêng, tỷ lệ báo động giả của P3N tăng từ 0% lên 26% khi ô xanh ở góc ảnh được tô đen. Nhóm thử P3NM với thao tác đồng nhất màu góc ảnh ngay khi huấn luyện. Kết quả này cho thấy cần kiểm tra mức độ mô hình dựa vào đặc điểm của thiết bị. Xem [thí nghiệm che góc ảnh](KETQUA/reports/masked_negatives.json) và [bảng so sánh từng thay đổi](KETQUA/reports/ablation/ablation.csv).

| Mô hình | Báo động giả trên 150 khung gốc | Sau khi tô đen ô xanh |
| --- | ---: | ---: |
| P3 | 64,7% | 64,7% |
| P3N | 0,0% | 26,0% |
| P3NM | 15,3% | 9,3% |

Hai cột trên dùng cùng 150 khung giữ riêng. Trên ảnh **có polyp**, P3NM trả về mặt nạ rỗng ở 18,7% ảnh ColonDB và 21,9% ảnh ETIS, so với 5,0% và 6,1% của P3. Đánh giá riêng báo động giả sẽ bỏ qua sự đánh đổi này. Xem thêm [phân loại lỗi](KETQUA/reports/error_analysis/taxonomy.csv) và [ảnh hưởng của ngưỡng](KETQUA/reports/negatives_threshold_tradeoff.csv).

---

## 8. Diễn giải và giới hạn

### 8.1. Những gì kết quả hiện tại hỗ trợ

1. Trên ClinicDB, chia ngẫu nhiên theo khung cho Dice cao hơn chia theo chuỗi trong thí nghiệm E9.
2. Với cùng kiến trúc FPN/MiT-B0 và ngân sách huấn luyện, P3 dùng ImageNet đạt mDice cao hơn P2 trên cả Kvasir-test và ba tập ngoài.
3. Tỷ lệ báo động giả và tỷ lệ bỏ sót thay đổi theo cách xử lý ảnh âm tính. Cần xem hai chỉ số cùng nhau khi so sánh mô hình.

### 8.2. Những gì chưa thể kết luận

Bốn mô hình trong demo có kết quả đánh giá riêng. Bảng dưới đặt hai lần chạy cạnh nhau trên cùng ba bộ ngoài và 450 khung âm tính.

| Mô hình | mDice gộp trong báo cáo | mDice gộp khi chạy lại | Báo động giả trong báo cáo | Báo động giả khi chạy lại |
| --- | ---: | ---: | ---: | ---: |
| P1 | 0,693 | 0,744 | 36,9% | 51,1% |
| P2 | 0,372 | 0,375 | 93,1% | 95,3% |
| P3 | 0,731 | 0,739 | 63,3% | 71,1% |
| P5 | 0,732 | 0,741 | 68,2% | 62,2% |

Trong lần chạy lại, P1 cao hơn P3 khoảng 0,005 mDice. Khoảng tin cậy 95% của hiệu P1 − P3 là [−0,014 đến 0,023]. Ưu thế ban đầu của P3 so với P1 không lặp lại rõ ràng. Bộ checkpoint đi kèm không có P8 nên bảng này chỉ đối chiếu bốn mô hình đã đóng gói.

[Nguồn P3 chạy lại](KETQUA/reports/reproduction/ablation_retrained/ablation_meta.json) · [Nguồn P1, P2 và P5 chạy lại](KETQUA/reports/reproduction/ablation_retrained/ablation.csv) · [Đối chiếu theo tập](KETQUA/reports/reproduction/reproduction.csv)

### 8.3. Giới hạn thiết kế và tài nguyên

**Giới hạn.** Bảng chính dùng một seed và ảnh 160 × 160 pixel. Chỉ P3 và P5 có thêm seed 123 trong [bảng tổng hợp nhiều seed](KETQUA/reports/reduced_scale/seed_means.csv). Một số chuỗi video được tái dựng từ ảnh. Khi diễn giải kết quả, cần tính đến cả độ bất định của cách gom cụm và khác biệt giữa các nguồn ảnh.

---

## 9. Cấu trúc repository

Các đường dẫn bên dưới tính từ thư mục `Nhom17_Phandoanpolypdaitrang/` của [kho học phần](../README.md).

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

---

## 10. Cài đặt và chuẩn bị dữ liệu

### 10.1. Yêu cầu môi trường

Các lệnh sau dùng Bash trên macOS hoặc Linux. [Môi trường Conda](MANGUON/environment.yml) chọn Python 3.11. Danh sách [thư viện Python](MANGUON/requirements.txt) gồm PyTorch, TorchVision, segmentation-models-pytorch, OpenCV, các gói thống kê và Gradio. Để dùng demo HTML, có thể chuyển thẳng đến mục 12.3.

### 10.2. Clone repository và cài dependency

Nếu đã có kho trên máy, mở thư mục `Nhom17_Phandoanpolypdaitrang` và bỏ qua hai lệnh đầu.

```bash
git clone https://github.com/QuocKy306/DeepLearning---Group10.git
cd DeepLearning---Group10/Nhom17_Phandoanpolypdaitrang
```

```bash
cd MANGUON
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export POLYP_CKPT_DIR="$PWD/../CHECKPOINT"
```

Biến `POLYP_CKPT_DIR` trỏ đến thư mục trọng số đi kèm. Đặt lại biến này nếu mở Terminal mới. Các lệnh tiếp theo chạy từ `MANGUON/` trong môi trường đã kích hoạt.

### 10.3. Chuẩn bị dữ liệu

[run_all.py](MANGUON/run_all.py) tìm dữ liệu trong `../du_lieu`. Gói nộp bài dùng tên `../DULIEU`. Từ `MANGUON/`, tạo liên kết đến thư mục dữ liệu nếu chưa có, rồi kiểm tra môi trường và dữ liệu.

```bash
[ -e ../du_lieu ] || ln -s DULIEU ../du_lieu
python run_all.py --giai_doan moi_truong du_lieu
```

Bước này chạy kiểm thử độ đo và thống kê, tạo bản Kvasir-SEG có cạnh dài tối đa 384 pixel, đối chiếu MD5 của ảnh với chỉ mục và kiểm tra SHA-256 của các tệp chia tập. Ảnh 384 pixel là bản trung gian trước khi đưa vào mô hình.

### 10.4. Lưu ý về quyền dữ liệu

Khi sử dụng lại ảnh hoặc mặt nạ, hãy kiểm tra điều khoản của từng bộ dữ liệu tại các nguồn ở mục 16.2.

---

## 11. Chạy thí nghiệm

Các lệnh dưới đây chạy từ thư mục `MANGUON/` sau khi hoàn thành mục 10.

### 11.1. Giao thức GPU đầy đủ

Mở [notebook thiết kế đầy đủ](MANGUON/notebooks/kaggle_thiet_ke_day_du.ipynb) và kiểm tra phần thiết lập GPU, dữ liệu đầu vào và đường dẫn trong các ô đầu tiên. Đối chiếu với [cấu hình dữ liệu](MANGUON/configs/datasets.yaml) và [định nghĩa E1–E9](MANGUON/configs/experiments.yaml).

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

### 11.2. Chạy quy mô thu nhỏ trên CPU

| Mục đích | Lệnh trong `MANGUON/` | Cấu hình |
| --- | --- | --- |
| Kiểm tra quy trình | `python run_all.py --nhanh` | [64 × 64 pixel, 1 epoch](MANGUON/configs/kiem_thu_nhanh.yaml) |
| Chạy theo quy mô báo cáo | `python run_all.py` | [160 × 160 pixel, tối đa 12 epoch, seed 42](MANGUON/configs/quy_mo_thu_nho.yaml) |
| Chọn nơi lưu khác | `python run_all.py --ket_qua ../lan_chay_moi` | Tách kết quả lần mới để đối chiếu |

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

</details>

### 11.3. Chạy đơn lẻ một thí nghiệm

Ví dụ sau huấn luyện riêng P3 với seed 42 sau bước chuẩn bị dữ liệu. Các biến trong cặp ngoặc chỉ áp dụng cho lần chạy này.

```bash
(
  export POLYP_WORKDIR="$PWD/../DULIEU"
  export POLYP_OUTDIR="$PWD/../ket_qua_P3"
  export POLYP_DATASETS="$PWD/configs/du_lieu_dong_kem.yaml"
  export POLYP_OVERRIDES="$PWD/configs/quy_mo_thu_nho.yaml"
  python -m src.train --exp P3 --seed 42 --lr 2e-4
)
```

Lệnh này chỉ huấn luyện P3. Để tạo bảng so sánh nhiều mô hình và báo cáo tổng hợp, dùng quy trình ở mục 11.2.

### 11.4. Đầu ra

Với `run_all.py`, kết quả mới nằm trong `../ket_qua_chay_nhanh/` hoặc `../ket_qua/`. Theo dõi `nhat_ky_run_all.txt` trong thư mục đầu ra. Mã có thể bỏ qua bước huấn luyện đã hoàn tất hoặc tiếp tục từ `last.pt`. Tùy chọn `--tu_dau` xóa thư mục kết quả đã chọn trước khi chạy.

Trong thư mục đầu ra, xem `runs/` để kiểm tra từng lần chạy, `reports/` để xem các phân tích và `TOM_TAT.md` sau khi giai đoạn tổng hợp hoàn tất. Dữ liệu tham chiếu đã nộp nằm trong [KETQUA](KETQUA/).

---

## 12. Suy luận và ứng dụng demo

### 12.1. Suy luận hàng loạt

Để xử lý cả thư mục ảnh mẫu bằng [mã dự đoán hàng loạt](MANGUON/scripts/predict.py), chạy lệnh sau.

```bash
python scripts/predict.py --ckpt P3_seed42 --input ../DEMO/data_mau/kvasir_seg/anh --output ../du_doan_P3 --threshold 0.5 --overlay
```

Thư mục `du_doan_P3/` sẽ chứa mặt nạ PNG, ảnh chồng vùng dự đoán `*_overlay.jpg` và `predictions.csv` ghi phần trăm diện tích dự đoán, số vùng và xác suất lớn nhất. Có thể thay `P3_seed42` bằng `P1_seed42`, `P2_seed42` hoặc `P5_seed42`.

### 12.2. Chạy ứng dụng Gradio

Để mở [ứng dụng Gradio](MANGUON/app/app.py) trên máy, chạy lệnh sau. Dùng **Ctrl+C** để dừng trước khi chạy lệnh khác trong cùng Terminal.

```bash
python -m app.app --inbrowser
```

### 12.3. Demo đa nền tảng

Tải toàn bộ [thư mục DEMO](DEMO/) về máy, giữ `index.html`, `data/` và `data_mau/` cùng cấp. Mở `DEMO/index.html` bằng Chrome trên máy. Trang tự nạp P3 và ảnh đầu tiên. Các mô hình ONNX và thư viện chạy trong trình duyệt đã được đóng gói sẵn.

| Ảnh nội soi mẫu | Mặt nạ chuẩn tương ứng |
| :---: | :---: |
| ![Ảnh nội soi Kvasir test 05](DEMO/data_mau/kvasir_seg/anh/kvasir_test_05.jpg) | ![Mặt nạ chuẩn của ảnh Kvasir test 05](DEMO/data_mau/kvasir_seg/mat_na/kvasir_test_05.png) |

*Ảnh mẫu `kvasir_test_05`. Vùng trắng bên phải là nhãn chuẩn do bộ dữ liệu cung cấp.*

1. **Thử polyp nhỏ.** Chọn `kvasir_test_05` và P3. Bắt đầu ở ngưỡng 0,5, sau đó hạ ngưỡng. Quan sát vùng đỏ thay đổi so với viền xanh lá của nhãn chuẩn và theo dõi Dice, IoU.
2. **Thử ảnh không có polyp.** Đặt lại ngưỡng 0,5, chọn `khong_polyp_01` và chuyển giữa P3 và P1. So sánh số vùng dự đoán và tỷ lệ diện tích ảnh bị đánh dấu.
3. **Thử ảnh của bạn.** Kéo ảnh JPG hoặc PNG vào ô ảnh nội soi rồi bấm **Phân đoạn**. Nếu có mặt nạ chuẩn, tải thêm để tính Dice và IoU. Khi thiếu nhãn, bản đồ xác suất chỉ thể hiện dự đoán của mô hình.

[Danh sách mẫu](DEMO/data_mau/danh_sach.csv) có 10 ảnh Kvasir-SEG kèm mặt nạ và 2 ảnh HyperKvasir không có polyp. Xem thêm [hướng dẫn giao diện](DEMO/README.md).

**Vì sao điểm trên demo khác báo cáo?** Bốn [checkpoint](CHECKPOINT/) được đóng gói từ lần huấn luyện lại. Ví dụ, [P3 đi kèm demo](CHECKPOINT/P3_seed42.json) đạt mDice 0,846 trên Kvasir-test, còn lần chạy trong báo cáo đạt 0,850. Xem [bảng đối chiếu hai lần chạy](KETQUA/reports/reproduction/reproduction.csv) và [kết quả đánh giá checkpoint](CHECKPOINT/danh_gia/).

---

## 13. Tái lập, kiểm soát tập kiểm tra và quản lý kết quả

Trước khi đối chiếu điểm, xác định lần chạy từ [tệp cấu hình và môi trường](KETQUA/runs/P3/seed42/summary.json), [log theo epoch](KETQUA/runs/P3/seed42/log.csv) và [nhật ký đánh giá](KETQUA/TEST_EVALUATED.txt). Trong quy trình tự động, [run_all.py](MANGUON/run_all.py) truyền `--confirm_test` và `--skip_done` cho [mã đánh giá](MANGUON/src/evaluate.py).

### Checklist tái lập

- [ ] Xác nhận đúng phiên bản repository/commit.
- [ ] Xác nhận dữ liệu và điều khoản sử dụng.
- [ ] Kiểm tra checksum của file chia tập.
- [ ] Ghi lại file cấu hình và biến môi trường.
- [ ] Ghi nhận phiên bản thư viện, thiết bị và backbone thực tế.
- [ ] Xác nhận P1–P8 chỉ dùng Kvasir-SEG để huấn luyện và chọn mô hình. Ghi riêng E9, P3N và P3NM.
- [ ] Không dùng tập ngoài miền để tinh chỉnh mô hình nếu đang báo cáo đánh giá độc lập.
- [ ] Chỉ mở khóa đánh giá test sau khi chốt cấu hình.
- [ ] Báo cáo kết quả theo cụm, seed và từng bộ dữ liệu.
- [ ] Phân biệt rõ kết quả CPU pilot với giao thức GPU đầy đủ.
- [ ] Lưu log, checkpoint, summary và bảng thống kê.
- [ ] Ghi rõ các lần chạy không tái lập được hoặc có thay đổi môi trường.

---

## 14. Quy tắc báo cáo tối thiểu

Khi trình bày kết quả, nhóm dùng các thông tin sau để người đọc có thể đối chiếu với lần chạy gốc.

1. Nêu rõ nguồn huấn luyện của từng thí nghiệm và các tập đánh giá ngoài miền.
2. Nêu rõ dữ liệu được chia theo ảnh, cụm gần trùng hay chuỗi video.
3. Công bố số ảnh, số cụm/chuỗi và quy tắc dựng cụm.
4. Báo cáo hash của file chia tập và cấu hình.
5. Báo cáo kiến trúc, backbone, trạng thái pretrained, số tham số, độ phân giải, batch size, epoch, learning rate và seed.
6. Báo cáo Dice cùng khoảng tin cậy theo đúng đơn vị cụm; khi phù hợp, báo cáo thêm IoU và các chỉ số khác.
7. Báo cáo báo động giả trên tập âm tính, nêu rõ định nghĩa ngưỡng diện tích dự đoán.
8. Phân biệt so sánh chính đã khai báo trước với phân tích phụ/khám phá; mô tả hiệu chỉnh Holm.
9. Nêu rõ giới hạn khi số cụm ít và phương pháp suy luận được sử dụng.
10. Không gọi dữ liệu mô phỏng, dữ liệu pilot hoặc cấu hình dự kiến là kết quả thực nghiệm hoàn chỉnh.
11. Không diễn giải liên hệ thống kê thành quan hệ nhân quả.
12. Không đưa ra khuyến nghị lâm sàng từ mô hình nghiên cứu này.

---

## 15. Nhóm thực hiện và học phần

**Đề tài** — Tổng quát hóa liên trung tâm của phân đoạn polyp đại tràng khi huấn luyện từ một nguồn duy nhất

- **Học phần** — Học sâu (Deep Learning)
- **Lớp** — Khoa học dữ liệu DDU1231
- **Đơn vị** — Khoa Toán – Ứng dụng, Trường Đại học Sài Gòn
- **Giảng viên hướng dẫn** — TS. Đỗ Như Tài
- **Nhóm thực hiện** — Nhóm 17

| Thành viên | MSSV | Phần việc |
| --- | --- | --- |
| Nguyễn Quốc Kỳ · Nhóm trưởng | 3123580020 | Điều phối, quản lý và chia tập dữ liệu, thực hiện E9 và phân tích màu |
| Nguyễn Hiếu Ngân | 3123580027 | Cài đặt mô hình, tăng cường dữ liệu, huấn luyện và quản lý kết quả |
| Nguyễn Đức Quang | 3123580037 | Cài đặt độ đo và kiểm định thống kê, tổng hợp kết quả, xây dựng demo và biên soạn báo cáo |

[Phân công và tiến độ](CAPNHATIENDO/09.CAPNHATTIENDO.xlsx) · [Nhật ký GitHub](../NHAT_KY_GITHUB.md)

---

## 16. Tài liệu và nguồn dữ liệu

### 16.1. Tài liệu trong repository

[Hồ sơ báo cáo](BAOCAO/) gồm bản PDF và [mã nguồn LaTeX](BAOCAO/SOURCE_BAOCAO.zip). Chương 3 trình bày dữ liệu và kiểm soát rò rỉ, chương 4 mô tả phương pháp, chương 5 phân tích kết quả, chương 6–7 thảo luận giới hạn và hướng phát triển.

| Nội dung cần kiểm tra | Minh chứng |
| --- | --- |
| Phân công và tiến độ | [Sổ theo dõi 9 trang tính](CAPNHATIENDO/09.CAPNHATTIENDO.xlsx), gồm nhật ký hạng mục, huấn luyện, đánh giá và nghiệm thu |
| Lần chạy P3 | [Cấu hình và môi trường](KETQUA/runs/P3/seed42/summary.json) · [Log theo epoch](KETQUA/runs/P3/seed42/log.csv) · [Kết quả từng ảnh ETIS](KETQUA/runs/P3/seed42/eval_etis.csv) |
| Kiểm soát đánh giá | [Nhật ký đánh giá tập kiểm tra](KETQUA/TEST_EVALUATED.txt) · [Mã tính độ đo](MANGUON/src/metrics.py) · [Kiểm định thống kê](MANGUON/src/stats.py) |
| Phân tích bổ sung | [Chuẩn hóa màu](KETQUA/reports/color/counterfactual.csv) · [Độ bền trước biến đổi ảnh](KETQUA/reports/robustness/shift_curves.csv) · [Đặc trưng theo nguồn](KETQUA/reports/feature_domain/summary.json) |
| Tài liệu và trình bày | [Tài liệu tham khảo](TAILIEUTHAMKHAO/TaiLieuThamKhao.md) · [Slide và poster](SLIDE_POSTER/) |

[Đề cương](../Nhom17_PhanDoanPolypDaiTrang_Proposal.pdf) · [Hướng dẫn mã nguồn](MANGUON/README.md) · [Hướng dẫn demo](DEMO/README.md) · [Kaggle của nhóm](https://www.kaggle.com/code/kquc123/notebookmain/notebook)

### 16.2. Nguồn dữ liệu chính thức/được sử dụng

- [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/)
- [HyperKvasir](https://datasets.simula.no/hyper-kvasir/)
- [CVC-ClinicDB – MICCAI Endoscopic Vision Challenge](https://polyp.grand-challenge.org/CVCClinicDB/)
- [CVC-ColonDB và bộ dữ liệu đánh giá PraNet](https://github.com/DengPingFan/PraNet)
- [ETIS-LaribPolypDB – Grand Challenge](https://polyp.grand-challenge.org/)

[Chỉ mục dữ liệu trong đồ án](DULIEU/data/index.csv) · [Cấu hình dữ liệu đi kèm](MANGUON/configs/du_lieu_dong_kem.yaml)

---

## Trạng thái và nguyên tắc minh bạch

- **Kết quả gốc** nằm trong [bảng thực nghiệm thu nhỏ](KETQUA/reports/reduced_scale/). Đây là nguồn của bảng P1–P8 ở mục 7.
- **Kết quả chạy lại** nằm trong [bảng đối chiếu](KETQUA/reports/reproduction/) và [hồ sơ checkpoint](CHECKPOINT/). Dùng các tệp này để kiểm tra điểm trong demo.
- **Thiết kế đầy đủ** được mô tả trong [cấu hình gốc](MANGUON/configs/base.yaml). Các kết quả thu nhỏ chưa xác nhận hiệu năng của toàn bộ thiết kế này.

[Trở về trang học phần](../README.md) · [Xem nhật ký GitHub](../NHAT_KY_GITHUB.md)
