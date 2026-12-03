# BTL02 - Nhận diện cảm xúc khuôn mặt trên FER2013

Môn Học sâu, Khoa Toán - Ứng dụng, Trường Đại học Sài Gòn.

| Thành viên | MSSV | Vai trò | Phụ trách chính | Trình bày |
|---|---|---|---|---|
| Nguyễn Quốc Kỳ | 3123580029 | Nhóm trưởng | Dữ liệu, CNN cơ sở, TN01-TN02, vòng lặp huấn luyện | Slide 1-4 |
| Nguyễn Hiếu Ngân | 3123580027 | Thành viên | VGG16, TN03-TN04, chọn checkpoint | Slide 5-6 |
| Nguyễn Đức Quang | 3123580037 | Thành viên | Đánh giá PrivateTest, phân tích lỗi, báo cáo, slide, nhật ký | Slide 7-10 |

## Nội dung thư mục

- `01_BaoCao/`: báo cáo (Report_BTL02.docx, Report_BTL02.pdf)
- `02_Slide/`: slide thuyết trình (Slide_BTL02.pptx, bản PDF), có ghi chú cho người trình bày
- `03_NhatKy/`: nhật ký thực nghiệm (Nhat_ky_thuc_nghiem.xlsx)
- `04_Code/`: mã nguồn, cấu hình, log, checkpoint và kết quả; hướng dẫn chạy trong `04_Code/README.md`

## Kết quả chính

Mô hình chọn: VGG16 khởi tạo ImageNet (TN04, epoch 4).
PublicTest: accuracy 65,84%, macro-F1 0,6175.
PrivateTest: đúng 2.379/3.589 ảnh, accuracy 66,29%, macro-F1 0,6342.

Tệp fer2013.csv không kèm theo do dung lượng; đặt vào `04_Code/data/` khi cần chạy lại.
