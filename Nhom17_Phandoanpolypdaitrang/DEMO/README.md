# Dashboard phân đoạn polyp đại tràng (Nhóm 17\)

Ứng dụng xem kết quả phân đoạn polyp trên ảnh nội soi, cùng giao diện và cùng trọng số với ứng dụng Gradio trong video demo. Toàn bộ chạy trong trình duyệt, trên máy của bạn: không cần cài Python, không cần Internet, ảnh không được gửi đi đâu.

Nhóm 17, Khoa Toán ứng dụng, Trường Đại học Sài Gòn. Học phần Học sâu, giảng viên hướng dẫn TS. Đỗ Như Tài.

> Công cụ nghiên cứu, chỉ để minh họa. Không dùng để chẩn đoán hay ra quyết định lâm sàng.

## Mở ứng dụng

1. Giải nén toàn bộ file zip, giữ nguyên cấu trúc thư mục.  
2. Nháy đúp `index.html`. Trang mở bằng trình duyệt mặc định và tự chạy ảnh mẫu đầu tiên với mô hình P3.

Đã kiểm tra trên Google Chrome; Microsoft Edge dùng cùng nhân nên chạy giống Chrome. Mỗi mô hình mất khoảng một giây để nạp ở lần chọn đầu tiên; các lần sau phân đoạn gần như tức thì.

## Cách dùng

| Thao tác | Kết quả |
| :---- | :---- |
| Bấm một dòng trong bảng **Ảnh mẫu** | Nạp ảnh (và mặt nạ chuẩn nếu có) rồi phân đoạn ngay |
| Kéo thả hoặc bấm vào khung **Ảnh nội soi** | Dùng ảnh của bạn (JPG, PNG); bấm **Phân đoạn** để chạy |
| Kéo thả vào khung **Mặt nạ chuẩn** (tùy chọn) | Tính thêm Dice và IoU, vẽ viền nhãn màu xanh lá |
| Đổi **Mô hình** | Chạy lại ảnh hiện tại với mô hình mới |
| Kéo thanh **Ngưỡng nhị phân** hoặc gõ số | Đổi ngưỡng cắt xác suất; báo cáo dùng 0,5; nút ↺ đặt lại 0,5 |

Khung bên phải hiển thị:

- **Vùng dự đoán (đỏ) và nhãn (xanh lá)** chồng lên ảnh gốc.  
- **Bản đồ xác suất** theo thang viridis: tím là 0, vàng là 1\.  
- **Mặt nạ nhị phân** sau khi cắt ở ngưỡng đã chọn.  
- Số vùng nghi polyp, tổng diện tích (% ảnh), xác suất cao nhất, Dice và IoU khi có mặt nạ chuẩn, và mDice của checkpoint khi đánh giá trên các tập dữ liệu.

## Bốn mô hình

Cả bốn được huấn luyện chỉ trên 800 ảnh Kvasir-SEG, ảnh vào 160 × 160, ngưỡng 0,5, một seed.

| Mã | Kiến trúc | Khởi tạo | mDice Kvasir-test | ClinicDB | ColonDB | ETIS |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| P3 | FPN / MiT-B0 | ImageNet (tham chiếu) | 0,846 | 0,814 | 0,700 | 0,581 |
| P5 | FPN / MiT-B0 \+ trao đổi màu Lab | ImageNet | 0,862 | 0,814 | 0,707 | 0,580 |
| P2 | FPN / MiT-B0 | ngẫu nhiên | 0,557 | 0,465 | 0,282 | 0,277 |
| P1 | U-Net / RegNetX-800MF | ImageNet | 0,867 | 0,817 | 0,724 | 0,556 |

Các checkpoint này thuộc lần huấn luyện đóng gói kèm ứng dụng, nên mDice lệch nhẹ so với bảng trong báo cáo (ví dụ P3 trên Kvasir-test: 0,846 so với 0,850).

## Dữ liệu mẫu để thử

Thư mục `data_m/` chứa file gốc để kéo thả vào ứng dụng; bảng Ảnh mẫu trong trang dùng đúng các ảnh này.

| Thư mục | Nội dung |
| :---- | :---- |
| `data_mau/kvasir_seg/anh/` | 10 ảnh tập kiểm tra Kvasir-SEG, polyp chiếm từ khoảng 2% đến 40% diện tích ảnh |
| `data_mau/kvasir_seg/mat_na/` | Mặt nạ chuẩn tương ứng (PNG đen trắng, cùng tên) |
| `data_mau/hyperkvasir_khong_polyp/` | 2 khung HyperKvasir không có polyp, để xem báo động giả |
| `data_mau/danh_sach.csv` | Tên file, bộ dữ liệu và mã ảnh gốc |

Vài trường hợp nên thử:

- `kvasir_test_05`: polyp nhỏ (khoảng 2% ảnh). P3 chỉ đạt xác suất cao nhất khoảng 0,68 và gần như bỏ sót ở ngưỡng 0,5 (Dice 0,045); hạ ngưỡng sẽ thấy vùng dự đoán lớn dần.  
- `khong_polyp_01` với P3 rồi với P1: P3 báo nhầm một vùng chiếm khoảng 9% ảnh, P1 không báo vùng nào.  
- Cùng một ảnh với P2: mô hình khởi tạo ngẫu nhiên cho vùng dự đoán loang rộng hơn hẳn.

## Cấu trúc thư mục

```
Nhom17_Dashboard/
├── index.html                  giao diện, nháy đúp để mở
├── README.md
├── data/
│   ├── mo_hinh/                bốn mô hình ONNX (P1, P2, P3, P5), nhúng dạng base64 trong file .js
│   ├── thu_vien/               ONNX Runtime Web 1.20.1 và giấy phép
│   └── anh_mau.js              ảnh mẫu nhúng sẵn cho bảng Ảnh mẫu
└── data_mau/                   ảnh và mặt nạ mẫu để tự tải lên
```

Mô hình và thư viện được nhúng vào file `.js` vì trình duyệt chặn đọc file nhị phân khi trang mở trực tiếp từ ổ đĩa (`file://`), nhưng vẫn cho nạp file script. Nhờ vậy chỉ cần nháy đúp `index.html`, không cần chạy máy chủ.

## Độ chính xác so với PyTorch

Mô hình được xuất từ checkpoint PyTorch sang ONNX (opset 17). Bước thu ảnh về 160 × 160 trong trang tái hiện đúng từng bit `cv2.resize(..., INTER_LINEAR)` mà mã Python dùng. Trên 4 mô hình × 12 ảnh mẫu, kết quả trong trình duyệt khớp với PyTorch: Dice và xác suất cao nhất không lệch ở chữ số thứ tư, diện tích vùng dự đoán lệch không quá 0,0002 điểm phần trăm.

## Khi gặp sự cố

- **Trang trắng hoặc báo "Không nạp được …"**: kiểm tra đã giải nén hết, chưa đổi tên hay di chuyển thư mục `data/`. Không mở `index.html` khi vẫn còn nằm trong file zip.  
- **Trình duyệt khác chạy không được**: mở bằng Chrome hoặc Edge.  
- **Muốn đưa lên mạng**: chép nguyên thư mục lên bất kỳ dịch vụ trang tĩnh nào (GitHub Pages, Netlify); không cần sửa gì.

## Nguồn dữ liệu và giấy phép

- Kvasir-SEG: Jha D, Smedsrud PH, Riegler MA, et al. Kvasir-SEG: a segmented polyp dataset. *MultiMedia Modeling (MMM)*, 2020\. Công bố để dùng cho nghiên cứu và giáo dục; không dùng vào mục đích thương mại khi chưa xin phép nhóm tác giả.  
- HyperKvasir: Borgli H, Thambawita V, Smedsrud PH, et al. HyperKvasir, a comprehensive multi-class image and video dataset for gastrointestinal endoscopy. *Scientific Data* 7, 283 (2020). Giấy phép CC BY 4.0.  
- ONNX Runtime Web 1.20.1: Microsoft, giấy phép MIT (`data/thu_vien/LICENSE_onnxruntime.txt`).

Gói này không chứa ảnh của CVC-ClinicDB, CVC-ColonDB hay ETIS-LaribPolypDB.