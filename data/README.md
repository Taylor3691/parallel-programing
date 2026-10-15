# Dataset panorama — CSC14120

Ảnh do thành viên phụ trách dataset tự thu thập và cung cấp. Bộ dữ liệu có **8 cặp: 5 standard, 3 challenging**, gồm **16 ảnh raw**, **48 ảnh processed** và **24 dòng metadata**.

## Cấu trúc

```text
data/
├── raw/{standard,challenging}/site_XX/pair_01/
├── processed/{small,medium,large}/{standard,challenging}/
├── metadata.csv
├── README.md
├── checksums.sha256
└── contact_sheet.jpg
```

`raw/` giữ nguyên byte ảnh gốc. Contact sheet hiển thị mỗi hàng một cặp processed, ảnh trái trước ảnh phải.

## Địa điểm

| Site | Địa điểm | Phân loại | Ghi chú |
|---|---|---|---|
| 01 | Cột cờ | challenging | Người chụp ghi ít overlap; ước lượng sau crop khoảng 51%. Cờ có thể chuyển động. |
| 02 | Ngoài đường | challenging | Người và phương tiện chuyển động. |
| 03 | Nhà thi đấu | standard | Trong nhà, ánh sáng cửa sổ. |
| 04 | Ngoài sân | standard | Ngoài trời, cây trước mặt tiền nhà. |
| 05 | Hành lang phòng học | challenging | Họa tiết cột/cửa/gạch lặp; có lệch cục bộ do parallax. |
| 06 | Sân trường | standard | Cảnh có lưới, cây và mặt tiền nhà. |
| 07 | Sân bóng rổ | standard | Ngoài trời, ngược sáng. |
| 08 | Sân pickleball | standard | Ảnh gốc chụp dọc, có flare. |

## Chuẩn hóa ảnh

- Chuyển RGB sau khi áp dụng EXIF orientation hợp lệ. Site 08 có orientation `0` không hợp lệ nhưng pixel đã đúng chiều dọc, nên giữ chiều hiện tại.
- Site 01–07: crop giữa `(0,384,4096,2688)` thành `4096×2304`.
- Site 08: crop giữa `(0,1184,3072,2912)` thành `3072×1728`.
- Tọa độ theo thứ tự `(left,top,right,bottom)`, cạnh phải/dưới không lấy vào; hai ảnh cùng cặp dùng cùng crop.
- Từ cùng crop, resize độc lập bằng Lanczos tới small `1280×720`, medium `1920×1080`, large `3840×2160`.
- Site 08 large phóng `1.25×`, được đánh dấu `upscaled=true` trong metadata.
- Lưu JPEG RGB, quality 95, subsampling 4:4:4, không giữ EXIF orientation; không chỉnh sửa nội dung ảnh.
- Tên file chứa site, pair, phía trái/phải và resolution, ví dụ `site_03_pair_01_left_1920x1080.jpg`.

## Metadata

`metadata.csv` mã hóa UTF-8, mỗi dòng ứng với một cặp × resolution. Có đủ các trường yêu cầu: `pair_id`, `category`, `site`, `left_image`, `right_image`, `resolution`, `overlap_note`, `capture_note`, `failure_reason`; kèm đường dẫn raw, thời gian chụp, crop và thông tin resize.

- Đường dẫn ảnh tương đối với thư mục `data/`.
- `overlap_note` chỉ chứa **một tỷ lệ phần trăm chung**, ví dụ `51.0%`: trung bình hai ước lượng diện tích overlap theo homography, làm tròn một chữ số thập phân. Ước lượng bằng SIFT/RANSAC trên ảnh small sau crop, dùng chung ba resolution.
- Thời gian lấy từ EXIF của camera; không gán múi giờ vì EXIF không ghi offset. Nhận xét ánh sáng là quan sát trực quan.
- `failure_reason` mô tả nguy cơ dự kiến của cặp challenging; kết luận stitching thực tế lấy từ pipeline của nhóm.

## Kiểm tra và sử dụng

Từ thư mục `data/`, kiểm tra tính toàn vẹn bằng:

```bash
sha256sum -c checksums.sha256
```

Manifest bao phủ toàn bộ ảnh raw, processed, metadata, README và contact sheet. Chạy kiểm tra trước khi benchmark và dùng cùng tập ảnh cho mọi phiên bản.

Khi đọc metadata, ghép thư mục `data/` với `left_image` và `right_image`. Benchmark chính dùng `category=standard`; chạy các cặp `challenging` riêng cho failure analysis.

Yêu cầu tham chiếu: `task.md` và hai PDF Final Project/MidTerm của môn học. OpenAI Codex hỗ trợ chuẩn hóa, metadata, ước lượng overlap và tài liệu; ảnh nguồn do thành viên cung cấp. Ý tưởng matching/homography tham khảo [tài liệu OpenCV](https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html). Nhóm bổ sung họ tên/MSSV người phụ trách và xác nhận đăng ký site trước khi nộp.
