# Dataset panorama (Ground Truth) — CSC14120

Ảnh Ground Truth do nhóm tự thu thập và chuẩn hóa. Bộ dữ liệu có **8 site: 5 standard, 3 challenging**, gồm **8 ảnh raw**, **24 ảnh GT** (3 độ phân giải `small`, `medium`, `large`), **24 file JSON** thông số và **24 dòng metadata**.

## Cấu trúc

```text
datasets/
├── raw/{standard,challenging}/site_XX/pair_01/
├── gt/
│   ├── {small,medium,large}/{standard,challenging}/
│   └── gt_metadata.csv
├── processed/
├── metadata.csv
├── README.md
├── checksums.sha256
└── contact_sheet.jpg
```

`raw/` giữ nguyên byte ảnh gốc. `gt/` chứa các ảnh Ground Truth đã chuẩn hóa tỉ lệ `16:9` theo 3 độ phân giải kèm file `.json` chi tiết và `gt_metadata.csv`. Contact sheet hiển thị lưới 8 ảnh GT (độ phân giải `small`) kèm mã cặp, phân loại và tên địa điểm.

## Địa điểm

| Site | Địa điểm | Phân loại | Ảnh gốc (`W×H`) | Ghi chú |
|---|---|---|---|---|
| 01 | Sân pickleball | standard | `3072×4096` | Ảnh gốc chụp dọc, ngược nắng và có flare; EXIF orientation `0`. |
| 02 | Sân vận động | standard | `4096×3072` | Khán đài ngoài trời buổi sáng, ánh sáng thuận. |
| 03 | Sân bóng rổ | challenging | `3264×2448` | Ngoài trời ngược sáng mạnh, có flare rõ và vùng tán cây tối. |
| 04 | Ngoài sân nhà thi đấu | standard | `3264×2448` | Ngoài trời, cây ở tiền cảnh và nhà thi đấu mái vòm ở hậu cảnh. |
| 05 | Đường chạy | standard | `3264×2448` | Lối đi/đường chạy giữa bãi cỏ và hàng cây, ánh sáng rõ. |
| 06 | Khán đài sân vận động | challenging | `3264×2448` | Chụp trực diện mặt trời gây chói sáng mạnh và bão hòa vùng trời. |
| 07 | Ngoài đường | challenging | `3264×2448` | Có ô tô, người đi bộ chuyển động và hai thân cây lớn ở tiền cảnh. |
| 08 | Lối đi hàng cây | standard | `3264×2448` | Lối đi đối xứng giữa hai hàng cây, xen kẽ vùng nắng và bóng râm. |

## Chuẩn hóa ảnh

- Chuyển RGB sau khi kiểm tra EXIF orientation hợp lệ. Site 01 có orientation `0` không hợp lệ nhưng pixel đã đúng chiều dọc, nên giữ nguyên chiều hiện tại.
- Site 01 (`3072×4096`): crop giữa `[0, 1184, 3072, 2912]` thành `3072×1728` (tỉ lệ `16:9`).
- Site 02 (`4096×3072`): crop giữa `[0, 384, 4096, 2688]` thành `4096×2304` (tỉ lệ `16:9`).
- Site 03–08 (`3264×2448`): crop giữa `[0, 306, 3264, 2142]` thành `3264×1836` (tỉ lệ `16:9`).
- Tọa độ crop theo thứ tự `[left, top, right, bottom]`, cạnh phải/dưới không lấy vào.
- Từ cùng vùng crop `16:9`, resize độc lập bằng bộ lọc Lanczos tới `small` `1280×720`, `medium` `1920×1080`, `large` `3840×2160`.
- Bản `large` của Site 01 (phóng `1.25×`) và Site 03–08 (phóng `1.18×`) được đánh dấu `upscaled=true` trong metadata.
- Lưu JPEG RGB, quality 95, subsampling 4:4:4 (`subsampling=0`), không giữ EXIF orientation; không chỉnh sửa nội dung ảnh.
- Tên file chứa site, pair, nhãn `gt` và độ phân giải, ví dụ `site_04_pair_01_gt_1920x1080.jpg` kèm file thông số `site_04_pair_01_gt_1920x1080.json`.

## Metadata

- `metadata.csv` mã hóa UTF-8 (sắp xếp theo `pair_id`, rồi `small` → `medium` → `large`), mỗi dòng ứng với một site × độ phân giải (`24` dòng). Các trường chính gồm: `pair_id`, `category`, `site`, `gt_image`, `gt_json`, `resolution`, `capture_note`, `failure_reason`, `site_id`, `size`, `width`, `height`, `raw_gt`, `original_filename`, `capture_time`, `capture_time_basis`, `crop_box`, `resize_scale`, `upscaled`.
- `gt/gt_metadata.csv` mã hóa UTF-8-SIG (sắp xếp theo `small` → `medium` → `large`, rồi `pair_id`) đồng nhất cách tổ chức với `data/gt/gt_metadata.csv`, bổ sung `file_size_mb`.
- Mỗi ảnh GT đi kèm một file `.json` cùng tên lưu thông số chuẩn hóa và mã băm `sha256`.
- Toàn bộ đường dẫn trong metadata là đường dẫn tương đối tính từ thư mục `datasets/`.
- Thời gian chụp lấy từ EXIF của camera (Xiaomi POCO X7 Pro); không gán múi giờ vì EXIF không ghi offset.

## Kiểm tra và sử dụng

Từ thư mục `datasets/`, kiểm tra tính toàn vẹn bằng:

```bash
sha256sum -c checksums.sha256
```

Manifest bao phủ toàn bộ ảnh raw, ảnh GT, file JSON, metadata, README và contact sheet. Khi đọc metadata, ghép thư mục `datasets/` với cột `gt_image` (hoặc `raw_gt`). Các ảnh `category=standard` dùng cho đánh giá chính; nhóm `challenging` dùng riêng cho phân tích tình huống khó (failure analysis).
