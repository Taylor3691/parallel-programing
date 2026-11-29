# Stage 1 — Preprocessing (Grayscale & Gaussian Blur 5×5)

- **Thư mục:** `src/1-preprocessing/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** ITU-R BT.601 (`0.299*R + 0.587*G + 0.114*B`), Gaussian kernel $5\times 5$ ($\sigma = 1.0$), biên `BORDER_REFLECT_101`.
- **Tiêu chí nghiệm thu (V1+ vs V0):** `max_pixel_diff <= 1` trên cả ảnh xám và ảnh blur.

## Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-10-24` | Nguyễn Tấn Hùng, Hoàng Ngọc | `baseline` | Vòng lặp CPU tuần tự trên từng pixel + 4 vòng lặp tích chập 2D 5×5 (`25` đọc/pixel) | Cài đặt tuần tự C++17 (`V0-grayscale.cpp`, `V0-bluring.cpp`) làm reference | `117.83 ms` / `262.91 ms` / `1033.60 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `TBD` | `TBD` | `TBD` | 22,1% tổng thời gian V0 (`large`), các pixel độc lập nhau | Basic CUDA: 1 thread/pixel (`v1_grayscale_kernel` 1D + `v1_gaussian_blur_2d_kernel` 2D global memory) | `TBD` | `TBD` | `TBD` | `TBD` (`|diff| <= 1`) | Planned |
| **V2** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V1: global reads 25 lần/pixel & PCIe transfer)* | Separable Gaussian Blur ($5+5$) + Shared-Memory Tile có Halo + Constant Memory + Device-Resident | `TBD` | `TBD` | `TBD` | `TBD` | Planned |
| **V3** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V2)* | Fuse Grayscale + Blur ngang, chạy song song Ảnh A & B trên 2 CUDA Streams | `TBD` | `TBD` | `TBD` | `TBD` | Planned |

## Quy ước cập nhật
- Mốc thời gian V0 là trung bình 5 cặp `standard` trong `output/v0/` (đã loại trừ Disk I/O).
- Khi đo phiên bản GPU, ghi rõ **GPU Device** (ví dụ `NVIDIA GeForce RTX 4050 Laptop GPU` hoặc `Tesla T4`), tách bạch `kernel_ms` và `transfer_ms`, và lưu ảnh/log `nsys` hoặc `ncu` đi kèm.
- Nếu một ý tưởng tối ưu cho kết quả **chậm hơn** bản trước, vẫn ghi nhận đầy đủ vào bảng và giải thích nguyên nhân.
