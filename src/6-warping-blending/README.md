# Stage 6 — Warping & Blending (Inverse Bilinear Warp & Manhattan Feathering)

- **Thư mục:** `src/6-warping-blending/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `max_canvas_pixels = 200000000ULL`, inverse mapping bằng `double`, dung sai biên `1e-7`, nội suy song tuyến 3 kênh RGB, trọng số khoảng cách Manhattan $L_1$ tới biên mask hợp lệ (`0/255`), công thức trộn `llround((wa * A + wb * B) / (wa + wb))`.
- **Tiêu chí nghiệm thu (V1+ vs V0):** Bản đồ khoảng cách L1 khớp **100% bit-for-bit**; panorama đạt `MAE <= 1.0`, `PSNR >= 45 dB`, `SSIM >= 0.999` so với V0.

## Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-10-25` | Hoàng Minh Trung | `baseline` | **Chiếm 64,8% tổng thời gian V0 (`large`):** duyệt tuần tự hàng chục triệu pixel canvas cho bilinear warp (`1956 ms`) + 2-pass raster L1 distance & blend (`1004 ms`) | Cài đặt tuần tự C++17 (`V0-warping.cpp`, `V0-blending.cpp`) làm reference | `407.36 ms` / `888.94 ms` / `3028.78 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `TBD` | `TBD` | `TBD` | Nút cổ chai lớn nhất pipeline; `edgeDistances()` có loop-carried dependency nên phải tách chiều | Basic CUDA: `v1_warp_bilinear_kernel` (2D grid) + **Separable L1 Distance Transform** (`rows` 1D + `cols` 1D khớp 100% V0) + `v1_feather_blend_kernel` | `TBD` | `TBD` | `TBD` | `TBD` (`PSNR >= 45 dB`) | Planned |
| **V2** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V1: lưu lượng global memory cực lớn của 2 canvas `warped_a/b` & D2H panorama)* | **CUDA Texture Memory** (hardware bilinear cho warp) + **Kernel Fusion** (bỏ lưu trung gian `warped_a/b`, giảm ~50% VRAM & bandwidth) + Device-Resident | `TBD` | `TBD` | `TBD` | `TBD` | Planned |
| **V3** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V2: truy cập strided không coalesced ở lượt quét cột `cols` của Distance Transform)* | Tối ưu **Shared-Memory Tile / Transpose** cho lượt quét cột Distance Transform + Pinned Memory cho D2H ảnh panorama cuối | `TBD` | `TBD` | `TBD` | `TBD` | Planned |

## Quy ước cập nhật
- Mốc thời gian V0 là trung bình 5 cặp `standard` trong `output/v0/` (đã loại trừ Disk I/O; riêng `large` gồm `1955.94 ms` warp + `1004.21 ms` blend).
- Khi đo phiên bản GPU, ghi rõ **GPU Device**, tách bạch `kernel_ms` và `transfer_ms`, kiểm soát đỉnh sử dụng VRAM trong giới hạn **6 GB của RTX 4050** và lưu bằng chứng `nsys`/`ncu`.
- Nếu một ý tưởng tối ưu cho kết quả **chậm hơn** bản trước, vẫn ghi nhận đầy đủ vào bảng và giải thích nguyên nhân.
