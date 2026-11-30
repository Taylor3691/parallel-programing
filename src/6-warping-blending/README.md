# Stage 6 — Warping & Blending (Inverse Bilinear Warp & Manhattan Feathering)

- **Thư mục:** `src/6-warping-blending/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `max_canvas_pixels = 200000000ULL`, inverse mapping bằng `double`, dung sai biên `1e-7`, nội suy song tuyến 3 kênh RGB, trọng số khoảng cách Manhattan $L_1$ tới biên mask hợp lệ (`0/255`), công thức trộn `llround((wa * A + wb * B) / (wa + wb))`.
- **Tiêu chí nghiệm thu (V1+ vs V0):** Bản đồ khoảng cách L1 khớp **100% bit-for-bit**; panorama đạt `MAE <= 1.0`, `PSNR >= 45 dB`, `SSIM >= 0.999` so với V0.

## Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-10-25` | Hoàng Minh Trung | `baseline` | **Chiếm 64,8% tổng thời gian V0 (`large`):** duyệt tuần tự hàng chục triệu pixel canvas cho bilinear warp (`1956 ms`) + 2-pass raster L1 distance & blend (`1004 ms`) | Cài đặt tuần tự C++17 (`V0-warping.cpp`, `V0-blending.cpp`) làm reference | `407.36 ms` / `888.94 ms` / `3028.78 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `2026-11-30` | Hoàng Minh Trung (23122014) | `feat/v1-stage6` | Nút cổ chai lớn nhất pipeline; `edgeDistances()` có loop-carried dependency nên phải tách chiều. Đo trên **Tesla T4 (`sm_75`, Colab)** trên `datasets/processed`, canvas TB `1.55 / 3.46 / 13.88 MP` *(V0 cùng phiên Colab: `190.10 / 455.17 / 1796.25 ms`)* | Basic CUDA: `v1_warp_bilinear_kernel` (2D grid `16x16`, `double`, biên `1e-7`) + **Separable L1 Distance Transform** (`rows` 1 thread/hàng + `cols` 1 thread/cột, khớp 100% V0) + `v1_feather_blend_kernel` (1 thread/pixel); file `.cu` biên dịch với `--fmad=false` để làm tròn giống hệt CPU | Compute (warp + blend kernels): `18.21` / `33.78` / `97.86 ms` (warp `6.18 / 13.99 / 52.03`, blend `12.02 / 19.78 / 45.82`) · Xfer: `2.25` / `4.80` / `19.61 ms` · Total: `20.45` / `38.58` / `117.47 ms` · Wall cả lời gọi (gồm flatten/unflatten Host): `30.39` / `60.19` / `238.65 ms` | Compute: `10.44×` / `13.48×` / `18.35×` · Total: `9.29×` / `11.80×` / `15.29×` · Wall: `6.26×` / `7.56×` / `7.53×` | `—` | **100% bit-exact** (mask, ảnh warp, bản đồ L1, panorama; 5 cặp × 3 độ phân giải: `MAE = 0`, `SSIM = 1`) | Done |
| **V2** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V1: lưu lượng global memory cực lớn của 2 canvas `warped_a/b` & D2H panorama)* | **CUDA Texture Memory** (hardware bilinear cho warp) + **Kernel Fusion** (bỏ lưu trung gian `warped_a/b`, giảm ~50% VRAM & bandwidth) + Device-Resident | `TBD` | `TBD` | `TBD` | `TBD` | Planned |
| **V3** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V2: truy cập strided không coalesced ở lượt quét cột `cols` của Distance Transform)* | Tối ưu **Shared-Memory Tile / Transpose** cho lượt quét cột Distance Transform + Pinned Memory cho D2H ảnh panorama cuối | `TBD` | `TBD` | `TBD` | `TBD` | Planned |

## Quy ước cập nhật
- Mốc thời gian V0 là trung bình 5 cặp `standard` trong `output/v0/` (đã loại trừ Disk I/O; riêng `large` gồm `1955.94 ms` warp + `1004.21 ms` blend).
- Khi đo phiên bản GPU, ghi rõ **GPU Device**, tách bạch `kernel_ms` và `transfer_ms`, kiểm soát đỉnh sử dụng VRAM trong giới hạn **6 GB của RTX 4050** và lưu bằng chứng `nsys`/`ncu`.
- Nếu một ý tưởng tối ưu cho kết quả **chậm hơn** bản trước, vẫn ghi nhận đầy đủ vào bảng và giải thích nguyên nhân.
