# Stage 1 — Preprocessing (Grayscale & Gaussian Blur 5×5)

- **Thư mục:** `src/1-preprocessing/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** ITU-R BT.601 (`0.299*R + 0.587*G + 0.114*B`), Gaussian kernel $5\times 5$ ($\sigma = 1.0$), biên `BORDER_REFLECT_101`.
- **Tiêu chí nghiệm thu (V1+ vs V0):** `max_pixel_diff <= 1` trên cả ảnh xám và ảnh blur.

## Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-10-24` | Nguyễn Tấn Hùng, Hoàng Ngọc | `baseline` | Vòng lặp CPU tuần tự trên từng pixel + 4 vòng lặp tích chập 2D 5×5 (`25` đọc/pixel) | Cài đặt tuần tự C++17 (`V0-grayscale.cpp`, `V0-bluring.cpp`) làm reference | `117.83 ms` / `262.91 ms` / `1033.60 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `2026-12-01` | Nguyễn Tấn Hùng (23122007) | `feat/v1-stage1` | PCIe H2D+D2H transfer chiếm ~90–92% tổng thời gian V1 (`4.28 ms` / `4.68 ms` ở `large`), và `v1_gaussian_blur_2d_kernel` đọc lặp 25 lần/pixel từ global memory. Đo trên **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, Molab)** trên `datasets/processed` *(V0 cùng máy: `101.48 / 228.77 / 918.72 ms`)* | Basic CUDA (`V1-preprocessing.cu`, không fallback V0): `v1_grayscale_kernel` (1D `block=256`, `double` BT.601) + `v1_gaussian_blur_2d_kernel` (2D `16×16`, `float` 5×5 global memory, `BORDER_REFLECT_101`); giữ `d_gray` trên VRAM giữa 2 kernel | Kernel: `0.073` / `0.126` / `0.398 ms` · Xfer: `0.702` / `1.588` / `4.282 ms` · Total: `0.775` / `1.714` / `4.680 ms` | Kernel: `1390.27×` / `1820.53×` / `2307.69×` · Total: `130.99×` / `133.50×` / `196.29×` | `—` | `max_gray_diff = 1`, `max_blur_diff = 1` (15/15 cặp chuẩn + biên `0×0`..`17×13` + determinism) | Done |
| **V2** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V1: global reads 25 lần/pixel & PCIe transfer)* | Separable Gaussian Blur ($5+5$) + Shared-Memory Tile có Halo + Constant Memory + Device-Resident | `TBD` | `TBD` | `TBD` | `TBD` | Planned |
| **V3** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V2)* | Fuse Grayscale + Blur ngang, chạy song song Ảnh A & B trên 2 CUDA Streams | `TBD` | `TBD` | `TBD` | `TBD` | Planned |

## Kiểm thử & Benchmark V1 trên máy có CUDA (`nvcc`)
Windows (PowerShell):
```powershell
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --config Release --target test_v1_stage1 -j
.\build-cuda\Release\test_v1_stage1.exe
```

Linux / Google Colab:
```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target test_v1_stage1 -j
./build-cuda/test_v1_stage1
```

## Quy ước cập nhật
- Mốc thời gian V0 là trung bình 5 cặp `standard` trong `output/v0/` (đã loại trừ Disk I/O).
- Khi đo phiên bản GPU, ghi rõ **GPU Device** (ví dụ `NVIDIA GeForce RTX 4050 Laptop GPU` hoặc `Tesla T4`), tách bạch `kernel_ms` và `transfer_ms`, và lưu ảnh/log `nsys` hoặc `ncu` đi kèm.
- Nếu một ý tưởng tối ưu cho kết quả **chậm hơn** bản trước, vẫn ghi nhận đầy đủ vào bảng và giải thích nguyên nhân.
