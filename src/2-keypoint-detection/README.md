# Stage 2 — Keypoint Detection (FAST-9, NMS & Top-K)

- **Thư mục:** `src/2-keypoint-detection/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `threshold = 20`, `consecutive_pixels = 9`, `use_nms = true`, `nms_radius = 3` (cửa sổ $7\times 7$), `max_keypoints = 5000`, tie-breaking NMS (`ny < y || (ny == y && nx < x)` thắng).
- **Tiêu chí nghiệm thu (V1+ vs V0):** Trùng khớp $\ge 99\%$ tập Top-K keypoints (khớp 100% tập điểm có `response > cutoff` và khớp 100% khi không cắt Top-K); kết quả tất định 100% qua nhiều lần chạy liên tiếp.

## Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-10-24` | Hoàng Ngọc (23120146) | `baseline` | Duyệt toàn ảnh tuần tự (4 điểm cực → 16 điểm Bresenham → score → NMS $7\times 7$ → `partial_sort`) | Cài đặt tuần tự C++17 (`V0-FAST-algorithm.cpp`) làm reference; đo trên `datasets/processed/` (`1280×720` / `1920×1080` / `3840×2160`) | `31.81 ms` / `138.07 ms` / `663.21 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `2026-12-02` | Hoàng Ngọc (23120146) | `feat/v1-stage2` (`c0bc3b1`) | Xử lý pixel tuần tự tăng mạnh theo độ phân giải; trên **Google Colab Tesla T4 (`sm_75`)**, `nsys` (4K) ghi nhận `v1_fast_score_kernel` (`1.9%`, `1.01 ms/ảnh`), `v1_fast_nms_compact_kernel` (`0.8%`, `0.41 ms/ảnh`), `v1_bitonic_sort_step_kernel` (`0.4%`, 169 bước/run) và PCIe transfer chiếm `49.3%` tổng thời gian Stage 2 (`3.69 / 7.48 ms` ở `large`) *(V0 cùng phiên T4: `61.54 / 114.80 / 302.23 ms`)* | Basic CUDA (100% tự viết, **không dùng Thrust/CUB/NPP**): 2D Grid Score (`v1_fast_score_kernel`, `16×16`) + 2D Grid NMS & `atomicAdd` compaction (`v1_fast_nms_compact_kernel`) + kernel tự viết **Parallel Bitonic Sort** (`v1_bitonic_sort_step_kernel`) sắp xếp theo `(response DESC, y ASC, x ASC)` để chọn Top-K tất định 100% | **T4:** Kernel `1.60 / 2.68 / 3.79 ms` (score `0.89/1.68/2.39`, nms `0.19/0.36/0.71`, topk `0.52/0.63/0.70`) · Xfer `0.65 / 1.14 / 3.69 ms` · Total `2.26 / 3.82 / 7.48 ms` *(RTX 4050: Total `2.90 / 3.91 / 5.47 ms`)* | **T4:** Kernel `38.39× / 42.88× / 79.68×` · Total `27.27× / 30.05× / 40.40×` *(RTX 4050: Total `10.01× / 14.44× / 22.98×`)* | `—` | Số keypoints khớp **100%** với V0 trên 15/15 cặp `standard` (`2223 / 830 / 4246 / 5000 / 5000`...), tất định 100% giữa các lần chạy | Done |
| **V2** | `TBD` | `TBD` | `TBD` | *(Bằng chứng V1 `nsys`: PCIe transfer chiếm ~49% Stage 2 trên T4, `v1_fast_score_kernel` đọc lặp vòng tròn 16 điểm từ global memory & 169 kernel launches Bitonic Sort)* | Giữ dữ liệu trên VRAM (Device-Resident) + Shared-Memory Tile (`16×16` + halo 3 px) cho đường tròn Bresenham & NMS $7\times 7$ | `TBD` | `TBD` | `TBD` | `TBD` | Planned |
| **V3** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V2)* | Block-level compaction / Prefix-sum stream compaction thay global `atomicAdd`, chạy song song Ảnh A & B trên 2 CUDA Streams | `TBD` | `TBD` | `TBD` | `TBD` | Planned |

## Tổng hợp Các Lần Đo V0 vs V1 (`datasets/processed`, TB 5 cặp `standard`, 1 warm-up + 5 timed runs)

| Thiết bị GPU / Chế độ đo | V0 CPU (`S / M / L`) | V1 Compute (`S / M / L`) | Chi tiết Sub-step V1 (`S / M / L`) | V1 Transfer (`S / M / L`) | V1 Compute+Xfer (`S / M / L`) | Speedup Compute | Speedup Comp+Xfer |
|---|---|---|---|---|---|---|---|
| **Google Colab Tesla T4 (`sm_75`, 14.6 GB)** · `./stitch` full pipeline | `61.54 / 114.80 / 302.23 ms` | `1.60 / 2.68 / 3.79 ms` | Score: `0.89 / 1.68 / 2.39` · NMS: `0.19 / 0.36 / 0.71` · Top-K: `0.52 / 0.63 / 0.70 ms` | `0.65 / 1.14 / 3.69 ms` | `2.26 / 3.82 / 7.48 ms` | `38.39× / 42.88× / 79.68×` | `27.27× / 30.05× / 40.40×` |
| **RTX 4050 Laptop GPU (`sm_89`, 6.0 GB)** · `./stitch` full pipeline | `29.00 / 56.50 / 125.72 ms` | `2.34 / 3.18 / 3.60 ms` | Score: `0.63 / 1.12 / 1.44` · NMS: `0.17 / 0.29 / 0.68` · Top-K: `1.54 / 1.77 / 1.48 ms` | `0.56 / 0.73 / 1.87 ms` | `2.90 / 3.91 / 5.47 ms` | `12.41× / 17.78× / 34.93×` | `10.01× / 14.44× / 22.98×` |

## Kiểm thử & Benchmark V1 trên máy có CUDA (`nvcc`)
```powershell
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --config Release --target test_v1_stage2 -j
.\build-cuda\Release\test_v1_stage2.exe
```

## Quy ước cập nhật
- Mốc thời gian V0 là trung bình 5 cặp `standard` trong `datasets/processed/` (đã loại trừ Disk I/O). *(Số liệu midterm cũ trên `data/` trước khi tái tạo dataset là `27.30 / 63.13 / 243.97 ms`.)*
- Khi đo phiên bản GPU, ghi rõ **GPU Device**, tách bạch `kernel_ms` (gồm `score`, `nms`, `bitonic`) và `transfer_ms`, và lưu bằng chứng `nsys`/`ncu`.
- Nếu một ý tưởng tối ưu cho kết quả **chậm hơn** bản trước, vẫn ghi nhận đầy đủ vào bảng và giải thích nguyên nhân.
