# Stage 2 — Keypoint Detection (FAST-9, NMS & Top-K)

- **Thư mục:** `src/2-keypoint-detection/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `threshold = 20`, `consecutive_pixels = 9`, `use_nms = true`, `nms_radius = 3` (cửa sổ $7\times 7$), `max_keypoints = 5000`, tie-breaking NMS (`ny < y || (ny == y && nx < x)` thắng).
- **Tiêu chí nghiệm thu (V1+ vs V0):** Trùng khớp $\ge 99\%$ tập Top-K keypoints (khớp 100% tập điểm có `response > cutoff` và khớp 100% khi không cắt Top-K); kết quả tất định 100% qua nhiều lần chạy liên tiếp.

## Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-10-24` | Hoàng Ngọc (23120146) | `baseline` | Duyệt toàn ảnh tuần tự (4 điểm cực → 16 điểm Bresenham → score → NMS $7\times 7$ → `partial_sort`) | Cài đặt tuần tự C++17 (`V0-FAST-algorithm.cpp`) làm reference; đo trên `datasets/processed/` (`1280×720` / `1920×1080` / `3840×2160`) | `31.81 ms` / `138.07 ms` / `663.21 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `2026-12-01` | Hoàng Ngọc (23120146) | `feat/v1-stage2` | Xử lý pixel tuần tự tăng mạnh theo độ phân giải ảnh (4K tốn `663.21 ms`) | Basic CUDA (100% tự viết, **không dùng Thrust/CUB/NPP**): 2D Grid Score (`v1_fast_score_kernel`, `16×16`) + 2D Grid NMS & `atomicAdd` compaction (`v1_fast_nms_compact_kernel`) + kernel tự viết **Parallel Bitonic Sort** (`v1_bitonic_sort_step_kernel`) sắp xếp theo `(response DESC, y ASC, x ASC)` để chọn Top-K tất định 100% | *(Pending GPU benchmark run — build `test_v1_stage2` với `nvcc`)* | *(Pending GPU run)* | `—` | *(Sẵn sàng kiểm chứng bằng `test_v1_stage2`)* | Implemented (Pending GPU Bench) |
| **V2** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V1: global atomic contention, đọc lặp vòng tròn 16 điểm & NMS $7\times 7$, H2D/D2H)* | Giữ dữ liệu trên VRAM (Device-Resident) + Shared-Memory Tile (`16×16` + halo 3 px) cho đường tròn Bresenham & NMS $7\times 7$ | `TBD` | `TBD` | `TBD` | `TBD` | Planned |
| **V3** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V2)* | Block-level compaction / Prefix-sum stream compaction thay global `atomicAdd`, chạy song song Ảnh A & B trên 2 CUDA Streams | `TBD` | `TBD` | `TBD` | `TBD` | Planned |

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
