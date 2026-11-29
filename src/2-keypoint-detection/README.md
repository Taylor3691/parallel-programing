# Stage 2 — Keypoint Detection (FAST-9, NMS & Top-K)

- **Thư mục:** `src/2-keypoint-detection/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `threshold = 20`, `consecutive_pixels = 9`, `use_nms = true`, `nms_radius = 3` (cửa sổ $7\times 7$), `max_keypoints = 5000`, tie-breaking NMS (`ny < y || (ny == y && nx < x)` thắng).
- **Tiêu chí nghiệm thu (V1+ vs V0):** Trùng khớp $\ge 99\%$ tập Top-K keypoints; kết quả tất định 100% qua nhiều lần chạy.

## Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-10-24` | Hoàng Ngọc | `baseline` | Duyệt toàn ảnh tuần tự (4 điểm cực → 16 điểm Bresenham → score → NMS $7\times 7$ → `partial_sort`) | Cài đặt tuần tự C++17 (`V0-FAST-algorithm.cpp`) làm reference | `27.30 ms` / `63.13 ms` / `243.97 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `TBD` | `TBD` | `TBD` | Xử lý pixel tuần tự tăng tuyến tính theo độ phân giải ảnh (4K tốn ~244 ms) | Basic CUDA (100% tự viết, không dùng Thrust): 2D Grid Score (`v1_fast_score_kernel`) + 2D Grid NMS (`atomicAdd`) + kernel tự viết **Parallel Bitonic Sort** chọn Top-K tất định | `TBD` | `TBD` | `TBD` | `TBD` (`>= 99%` overlap) | Planned |
| **V2** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V1: global atomic contention & H2D/D2H)* | Giữ dữ liệu trên VRAM (Device-Resident) + Shared-Memory Tile cho đọc đường tròn Bresenham & NMS $7\times 7$ | `TBD` | `TBD` | `TBD` | `TBD` | Planned |
| **V3** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V2)* | Block-level compaction / Prefix-sum stream compaction thay global `atomicAdd`, chạy song song Ảnh A & B trên 2 CUDA Streams | `TBD` | `TBD` | `TBD` | `TBD` | Planned |

## Quy ước cập nhật
- Mốc thời gian V0 là trung bình 5 cặp `standard` trong `output/v0/` (đã loại trừ Disk I/O).
- Khi đo phiên bản GPU, ghi rõ **GPU Device**, tách bạch `kernel_ms` và `transfer_ms`, và lưu bằng chứng `nsys`/`ncu`.
- Nếu một ý tưởng tối ưu cho kết quả **chậm hơn** bản trước, vẫn ghi nhận đầy đủ vào bảng và giải thích nguyên nhân.
