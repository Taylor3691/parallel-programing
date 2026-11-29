# Stage 5 — Homography Estimation (RANSAC 4-Point Normalized DLT)

- **Thư mục:** `src/5-homography-estimation/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `max_iterations = 1000`, `inlier_threshold = 3.0 * max(1.0, W_A / 1280.0)`, `seed = 42` (LCG tất định), kiểm tra thẳng hàng `|cross| < 1e-4`, chuẩn hóa Hartley + khử Gauss $8\times 8$ bằng **`double`**.
- **Tiêu chí nghiệm thu (V1+ vs V0):** Trên cùng tập correspondences đầu vào, `MACE(H_V1, H_V0) < 0.01 px`, khớp `inlier_count` và `avg_inlier_error`.

## Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-10-25` | Lê Đức Thành, Hoàng Ngọc | `baseline` | Vòng lặp 1000 giả thuyết tuần tự (lấy mẫu → DLT $8\times 8$ → đếm inliers toàn bộ matches) | Cài đặt tuần tự C++17 (`V0-homography-algorithm.cpp`) làm reference | `3.27 ms` / `3.21 ms` / `2.10 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `TBD` | `TBD` | `TBD` | 1000 giả thuyết RANSAC độc lập nhau (cần chạy trên GPU đúng chuẩn đề bài) | Basic CUDA: upload bảng 1000×4 mẫu LCG; 1 thread/giả thuyết cho `v1_ransac_dlt_kernel` (`double`) và `v1_ransac_eval_kernel` | `TBD` | `TBD` | `TBD` | `TBD` (`MACE < 0.01 px`) | Planned |
| **V2** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V1: H2D/D2H & giới hạn FP64 trên GPU consumer/T4)* | Device-Resident VRAM (nhận trực tiếp matches từ Stage 4) + đánh giá dùng `float` ở bước chiếu reprojection nếu độ lệch đảm bảo ngưỡng | `TBD` | `TBD` | `TBD` | `TBD` | Planned |
| **V3** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V2: tải không đều giữa 1000 thread đánh giá inliers)* | 1 warp (hoặc 1 block) / giả thuyết + **warp-shuffle reduction (`__shfl_down_sync`)** đếm inliers song song + chọn `best_H` ngay trên GPU | `TBD` | `TBD` | `TBD` | `TBD` | Planned |

## Quy ước cập nhật
- Mốc thời gian V0 là trung bình 5 cặp `standard` trong `output/v0/` (đã loại trừ Disk I/O).
- Lưu ý phân tích: vì số mẫu $M$ nhỏ và GPU phổ thông/T4 bị giới hạn hiệu năng FP64 (`1/32` FP32), Stage 5 ở V1 có thể không tăng tốc mạnh (thậm chí đi ngang so với CPU) — cần phân tích trung thực dựa trên số liệu `nsys`/`ncu`.
- Nếu một ý tưởng tối ưu cho kết quả **chậm hơn** bản trước, vẫn ghi nhận đầy đủ vào bảng và giải thích nguyên nhân.
