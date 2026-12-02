# Stage 5 — Homography Estimation (RANSAC 4-Point Normalized DLT)

- **Thư mục:** `src/5-homography-estimation/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `max_iterations = 1000`, `inlier_threshold = 3.0 * max(1.0, W_A / 1280.0)`, `seed = 42` (LCG tất định), kiểm tra thẳng hàng `|cross| < 1e-4`, chuẩn hóa Hartley + khử Gauss $8\times 8$ bằng **`double`**.
- **Tiêu chí nghiệm thu (V1+ vs V0):** Trên cùng tập correspondences đầu vào, `MACE(H_V1, H_V0) < 0.01 px`, khớp `inlier_count` và `avg_inlier_error`.

## Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-11-30` | Lê Đức Thành, Hoàng Ngọc | `baseline` | Vòng lặp 1000 giả thuyết tuần tự (lấy mẫu → DLT $8\times 8$ → đếm inliers toàn bộ matches) | Cài đặt tuần tự C++17 (`V0-homography-algorithm.cpp`) làm reference; đo lại cùng máy & `datasets/processed` (`M ≈ 1133 / 1355 / 1773`) | `15.40 ms` / `17.11 ms` / `19.88 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `2026-11-30` | Lê Đức Thành (23120165) | `feat/v1-stage5` | 1000 giả thuyết RANSAC độc lập nhau; bottleneck nằm ở `v1_ransac_eval_kernel` (~96–98% thời gian GPU) do phép chia/căn **FP64 (`double`)** chạy ở tỉ lệ `1/32` trên Turing. Đo rời (`test_v1_stage5`) trên **GTX 1650 (`sm_75`)** | Basic CUDA: upload bảng 1000×4 mẫu LCG (`sampling < 0.02 ms`); 1 thread/giả thuyết (`block = 128`) cho `v1_ransac_dlt_kernel` (`double`) và `v1_ransac_eval_kernel` (`double`) | DLT: `0.10` / `0.09` / `0.10 ms` · Eval: `2.60` / `3.11` / `4.06 ms` · Xfer: `0.11` / `0.10` / `0.11 ms` · Total: `2.81` / `3.31` / `4.27 ms` | Kernel: `5.70×` / `5.34×` / `4.77×` · Total: `5.47×` / `5.17×` / `4.65×` | `—` | **`MACE = 0.00e+00 px`** (`< 0.01 px`), khớp 100% `inlier_count` & `inlier_indices` (15/15 cặp chuẩn) | Done |
| **V1 (Full Pipeline)** | `2026-12-02` | Nhóm 03 | `c0bc3b1` | Đo đồng bộ toàn pipeline `./stitch` trên **Google Colab Tesla T4 (`sm_75`)** & **RTX 4050 (`sm_89`)** (`datasets/processed`, 5 cặp `standard`). `nsys` trên T4 (4K): `v1_ransac_eval_kernel` là **kernel nặng thứ 4 toàn pipeline** (`8.8%` GPU kernel time, `9.54 ms` trên `site_01` 4K; `v1_ransac_dlt_kernel` chỉ `0.1%`) do giới hạn FP64 (`1/32` FP32) + occupancy thấp (1000 thread) | Tích hợp vào `V1PipelineRunner` (`--version 1`), giữ nguyên 100% tham số V0 (xem bảng đối chiếu đa GPU bên dưới) | **T4:** Compute `3.40 / 4.39 / 4.88 ms` (eval `3.26/4.24/4.75`) · Xfer `0.09 / 0.10 / 0.11 ms` · Total `3.49 / 4.48 / 4.99 ms` *(RTX 4050: Total `2.64 / 3.03 / 3.20 ms`)* | **T4:** Compute `6.43× / 5.29× / 6.09×` · Total `6.26× / 5.17× / 5.96×` *(RTX 4050: Total `3.70× / 3.59× / 3.89×`)* | `—` | `MACE V1 vs GT` TB: `2.034 / 2.875 / 2.658 px` (tương đương V0 `3.411 / 2.197 / 3.427 px`) | Done |
| **V2** | `TBD` | `TBD` | `TBD` | *(Bằng chứng V1 `nsys`: `v1_ransac_eval_kernel` chiếm `8.8%` GPU time trên T4 do FP64 `1/32` & chỉ có 1000 threads)* | Device-Resident VRAM (nhận trực tiếp matches từ Stage 4) + đánh giá dùng `float` ở bước chiếu reprojection nếu độ lệch đảm bảo ngưỡng | `TBD` | `TBD` | `TBD` | `TBD` | Planned |
| **V3** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V2: tải không đều giữa 1000 thread đánh giá inliers)* | 1 warp (hoặc 1 block) / giả thuyết + **warp-shuffle reduction (`__shfl_down_sync`)** đếm inliers song song + chọn `best_H` ngay trên GPU | `TBD` | `TBD` | `TBD` | `TBD` | Planned |

## Tổng hợp Các Lần Đo V0 vs V1 (`datasets/processed`, TB 5 cặp `standard`, 1 warm-up + 5 timed runs)

| Thiết bị GPU / Chế độ đo | V0 CPU (`S / M / L`) | V1 Compute (`S / M / L`) | Chi tiết Sub-step V1 (`S / M / L`) | V1 Transfer (`S / M / L`) | V1 Compute+Xfer (`S / M / L`) | Speedup Compute | Speedup Comp+Xfer |
|---|---|---|---|---|---|---|---|
| **Google Colab Tesla T4 (`sm_75`, 14.6 GB)** · `./stitch` full pipeline | `21.83 / 23.20 / 29.73 ms` | `3.40 / 4.39 / 4.88 ms` | Sample: `0.03/0.03/0.03` · DLT: `0.11/0.11/0.10` · Eval: `3.26/4.24/4.75 ms` | `0.09 / 0.10 / 0.11 ms` | `3.49 / 4.48 / 4.99 ms` | `6.43× / 5.29× / 6.09×` | `6.26× / 5.17× / 5.96×` |
| **RTX 4050 Laptop GPU (`sm_89`, 6.0 GB)** · `./stitch` full pipeline | `9.76 / 10.88 / 12.44 ms` | `2.39 / 2.81 / 2.96 ms` | Sample: `0.02/0.01/0.01` · DLT: `0.07/0.07/0.06` · Eval: `2.31/2.73/2.89 ms` | `0.24 / 0.22 / 0.24 ms` | `2.64 / 3.03 / 3.20 ms` | `4.08× / 3.87× / 4.21×` | `3.70× / 3.59× / 3.89×` |
| **GTX 1650 (`sm_75`, Local)** · `test_v1_stage5` rời | `15.40 / 17.11 / 19.88 ms` | `2.70 / 3.20 / 4.16 ms` | DLT: `0.10/0.09/0.10` · Eval: `2.60/3.11/4.06 ms` | `0.11 / 0.10 / 0.11 ms` | `2.81 / 3.31 / 4.27 ms` | `5.70× / 5.34× / 4.77×` | `5.47× / 5.17× / 4.65×` |

## Quy ước cập nhật
- Mốc thời gian V0 & V1 được đo trên cùng máy (CPU + NVIDIA GeForce GTX 1650 `sm_75`) với trung bình 5 cặp `standard` trong `datasets/processed/` (1 warmup + 5 timed runs, đã loại trừ Disk I/O). *(Số liệu midterm cũ trên `data/` trước khi tái tạo dataset là `3.27 / 3.21 / 2.10 ms`.)*
- Lưu ý phân tích: vì số mẫu $M$ nhỏ và GPU phổ thông/T4 bị giới hạn hiệu năng FP64 (`1/32` FP32), Stage 5 ở V1 có thể không tăng tốc mạnh (thậm chí đi ngang so với CPU) — cần phân tích trung thực dựa trên số liệu `nsys`/`ncu`.
- Nếu một ý tưởng tối ưu cho kết quả **chậm hơn** bản trước, vẫn ghi nhận đầy đủ vào bảng và giải thích nguyên nhân.
