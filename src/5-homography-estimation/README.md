# Stage 5 — Homography Estimation (RANSAC 4-Point Normalized DLT)

- **Thư mục:** `src/5-homography-estimation/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `max_iterations = 1000`, `inlier_threshold = 3.0 * max(1.0, W_A / 1280.0)`, `seed = 42` (LCG tất định), kiểm tra thẳng hàng `|cross| < 1e-4`, chuẩn hóa Hartley + khử Gauss $8\times 8$ bằng **`double`**.
- **Tiêu chí nghiệm thu (V1+ vs V0):** Trên cùng tập correspondences đầu vào, `MACE(H_V1, H_V0) < 0.01 px`, khớp `inlier_count` và `avg_inlier_error`.

## 1. Công việc chính của Stage
- **Vai trò trong pipeline:** Ước lượng ma trận biến đổi phối cảnh phẳng $H \in \mathbb{R}^{3\times 3}$ ánh xạ tọa độ từ Ảnh B sang hệ tọa độ Ảnh A từ tập cặp điểm khớp (có lẫn ngoại lai/nhiễu) của Stage 4, làm đầu vào hình học cho Stage 6.
- **Đầu vào:** Danh sách cặp điểm tương ứng `(pt_a, pt_b)` từ Stage 4 và danh sách keypoints Stage 3.
- **Đầu ra:** Ma trận `best_H` ($3\times 3$ `double`, chuẩn hóa $H_{22} = 1$), `inlier_count`, `inlier_indices` và `avg_inlier_error`.

## 2. Thuật toán lựa chọn & Các bước thực hiện
- **Thuật toán:** **RANSAC (Random Sample Consensus)** kết hợp **4-Point Normalized DLT (Direct Linear Transform)** dùng độ chính xác **`double` (FP64)**.
  - *Lý do chọn:* Kháng tốt ngoại lai từ vùng lặp họa tiết hoặc vật thể chuyển động; chuẩn hóa Hartley đảm bảo ổn định số học khi giải hệ DLT; 1000 giả thuyết RANSAC hoàn toàn độc lập nên có thể đánh giá song song trên GPU.
- **Các bước thực hiện:**
  1. **Lấy mẫu tất định (`max_iterations = 1000`, `seed = 42`):** Dùng LCG tạo sẵn 1000 bộ 4 chỉ số không trùng nhau từ tập correspondences.
  2. **Kiểm tra thẳng hàng (Collinearity Check):** Loại bỏ mẫu suy biến nếu tích có hướng của bất kỳ bộ 3 điểm nào trong 4 điểm nhỏ hơn `1e-4`.
  3. **Chuẩn hóa Hartley & Giải DLT $8\times 8$:** Dịch chuyển và co giãn hai tập 4 điểm về tâm $(0,0)$ với khoảng cách trung bình $\sqrt{2}$, lập hệ tuyến tính $8\times 8$, giải bằng khử Gauss có chọn trụ từng phần (*partial pivoting*) trên `double`, sau đó giải chuẩn hóa $H = T_A^{-1} \tilde{H} T_B$.
  4. **Đánh giá Inliers:** Chiếu toàn bộ điểm B qua $H$ và tính sai số tái chiếu đối xứng/thuận; điểm có sai số `< inlier_threshold` (`3.0 * max(1.0, W_A / 1280.0)`) được tính là inlier.
  5. **Chọn giả thuyết tốt nhất (`best_H`):** Chọn $H$ có `inlier_count` lớn nhất (nếu hòa thì chọn `avg_inlier_error` nhỏ nhất).

## 3. Bảng Tham Số Cố Định (V0–V3)

| Tên tham số | Tên biến trong code | Giá trị | Ý nghĩa | Lý do chọn giá trị này |
|---|---|---|---|---|
| Số vòng lặp RANSAC | `HomographyConfig::max_iterations` | `1000` | Số giả thuyết 4 điểm được sinh và đánh giá | Đảm bảo xác suất tìm đúng tập inlier $> 99\%$ ngay cả khi tỉ lệ ngoại lai lên tới ~50%, đồng thời vừa đủ 1000 luồng GPU |
| Ngưỡng sai số Inlier | `HomographyConfig::inlier_threshold` | `3.0` px *(scale theo ảnh: `3.0 * max(1.0, W_A / 1280.0)`)* | Sai số tái chiếu tối đa tính theo pixel để coi là inlier | `3.0 px` ở chuẩn 720p và tự co giãn tuyến tính theo chiều rộng ảnh giúp giữ độ khắt khe đồng nhất từ 720p tới 4K |
| Seed bộ sinh ngẫu nhiên LCG | `HomographyConfig::seed` | `42` | Hạt giống cố định cho bộ sinh chỉ số mẫu LCG | Đảm bảo 1000 bộ 4 điểm được lấy mẫu giống hệt nhau giữa V0–V3, giúp kiểm chứng `MACE < 0.01 px` |
| Ngưỡng kiểm tra thẳng hàng | `eps` (`V0__homography_check_collinear`) | `1e-4` | Ngưỡng trị tuyệt đối tích có hướng phát hiện 3 điểm thẳng hàng | Loại các bộ 4 điểm suy biến trước khi giải DLT $8\times 8$, tránh ma trận suy biến hoặc nghiệm nổ vô cực |

## 4. Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-11-30` | Lê Đức Thành, Hoàng Ngọc | `baseline` | Vòng lặp 1000 giả thuyết tuần tự (lấy mẫu → DLT $8\times 8$ → đếm inliers toàn bộ matches) | Cài đặt tuần tự C++17 (`V0-homography-algorithm.cpp`) làm reference; đo lại cùng máy & `datasets/processed` (`M ≈ 1133 / 1355 / 1773`) | `15.40 ms` / `17.11 ms` / `19.88 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `2026-11-30` | Lê Đức Thành (23120165) | `feat/v1-stage5` | 1000 giả thuyết RANSAC độc lập nhau; bottleneck nằm ở `v1_ransac_eval_kernel` (~96–98% thời gian GPU) do phép chia/căn **FP64 (`double`)** chạy ở tỉ lệ `1/32` trên Turing. Đo rời (`test_v1_stage5`) trên **GTX 1650 (`sm_75`)** | Basic CUDA: upload bảng 1000×4 mẫu LCG (`sampling < 0.02 ms`); 1 thread/giả thuyết (`block = 128`) cho `v1_ransac_dlt_kernel` (`double`) và `v1_ransac_eval_kernel` (`double`) | DLT: `0.10` / `0.09` / `0.10 ms` · Eval: `2.60` / `3.11` / `4.06 ms` · Xfer: `0.11` / `0.10` / `0.11 ms` · Total: `2.81` / `3.31` / `4.27 ms` | Kernel: `5.70×` / `5.34×` / `4.77×` · Total: `5.47×` / `5.17×` / `4.65×` | `—` | **`MACE = 0.00e+00 px`** (`< 0.01 px`), khớp 100% `inlier_count` & `inlier_indices` (15/15 cặp chuẩn) | Done |
| **V1 (Full Pipeline)** | `2026-12-02` | Nhóm 03 | `c0bc3b1` | Đo đồng bộ toàn pipeline `./stitch` trên **Google Colab Tesla T4 (`sm_75`)** & **RTX 4050 (`sm_89`)** (`datasets/processed`, 5 cặp `standard`). `nsys` trên T4 (4K): `v1_ransac_eval_kernel` là **kernel nặng thứ 4 toàn pipeline** (`8.8%` GPU kernel time, `9.54 ms` trên `site_01` 4K; `v1_ransac_dlt_kernel` chỉ `0.1%`) do giới hạn FP64 (`1/32` FP32) + occupancy thấp (1000 thread) | Tích hợp vào `V1PipelineRunner` (`--version 1`), giữ nguyên 100% tham số V0 (xem bảng đối chiếu đa GPU bên dưới) | **T4:** Compute `3.40 / 4.39 / 4.88 ms` (eval `3.26/4.24/4.75`) · Xfer `0.09 / 0.10 / 0.11 ms` · Total `3.49 / 4.48 / 4.99 ms` *(RTX 4050: Total `2.64 / 3.03 / 3.20 ms`)* | **T4:** Compute `6.43× / 5.29× / 6.09×` · Total `6.26× / 5.17× / 5.96×` *(RTX 4050: Total `3.70× / 3.59× / 3.89×`)* | `—` | `MACE V1 vs GT` TB: `2.034 / 2.875 / 2.658 px` (tương đương V0 `3.411 / 2.197 / 3.427 px`) | Done |
| **V2** | `2026-12-02` | Hoàng Ngọc (23120146) | `2df78b5` / `3cee4f3` | *(V1 `nsys`: `v1_ransac_eval_kernel` chiếm `8.8%` GPU kernel time ở 4K do FP64 `1/32` trên Turing & 1000 threads)* | **Không thay đổi kernel DLT/RANSAC so với V1**; nâng cấp lên **Device-Resident VRAM** (đọc trực tiếp correspondences từ Stage 4 trên VRAM, không nạp lại từ Host), chỉ D2H ma trận `best_H` & thống kê inlier | **T4:** Compute `2.55` / `3.62` / `4.28 ms` (Sample `0.022/0.025/0.028`, DLT `0.082/0.095/0.091`, Eval `2.44/3.50/4.17`) · Xfer `0.026` / `0.030` / `0.036 ms` (`3.27× / 3.07× / 2.61×↓` vs V1) · Total `2.58` / `3.65` / `4.32 ms` | **T4:** Total `8.46× / 6.36× / 6.88×` *(vs V0 T4)* | vs V1 (Total T4): `1.35× / 1.23× / 1.16×` | **100% bit-exact** vs V1 (`23/23` cặp hợp lệ) | Done |
| **V3** | `2026-12-05` | Hoàng Ngọc (23120146) | `19fca88` (#23) | *(Theo APOD sau V2: Stage 5 chiếm `5.6%` tổng thời gian 4K trên T4 do giới hạn phần cứng FP64 `1/32` trên T4; V3 ưu tiên tối ưu Stage 6, 1, 3, 4 trước và giữ nguyên FP64 để bảo toàn `MACE`)* | **Không thay đổi so với V2** — `V3PipelineRunner` tái sử dụng trực tiếp launcher `V2_stage5_launch` (`src/pipeline/v2_stages_1to5.cu`); các tối ưu warp-level reduction / mixed precision được để dành cho V4 | Kế thừa V2 (`~2.58 / 3.65 / 4.32 ms` trên T4) | Kế thừa V2 | `1.00×` (Không thay đổi) | **100% bit-exact** vs V2 (`test_v3_pipeline`) | Done (Không thay đổi) |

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
