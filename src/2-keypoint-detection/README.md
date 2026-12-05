# Stage 2 — Keypoint Detection (FAST-9, NMS & Top-K)

- **Thư mục:** `src/2-keypoint-detection/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `threshold = 20`, `consecutive_pixels = 9`, `use_nms = true`, `nms_radius = 3` (cửa sổ $7\times 7$), `max_keypoints = 5000`, tie-breaking NMS (`ny < y || (ny == y && nx < x)` thắng).
- **Tiêu chí nghiệm thu (V1+ vs V0):** Trùng khớp $\ge 99\%$ tập Top-K keypoints (khớp 100% tập điểm có `response > cutoff` và khớp 100% khi không cắt Top-K); kết quả tất định 100% qua nhiều lần chạy liên tiếp.

## 1. Công việc chính của Stage
- **Vai trò trong pipeline:** Phát hiện các điểm góc (corner keypoints) đặc trưng trên ảnh xám đã làm mượt của cả hai nhánh Ảnh A và Ảnh B, lọc cực đại địa phương và giới hạn tối đa `5000` điểm mạnh nhất để truyền cho Stage 3 (BRIEF-256).
- **Đầu vào:** Ảnh xám đã làm mượt `blur` (`uint8_t`, `W × H`).
- **Đầu ra:** Danh sách `KeyPoint` (tọa độ `(x, y)` và độ mạnh góc `response`), tối đa `5000` điểm.

## 2. Thuật toán lựa chọn & Các bước thực hiện
- **Thuật toán:** **FAST-9** kết hợp **Non-Maximum Suppression (NMS $7\times 7$)** và lọc **Top-$K$ tất định**.
  - *Lý do chọn:* FAST-9 phát hiện dày đặc điểm góc với chi phí tính toán thấp, từng pixel hoàn toàn độc lập nên dễ song song hóa bằng 2D Grid trên GPU.
- **Các bước thực hiện:**
  1. **Kiểm tra nhanh 4 điểm cực (High-Speed Test):** Xét pixel tâm $p$ (bỏ qua viền bán kính 3 px) với ngưỡng `threshold = 20`; kiểm tra 4 điểm trên vòng tròn bán kính 3 (top, bottom, left, right) — phải có ít nhất 3 điểm cùng sáng hơn $I_p + t$ hoặc cùng tối hơn $I_p - t$.
  2. **Kiểm tra vòng tròn Bresenham 16 điểm (FAST-9):** Kiểm tra xem có ít nhất `9` điểm liên tiếp trên vòng tròn 16 pixel cùng sáng hơn $I_p + t$ hoặc cùng tối hơn $I_p - t$ hay không.
  3. **Tính điểm góc (Corner Response Score):** Tính `score` là ngưỡng lớn nhất (hoặc tổng độ lệch tuyệt đối trên cung liên tiếp) để đánh giá độ sắc nét của góc.
  4. **Non-Maximum Suppression ($7\times 7$):** Giữ lại pixel là cực đại trong cửa sổ $7\times 7$ (`nms_radius = 3`) với quy tắc phá hòa tất định (`ny < y || (ny == y && nx < x)` thắng).
  5. **Nén luồng & Chọn Top-$K$ (`K = 5000`):** Thu gọn danh sách ứng viên (`atomicAdd` trên GPU) và sắp xếp theo `(response DESC, y ASC, x ASC)` (`std::partial_sort` trên CPU; **Parallel Bitonic Sort** tự viết trên GPU) để lấy tối đa `5000` keypoints tất định 100%.

## 3. Bảng Tham Số Cố Định (V0–V3)

| Tên tham số | Tên biến trong code | Giá trị | Ý nghĩa | Lý do chọn giá trị này |
|---|---|---|---|---|
| Ngưỡng cường độ sáng FAST | `FASTConfig::threshold` | `20` | Độ chênh lệch mức xám tối thiểu `|I_p - I_c| > threshold` | Mức cân bằng kinh điển cho ảnh ngoài trời/trong nhà: đủ nhạy ở vùng ánh sáng vừa, ít bắt nhiễu hạt |
| Số pixel liên tiếp trên vòng tròn | `FASTConfig::consecutive_pixels` | `9` | Số điểm liên tiếp trên vòng tròn 16 pixel cùng sáng hơn hoặc tối hơn tâm | Cấu hình FAST-9 chuẩn OpenCV cho độ lặp lại (*repeatability*) góc cao nhất trong họ FAST |
| Bật khử cực đại địa phương | `FASTConfig::use_nms` | `true` | Chỉ giữ pixel có `response` lớn nhất trong lân cận | Loại bỏ cụm điểm trùng lặp quanh một góc thật, giúp phân bố keypoint đều và tăng tỉ lệ match đúng |
| Bán kính cửa sổ NMS | `FASTConfig::nms_radius` | `3` (cửa sổ `7×7`) | Bán kính vùng lân cận kiểm tra cực đại địa phương | Khớp với đường kính vòng tròn Bresenham 7 px của FAST, tránh các góc liền kề đè lên nhau |
| Số lượng keypoint tối đa | `FASTConfig::max_keypoints` | `5000` | Giới hạn số điểm đặc trưng mạnh nhất giữ lại mỗi ảnh | Giới hạn chi phí đối sánh all-pairs $O(N_A \cdot N_B)$ ở Stage 4 ở mức $\le 25\text{M}$ cặp, đồng thời đủ dày cho 4K |

## 4. Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-10-24` | Hoàng Ngọc (23120146) | `baseline` | Duyệt toàn ảnh tuần tự (4 điểm cực → 16 điểm Bresenham → score → NMS $7\times 7$ → `partial_sort`) | Cài đặt tuần tự C++17 (`V0-FAST-algorithm.cpp`) làm reference; đo trên `datasets/processed/` (`1280×720` / `1920×1080` / `3840×2160`) | `31.81 ms` / `138.07 ms` / `663.21 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `2026-12-02` | Hoàng Ngọc (23120146) | `feat/v1-stage2` (`c0bc3b1`) | Xử lý pixel tuần tự tăng mạnh theo độ phân giải; trên **Google Colab Tesla T4 (`sm_75`)**, `nsys` (4K) ghi nhận `v1_fast_score_kernel` (`1.9%`, `1.01 ms/ảnh`), `v1_fast_nms_compact_kernel` (`0.8%`, `0.41 ms/ảnh`), `v1_bitonic_sort_step_kernel` (`0.4%`, 169 bước/run) và PCIe transfer chiếm `49.3%` tổng thời gian Stage 2 (`3.69 / 7.48 ms` ở `large`) *(V0 cùng phiên T4: `61.54 / 114.80 / 302.23 ms`)* | Basic CUDA (100% tự viết, **không dùng Thrust/CUB/NPP**): 2D Grid Score (`v1_fast_score_kernel`, `16×16`) + 2D Grid NMS & `atomicAdd` compaction (`v1_fast_nms_compact_kernel`) + kernel tự viết **Parallel Bitonic Sort** (`v1_bitonic_sort_step_kernel`) sắp xếp theo `(response DESC, y ASC, x ASC)` để chọn Top-K tất định 100% | **T4:** Kernel `1.60 / 2.68 / 3.79 ms` (score `0.89/1.68/2.39`, nms `0.19/0.36/0.71`, topk `0.52/0.63/0.70`) · Xfer `0.65 / 1.14 / 3.69 ms` · Total `2.26 / 3.82 / 7.48 ms` *(RTX 4050: Total `2.90 / 3.91 / 5.47 ms`)* | **T4:** Kernel `38.39× / 42.88× / 79.68×` · Total `27.27× / 30.05× / 40.40×` *(RTX 4050: Total `10.01× / 14.44× / 22.98×`)* | `—` | Số keypoints khớp **100%** với V0 trên 15/15 cặp `standard` (`2223 / 830 / 4246 / 5000 / 5000`...), tất định 100% giữa các lần chạy | Done |
| **V2** | `2026-12-02` | Hoàng Ngọc (23120146) | `2df78b5` / `3cee4f3` | *(V1 `nsys`: PCIe transfer chiếm ~49% Stage 2 trên T4; cần giữ `d_scores` & `d_keypoints` trên VRAM)* | **Không thay đổi kernel tính toán so với V1** (`score`, `nms_compact`, `bitonic_sort`); nâng cấp lên **Device-Resident VRAM (`GpuPipelineWorkspace`)** + chạy song song Ảnh A & B trên **2 CUDA Streams (`streamA`/`streamB`)**, chỉ D2H đúng 4 byte `count` | **T4:** Compute `1.89` / `3.51` / `4.01 ms` (Score `0.80/1.57/2.34`, NMS `0.17/0.38/0.65`, Top-K `0.91/1.56/1.02`) · Xfer `0.015` / `0.018` / `0.016 ms` (`41.66× / 62.46× / 222.10×↓` vs V1) · Total `1.90` / `3.53` / `4.02 ms` | **T4:** Total `32.39× / 32.52× / 75.18×` *(vs V0 T4)* | vs V1 (Total T4): `1.19× / 1.08× / 1.86×` | **100% bit-exact** vs V1 (`23/23` cặp hợp lệ) | Done |
| **V3** | `2026-12-05` | Hoàng Ngọc (23120146) | `19fca88` (#23) | *(Theo APOD sau V2: Stage 2 chỉ chiếm `5.3%` tổng thời gian 4K trên T4 so với Stage 6 `58.5%`)* | **Không thay đổi so với V2** — `V3PipelineRunner` tái sử dụng trực tiếp launcher `V2_stage2_launch` (`src/pipeline/v2_stages_1to5.cu`) trên 2 CUDA Streams; tối ưu Bitonic Sort Top-K được để dành cho V4 | Kế thừa V2 (`~1.90 / 3.53 / 4.02 ms` trên T4) | Kế thừa V2 | `1.00×` (Không thay đổi) | **100% bit-exact** vs V2 (`test_v3_pipeline`) | Done (Không thay đổi) |
| **V4** | `2026-12-06` | Hoàng Ngọc (23120146) | `feat/v4-stage2-radix` | *(Bằng chứng `nsys` V3 trên T4: `v2_bitonic_sort_step_kernel` phát tới `507` kernel launches cho 3 lần chạy (`169` launches/run) và Stage 2 chiếm `20.1%` Wall Time ở 720p; `v2_fast_score_kernel` đọc lặp vòng tròn 16 điểm từ global memory)* | `V4-FAST.cu` tích hợp vào `V4PipelineRunner` (`--version 4`): **(1)** `v4_fast_score_smem_kernel` nạp **Shared-Memory Tile `22×22`** (`16×16` + halo 3 px) qua `__ldg()`; **(2)** Đóng gói khóa 64-bit không mất mát `(inv_score, y, x)` và sắp xếp bằng **1-Bit GPU Radix Sort** (Counting Sort bit `0/1` sử dụng **`noOneBefore`** tính bằng **Blelloch Work-Efficient Parallel Exclusive Scan** 2 tầng với padding tránh bank conflict, 100% tự viết không dùng Thrust/CUB) | Chờ đo trên Colab T4 qua `V4_T4_experiment.ipynb` | Chờ đo T4 | Chờ đo T4 | **100% bit-exact** vs V0–V3 (`test_v4_pipeline`: khớp tuyệt đối số keypoints, matches, inliers, `max_px_diff = 0`) | Done |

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
