# Báo cáo Đánh giá & Profiling Pipeline V2 (Device-Resident CUDA + Pinned Memory + 2-Stream Concurrency) trên NVIDIA Tesla T4

## 1. Cấu hình phần cứng & Môi trường đo (Google Colab)

| Thành phần | Thông số thực tế (`env_info.txt`) |
|---|---|
| **GPU** | NVIDIA Tesla T4 (15,360 MiB VRAM, Turing `sm_75`) |
| **Driver & CUDA** | NVIDIA Driver `580.82.07` · `nvcc 13.0.88` (biên dịch `-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75`) |
| **CPU** | Intel(R) Xeon(R) CPU @ 2.00 GHz (2 vCPUs, 38.5 MiB L3 cache) |
| **Hệ điều hành** | Ubuntu 24.04.4 LTS (Noble Numbat) · Linux x86_64 |
| **Quy chuẩn đo** | `1` warmup + `5` timed runs (`--runs 5`) cho mỗi cặp ảnh; so sánh trực tiếp V0 vs V1 vs V2 trên bộ `datasets/processed/` (5 cặp `standard` + 3 cặp `challenging` × 3 độ phân giải `720p`, `1080p`, `4K`) |
| **Kiểm chứng đúng đắn** | `test_benchmark` (12/12 PASS), `test_v2_pipeline` (PASS), và đối chiếu 100% bit-exact trên `datasets/`: **`max_H_diff = 0.000e+00`**, **`max_px_diff = 0 px`**, **`PSNR = 99.99 dB`**, **`SSIM = 1.00000`** so với V1 & `MACE vs H_gt` đồng nhất với V1 |

---

## 2. Bảng tổng hợp hiệu năng toàn pipeline: V0 vs V1 vs V2 (Trung bình 5 cặp `standard`)

| Độ phân giải | Số cặp | V0 CPU (ms) | V1 Wall (ms) | **V2 Wall (ms)** | V2 Min / Max (ms) | V1 PureComp | V2 PureComp | V1 Xfer | V2 Xfer | V1 Host Glue | V2 Host Glue | **Speedup V2 / V1** | **Speedup V2 / V0** |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Small (1280×720)** | 5 | 943.73 | 40.60 | **12.32** | 9.48 / 15.91 | 12.56 | 11.76 | 5.63 | 0.92 | 22.41 | 0.08 | **3.30×** | **76.59×** |
| **Medium (1920×1080)** | 5 | 1555.27 | 82.97 | **24.29** | 16.51 / 34.20 | 23.39 | 22.35 | 11.25 | 1.93 | 48.33 | 0.51 | **3.42×** | **64.04×** |
| **Large (3840×2160)** | 5 | 4831.71 | 291.96 | **71.98** | 64.04 / 92.26 | 61.07 | 52.39 | 42.34 | 7.36 | 188.55 | 12.23 | **4.06×** | **67.12×** |

### Nhận xét tổng quan
- **Triệt tiêu Host Glue Overhead:** Nhờ giữ toàn bộ dữ liệu trung gian trên VRAM (`GpuPipelineWorkspace`) và tái sử dụng bộ nhớ qua các lần chạy, `Host Glue Overhead` giảm từ **`22.41 → 0.08 ms`** (720p, **280×↓**), **`48.33 → 0.51 ms`** (1080p, **94.8×↓**) và **`188.55 → 12.23 ms`** (4K, **15.4×↓**).
- **Giảm mạnh PCIe Transfer:** Dùng bộ nhớ Pinned (`cudaHostAlloc`) và bỏ truyền trung gian giữa các stage giúp tổng `PCIe Transfer` giảm **`5.75× – 6.14×`** trên cả 3 độ phân giải (`42.34 → 7.36 ms` ở 4K).
- **Vượt dự phóng ban đầu:** Tổng `Wall Time` trên T4 đạt **`12.32 ms` / `24.29 ms` / `71.98 ms`** (nhanh hơn mức dự phóng `14–22 / 30–45 / 75–105 ms`), đạt tăng tốc **`3.30× – 4.06×` so với V1** và **`64.04× – 76.59×` so với V0**.

---

## 3. Phân tích PCIe Transfer chi tiết từng Stage (Chứng minh Device-Resident + Pinned DMA)

### 3.1. Small (1280×720)
| Thành phần truyền (`Transfer Metric`) | V1 Avg (ms) | V2 Avg (ms) | V2 Min / Max (ms) | Mức giảm |
|---|---:|---:|---|---:|
| Stage 1 (`s1_transfer_ms`: H2D A/B) | 1.806 | 0.476 | 0.470 / 0.496 | 3.79× |
| Stage 2 (`s2_transfer_ms`: 4B count D2H) | 0.622 | 0.015 | 0.008 / 0.023 | 40.62× |
| Stage 3 (`s3_transfer_ms`: 4B valid D2H) | 0.721 | 0.015 | 0.007 / 0.022 | 47.77× |
| Stage 4 (`s4_transfer_ms`: compact matches) | 0.110 | 0.014 | 0.009 / 0.020 | 7.59× |
| Stage 5 (`s5_transfer_ms`: `best_H` + inliers) | 0.089 | 0.030 | 0.021 / 0.049 | 3.02× |
| Stage 6 (`s6_transfer_ms`: 4-chunk pano D2H) | 2.283 | 0.367 | 0.356 / 0.379 | 6.22× |
| **Total PCIe Transfer** | **5.632** | **0.918** | **0.889 / 0.945** | **6.14×** |

### 3.2. Medium (1920×1080)
| Thành phần truyền (`Transfer Metric`) | V1 Avg (ms) | V2 Avg (ms) | V2 Min / Max (ms) | Mức giảm |
|---|---:|---:|---|---:|
| Stage 1 (`s1_transfer_ms`: H2D A/B) | 3.760 | 1.045 | 1.036 / 1.063 | 3.60× |
| Stage 2 (`s2_transfer_ms`: 4B count D2H) | 1.121 | 0.016 | 0.011 / 0.027 | 71.21× |
| Stage 3 (`s3_transfer_ms`: 4B valid D2H) | 1.232 | 0.017 | 0.012 / 0.022 | 72.56× |
| Stage 4 (`s4_transfer_ms`: compact matches) | 0.132 | 0.015 | 0.008 / 0.020 | 8.79× |
| Stage 5 (`s5_transfer_ms`: `best_H` + inliers) | 0.095 | 0.031 | 0.024 / 0.044 | 3.10× |
| Stage 6 (`s6_transfer_ms`: 4-chunk pano D2H) | 4.912 | 0.808 | 0.783 / 0.834 | 6.08× |
| **Total PCIe Transfer** | **11.252** | **1.931** | **1.899 / 1.971** | **5.83×** |

### 3.3. Large (3840×2160)
| Thành phần truyền (`Transfer Metric`) | V1 Avg (ms) | V2 Avg (ms) | V2 Min / Max (ms) | Mức giảm |
|---|---:|---:|---|---:|
| Stage 1 (`s1_transfer_ms`: H2D A/B) | 14.333 | 4.099 | 4.074 / 4.148 | 3.50× |
| Stage 2 (`s2_transfer_ms`: 4B count D2H) | 3.597 | 0.016 | 0.011 / 0.024 | 227.96× |
| Stage 3 (`s3_transfer_ms`: 4B valid D2H) | 3.736 | 0.019 | 0.011 / 0.027 | 192.36× |
| Stage 4 (`s4_transfer_ms`: compact matches) | 0.144 | 0.015 | 0.011 / 0.020 | 9.53× |
| Stage 5 (`s5_transfer_ms`: `best_H` + inliers) | 0.099 | 0.036 | 0.029 / 0.052 | 2.78× |
| Stage 6 (`s6_transfer_ms`: 4-chunk pano D2H) | 20.434 | 3.180 | 3.103 / 3.275 | 6.43× |
| **Total PCIe Transfer** | **42.343** | **7.365** | **7.281 / 7.500** | **5.75×** |

> Ở 4K, `s2_transfer_ms` giảm **228×** (`3.597 → 0.016 ms`) và `s3_transfer_ms` giảm **192×** (`3.736 → 0.019 ms`) do chỉ truyền về 4 byte số lượng thay vì truyền lại toàn bộ ảnh/keypoints/descriptors qua PCIe.

---

## 4. Chi tiết từng Stage & Sub-step (Chứng minh sự dịch chuyển điểm nghẽn sang Stage 6)

### 4.1. Small (1280×720) — Stage 6 chiếm **48.0%** V2 Wall Time
| Stage / Sub-step | V1 Avg (ms) | V2 Avg (ms) | V2 Min / Max (ms) | Tỷ trọng V2 (%) |
|---|---:|---:|---|---:|
| Stage 1: Preprocessing (total) | 0.348 | 0.521 | 0.316 / 0.730 | 4.2% |
| &nbsp;&nbsp;- `s1_grayscale_ms` | 0.163 | 0.288 | 0.143 / 0.472 | 2.3% |
| &nbsp;&nbsp;- `s1_blur_ms` | 0.185 | 0.233 | 0.173 / 0.265 | 1.9% |
| Stage 2: FAST-9 (total) | 1.461 | 1.911 | 0.832 / 2.719 | 15.5% |
| &nbsp;&nbsp;- `s2_score_ms` | 0.786 | 0.801 | 0.210 / 1.270 | 6.5% |
| &nbsp;&nbsp;- `s2_nms_ms` | 0.150 | 0.168 | 0.084 / 0.229 | 1.4% |
| &nbsp;&nbsp;- `s2_topk_ms` | 0.525 | 0.942 | 0.534 / 1.282 | 7.6% |
| Stage 3: BRIEF-256 (total) | 0.276 | 0.341 | 0.287 / 0.414 | 2.8% |
| &nbsp;&nbsp;- `s3_pattern_ms` | 0.024 | 0.000 | 0.000 / 0.000 | 0.0% |
| &nbsp;&nbsp;- `s3_descriptor_ms` | 0.252 | 0.341 | 0.287 / 0.414 | 2.8% |
| Stage 4: Matching (total) | 0.558 | 0.547 | 0.074 / 0.911 | 4.4% |
| &nbsp;&nbsp;- `s4_hamming_ms` | 0.496 | 0.486 | 0.064 / 0.803 | 3.9% |
| &nbsp;&nbsp;- `s4_filtering_ms` | 0.062 | 0.061 | 0.011 / 0.111 | 0.5% |
| Stage 5: Homography (total) | 2.549 | 2.529 | 0.268 / 3.872 | 20.5% |
| &nbsp;&nbsp;- `s5_sampling_ms` | 0.022 | 0.024 | 0.022 / 0.036 | 0.2% |
| &nbsp;&nbsp;- `s5_dlt_solve_ms` | 0.080 | 0.081 | 0.074 / 0.091 | 0.7% |
| &nbsp;&nbsp;- `s5_evaluation_ms` | 2.447 | 2.425 | 0.156 / 3.750 | 19.7% |
| Stage 6: Warping & Blending (total) | 7.365 | 5.913 | 5.104 / 7.307 | **48.0%** |
| &nbsp;&nbsp;- `s6_canvas_ms` | 0.003 | 0.001 | 0.001 / 0.001 | 0.0% |
| &nbsp;&nbsp;- `s6_warping_ms` | 2.391 | 1.886 | 1.698 / 2.179 | 15.3% |
| &nbsp;&nbsp;- `s6_blending_ms` | 4.971 | 4.026 | 3.381 / 5.327 | 32.7% |
| Disk I/O Read | 43.17 | 42.98 | — | — |
| Disk I/O Write | 85.10 | 84.56 | — | — |
| End-to-End Wall Clock | 552.19 | 384.76 | — | — |

### 4.2. Medium (1920×1080) — Stage 6 chiếm **53.0%** V2 Wall Time
| Stage / Sub-step | V1 Avg (ms) | V2 Avg (ms) | V2 Min / Max (ms) | Tỷ trọng V2 (%) |
|---|---:|---:|---|---:|
| Stage 1: Preprocessing (total) | 0.871 | 1.161 | 0.709 / 2.007 | 4.8% |
| &nbsp;&nbsp;- `s1_grayscale_ms` | 0.392 | 0.597 | 0.311 / 1.159 | 2.5% |
| &nbsp;&nbsp;- `s1_blur_ms` | 0.479 | 0.564 | 0.398 / 0.850 | 2.3% |
| Stage 2: FAST-9 (total) | 2.364 | 3.521 | 0.891 / 5.951 | 14.5% |
| &nbsp;&nbsp;- `s2_score_ms` | 1.467 | 1.553 | 0.386 / 2.665 | 6.4% |
| &nbsp;&nbsp;- `s2_nms_ms` | 0.293 | 0.362 | 0.128 / 0.715 | 1.5% |
| &nbsp;&nbsp;- `s2_topk_ms` | 0.604 | 1.606 | 0.372 / 2.588 | 6.6% |
| Stage 3: BRIEF-256 (total) | 0.320 | 0.446 | 0.276 / 0.665 | 1.8% |
| &nbsp;&nbsp;- `s3_pattern_ms` | 0.026 | 0.000 | 0.000 / 0.000 | 0.0% |
| &nbsp;&nbsp;- `s3_descriptor_ms` | 0.294 | 0.446 | 0.276 / 0.665 | 1.8% |
| Stage 4: Matching (total) | 0.674 | 0.706 | 0.126 / 1.242 | 2.9% |
| &nbsp;&nbsp;- `s4_hamming_ms` | 0.602 | 0.633 | 0.110 / 1.148 | 2.6% |
| &nbsp;&nbsp;- `s4_filtering_ms` | 0.072 | 0.073 | 0.016 / 0.099 | 0.3% |
| Stage 5: Homography (total) | 3.489 | 3.650 | 0.380 / 5.911 | 15.0% |
| &nbsp;&nbsp;- `s5_sampling_ms` | 0.022 | 0.024 | 0.020 / 0.028 | 0.1% |
| &nbsp;&nbsp;- `s5_dlt_solve_ms` | 0.092 | 0.093 | 0.074 / 0.122 | 0.4% |
| &nbsp;&nbsp;- `s5_evaluation_ms` | 3.375 | 3.534 | 0.281 / 5.767 | 14.5% |
| Stage 6: Warping & Blending (total) | 15.667 | 12.861 | 10.000 / 18.358 | **53.0%** |
| &nbsp;&nbsp;- `s6_canvas_ms` | 0.005 | 0.001 | 0.001 / 0.002 | 0.0% |
| &nbsp;&nbsp;- `s6_warping_ms` | 6.187 | 4.879 | 3.815 / 6.736 | 20.1% |
| &nbsp;&nbsp;- `s6_blending_ms` | 9.475 | 7.981 | 6.184 / 11.621 | 32.9% |
| Disk I/O Read | 107.49 | 97.11 | — | — |
| Disk I/O Write | 180.89 | 177.39 | — | — |
| End-to-End Wall Clock | 1002.57 | 627.34 | — | — |

### 4.3. Large (3840×2160) — Stage 6 chiếm **56.3%** V2 Wall Time
| Stage / Sub-step | V1 Avg (ms) | V2 Avg (ms) | V2 Min / Max (ms) | Tỷ trọng V2 (%) |
|---|---:|---:|---|---:|
| Stage 1: Preprocessing (total) | 3.253 | 3.027 | 2.763 / 5.224 | 4.2% |
| &nbsp;&nbsp;- `s1_grayscale_ms` | 1.432 | 1.322 | 1.195 / 2.346 | 1.8% |
| &nbsp;&nbsp;- `s1_blur_ms` | 1.821 | 1.705 | 1.563 / 2.879 | 2.4% |
| Stage 2: FAST-9 (total) | 3.631 | 3.566 | 2.232 / 4.989 | 5.0% |
| &nbsp;&nbsp;- `s2_score_ms` | 2.296 | 2.274 | 1.129 / 3.416 | 3.2% |
| &nbsp;&nbsp;- `s2_nms_ms` | 0.665 | 0.619 | 0.447 / 0.968 | 0.9% |
| &nbsp;&nbsp;- `s2_topk_ms` | 0.670 | 0.672 | 0.497 / 0.970 | 0.9% |
| Stage 3: BRIEF-256 (total) | 0.368 | 0.433 | 0.344 / 0.710 | 0.6% |
| &nbsp;&nbsp;- `s3_pattern_ms` | 0.027 | 0.000 | 0.000 / 0.000 | 0.0% |
| &nbsp;&nbsp;- `s3_descriptor_ms` | 0.341 | 0.433 | 0.344 / 0.710 | 0.6% |
| Stage 4: Matching (total) | 0.813 | 0.747 | 0.341 / 1.482 | 1.0% |
| &nbsp;&nbsp;- `s4_hamming_ms` | 0.722 | 0.659 | 0.296 / 1.383 | 0.9% |
| &nbsp;&nbsp;- `s4_filtering_ms` | 0.091 | 0.087 | 0.045 / 0.127 | 0.1% |
| Stage 5: Homography (total) | 4.474 | 4.068 | 1.076 / 7.207 | 5.7% |
| &nbsp;&nbsp;- `s5_sampling_ms` | 0.022 | 0.026 | 0.020 / 0.039 | 0.0% |
| &nbsp;&nbsp;- `s5_dlt_solve_ms` | 0.092 | 0.085 | 0.074 / 0.144 | 0.1% |
| &nbsp;&nbsp;- `s5_evaluation_ms` | 4.360 | 3.957 | 0.959 / 7.040 | 5.5% |
| Stage 6: Warping & Blending (total) | 48.526 | 40.551 | 36.411 / 63.435 | **56.3%** |
| &nbsp;&nbsp;- `s6_canvas_ms` | 0.011 | 0.001 | 0.001 / 0.002 | 0.0% |
| &nbsp;&nbsp;- `s6_warping_ms` | 24.542 | 17.014 | 15.187 / 28.824 | 23.6% |
| &nbsp;&nbsp;- `s6_blending_ms` | 23.973 | 23.536 | 20.571 / 37.352 | 32.7% |
| Disk I/O Read | 383.27 | 388.80 | — | — |
| Disk I/O Write | 713.99 | 717.34 | — | — |
| End-to-End Wall Clock | 3127.86 | 1859.12 | — | — |

### Dịch chuyển điểm nghẽn theo vòng lặp APOD (Cơ sở thiết kế V3)
- Ở V1 (4K), **Host Glue (`188.55 ms`, 64.6%)** và **PCIe Transfer (`42.34 ms`, 14.5%)** là nút cổ chai lớn nhất.
- Sau khi V2 triệt tiêu chúng, **Stage 6 (`40.55 ms`, chiếm 56.3% V2 Wall Time ở 4K — trong đó `s6_blending_ms = 23.54 ms` và `s6_warping_ms = 17.01 ms`)** vươn lên thành điểm nghẽn chi phối tuyệt đối.
- Ngoài ra, ở 4K vẫn còn `12.23 ms` `host_overhead_ms` (chủ yếu từ bước dựng `ColorImage` đầu ra trên CPU 2 vCPU) và `v2_ransac_eval_kernel` chiếm 5.5% do tính toán `double` (FP64 `1/32` trên T4) — đây là 3 mục tiêu trực tiếp cho V3 (Kernel Fusion / analytical feathering ở Stage 6, tối ưu bộ nhớ & kernel Stage 1–5).

---

## 5. Bằng chứng Profiling Nsight Systems (`nsys`) trên Tesla T4 (4K, `--runs 2`)

### 5.1. So sánh Timeline trực quan (1 lần chạy sau Warmup)

**V1 Timeline (`v1_4k.nsys-rep`)** — xuất hiện các khoảng trống trắng lớn giữa các stage do `cudaMalloc`/`cudaFree`, flatten/unflatten trên host và truyền H2D/D2H đồng bộ xen kẽ:
![V1 4K Timeline](assets/v2/v1-timeline.png)

**V2 Timeline (`v2_4k.nsys-rep`)** — toàn bộ khoảng trống cấp phát trên host biến mất, GPU chạy liên tục từ đầu đến cuối; truyền dữ liệu chỉ còn H2D đầu vào và 4-chunk D2H cuối Stage 6:
![V2 4K Timeline](assets/v2/v2-timeline.png)

**V2 2-Stream Concurrency (`v2_4k.nsys-rep`, mở rộng 2 stream)** — hai nhánh `Stream A` và `Stream B` thực thi song song rõ rệt ở Stages 1–3 (trái) và Stage 6 (`v2_warp_bilinear_kernel`, `v2_dist_transform_rows/cols_kernel`), kết thúc bằng `v2_feather_blend_kernel` và 4 block D2H nối tiếp:
![V2 2-Stream Concurrency](assets/v2/v2-2-stream-concurrency.png)

### 5.2. Thống kê CUDA API & Memory Transfer từ `nsys` (`v1_4k_stats.txt` vs `v2_4k_stats.txt`, 1 warmup + 2 timed runs)

| Chỉ số `nsys` | V1 (4K) | V2 (4K) | Thay đổi |
|---|---:|---:|---|
| **`cudaMalloc` (calls / tổng thời gian)** | `132 calls` / `204.17 ms` (`32.7%` API) | **`41 calls` / `1.92 ms` (`0.4%` API)** | Chỉ cấp phát 1 lần ở warmup, **106×↓ thời gian** |
| **`cudaFree` (calls / tổng thời gian)** | `132 calls` / `51.11 ms` (`8.2%` API) | `41 calls` / `14.33 ms` (`2.7%` API) | Giải phóng khi kết thúc chương trình |
| **`cudaMemcpyAsync` (host API stall)** | `102 calls` / `127.78 ms` (`20.5%` API) | **`56 calls` / `0.39 ms` (`0.1%` API)** | **327×↓** nhờ Pinned DMA thực sự bất đồng bộ |
| **Tổng dung lượng H2D (`cuda_gpu_mem_size_sum`)** | `399.43 MB` (`54` transfers) | **`149.40 MB` (`14` transfers)** | **2.67×↓** (không upload lại giữa các stage) |
| **Tổng dung lượng D2H (`cuda_gpu_mem_size_sum`)** | `177.02 MB` (`48` transfers) | **`125.89 MB` (`42` transfers)** | **1.41×↓** (chỉ đọc về 4B count + kết quả cuối) |

---

## 6. Kiểm chứng đúng đắn, Ground Truth (`datasets/gt/`) & Phân tích lỗi cặp `challenging`

| Size | Category | Pair | Kps (L/R) | Raw Matches | Inliers | Avg Err (px) | `MACE vs H_gt` (V1 / V2, px) | `max_H_diff` | `max_px_diff` | `PSNR` (dB) | `SSIM` | Trạng thái |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| large | challenging | `site_03_pair_01` | 5000/5000 | 1361 | 1194 | 0.6298 | 5.608 / 5.608 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| large | challenging | `site_06_pair_01` | — | — | — | — | — | — | — | — | — | **Expected Fail** (`Homography dua anh qua vo cuc`, giống hệt V1) |
| large | challenging | `site_07_pair_01` | 3348/5000 | 649 | 496 | 0.5803 | 1.230 / 1.230 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| large | standard | `site_01_pair_01` | 5000/3540 | 2198 | 2106 | 0.5957 | 5.531 / 5.531 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| large | standard | `site_02_pair_01` | 5000/2023 | 467 | 345 | 0.6213 | 0.814 / 0.814 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| large | standard | `site_04_pair_01` | 5000/5000 | 1765 | 1576 | 0.5842 | 1.163 / 1.163 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| large | standard | `site_05_pair_01` | 5000/5000 | 2213 | 2067 | 0.5756 | 4.401 / 4.401 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| large | standard | `site_08_pair_01` | 5000/5000 | 2265 | 2106 | 0.6260 | 1.380 / 1.380 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| medium | challenging | `site_03_pair_01` | 5000/5000 | 1494 | 1462 | 0.5406 | 2.141 / 2.141 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| medium | challenging | `site_06_pair_01` | 1544/215 | 130 | 61 | 0.7339 | 2.637 / 2.637 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| medium | challenging | `site_07_pair_01` | 2948/5000 | 502 | 424 | 0.6179 | 1.736 / 1.736 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| medium | standard | `site_01_pair_01` | 4222/2016 | 1307 | 1267 | 0.5685 | 2.989 / 2.989 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| medium | standard | `site_02_pair_01` | 1816/709 | 133 | 103 | 0.4992 | 7.251 / 7.251 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| medium | standard | `site_04_pair_01` | 5000/5000 | 1623 | 1572 | 0.5466 | 0.741 / 0.741 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| medium | standard | `site_05_pair_01` | 5000/5000 | 1976 | 1932 | 0.5735 | 1.232 / 1.232 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| medium | standard | `site_08_pair_01` | 5000/5000 | 1764 | 1714 | 1.0082 | 2.163 / 2.163 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| small | challenging | `site_03_pair_01` | 4843/3946 | 1148 | 1118 | 0.5886 | 2.571 / 2.571 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| small | challenging | `site_06_pair_01` | 985/140 | 54 | 25 | 0.6763 | 5.367 / 5.367 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| small | challenging | `site_07_pair_01` | 1863/2713 | 249 | 220 | 0.5987 | 5.761 / 5.761 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| small | standard | `site_01_pair_01` | 2223/1028 | 661 | 641 | 0.5906 | 0.894 / 0.894 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| small | standard | `site_02_pair_01` | 830/330 | 58 | 41 | 0.6637 | 5.283 / 5.283 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| small | standard | `site_04_pair_01` | 4246/5000 | 1616 | 1600 | 0.5660 | 0.628 / 0.628 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| small | standard | `site_05_pair_01` | 5000/5000 | 1697 | 1668 | 0.5633 | 0.711 / 0.711 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |
| small | standard | `site_08_pair_01` | 5000/5000 | 1653 | 1624 | 0.5858 | 2.655 / 2.655 | 0.000e+00 | 0 (px) | 99.99 | 1.00000 | PASS |

### Phân tích lỗi trường hợp `large/challenging/site_06_pair_01`
- **Nguyên nhân:** Theo `datasets/metadata.csv`, cặp `site_06_pair_01` (khán đài sân vận động) chụp trực diện mặt trời gây chói sáng và flare mạnh làm bão hòa vùng trời; ở bản `large` (`3840×2160`), ảnh được phóng `2.35×` từ crop `3264×1836` khiến gradient biên bị mờ thêm. Kết quả là ảnh phải rất ít đặc trưng (chỉ `140` keypoints ở `720p`, `215` keypoints ở `1080p`), dẫn tới tập match nhiễu ở `4K` khiến RANSAC 1000 vòng chọn ma trận Homography suy biến (`w <= 0`).
- **Xử lý an toàn:** Cơ chế kiểm tra biên ở Stage 6 bắt được lỗi và dừng an toàn với thông báo `"Homography dua anh qua vo cuc"` trên **cả V1 và V2 giống hệt nhau**, xác nhận không phải lỗi cài đặt của V2.
