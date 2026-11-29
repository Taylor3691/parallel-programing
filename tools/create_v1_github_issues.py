"""
@file create_v1_github_issues.py
@brief Create the 6 Stage V1-CUDA task issues on GitHub with deduplication and labels.

Usage:
  1) Preview without creating:
     python tools/create_v1_github_issues.py --dry-run

  2) Create via GitHub REST API (Personal Access Token with repo / issues:write scope):
     $env:GITHUB_TOKEN = "ghp_your_token_here"
     python tools/create_v1_github_issues.py

  3) Or via GitHub CLI (if `gh` is installed & authenticated with `gh auth login`):
     python tools/create_v1_github_issues.py
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any

DEFAULT_REPO = "Taylor3691/parallel-programing"

LABELS: list[tuple[str, str, str]] = [
    ("v1-cuda", "1D76DB", "V1 Basic CUDA implementation task"),
    ("stage-1", "0E8A16", "Stage 1: Preprocessing"),
    ("stage-2", "0E8A16", "Stage 2: Keypoint Detection (FAST-9)"),
    ("stage-3", "0E8A16", "Stage 3: Feature Description (BRIEF-256)"),
    ("stage-4", "0E8A16", "Stage 4: Feature Matching (Hamming)"),
    ("stage-5", "0E8A16", "Stage 5: Homography Estimation (RANSAC DLT)"),
    ("stage-6", "0E8A16", "Stage 6: Warping & Feather Blending"),
]

ISSUES: list[dict[str, Any]] = [
    {
        "title": "[V1-CUDA] Stage 1: Song song hóa Preprocessing (Grayscale & Gaussian Blur 5x5)",
        "labels": ["v1-cuda", "stage-1"],
        "body": """**Nhánh Git:** `feat/v1-stage1`  
**File sở hữu:** `src/1-preprocessing/V1-preprocessing.cu` · **Bảng lịch sử:** `src/1-preprocessing/README.md`

---

### 1. Vấn đề cần song song hóa
- **Đoạn code V0:**
  - `src/1-preprocessing/V0-grayscale.cpp` (dòng 30–36): 2 vòng lặp lồng nhau duyệt từng pixel `(y, x)`, gọi `V0_grayscale_calculate_luminance(r, g, b)`.
  - `src/1-preprocessing/V0-bluring.cpp` (dòng 55–67): **4 vòng lặp lồng nhau** (`y`, `x`, `ky = -2..2`, `kx = -2..2`) thực hiện 25 phép nhân-cộng và tính `V0_blur_reflect101` cho mỗi pixel.
- **Lí giải:** Với 2 ảnh `medium` (`1920x1080` ≈ 4,15 triệu pixel) hoặc `large` (`3840x2160` ≈ 16,6 triệu pixel), CPU tuần tự phải thực hiện tới ~415 triệu phép toán tích chập, chiếm **`262.91 ms` (`medium`)** và **`1033.60 ms` (`large` — 22,1% tổng thời gian V0)**. Mọi pixel đầu ra đều độc lập nhau hoàn toàn nên phù hợp trực tiếp cho song song hóa trên GPU.

### 2. Phương án tối ưu song song hóa basic cho V1
- Làm phẳng ảnh đầu vào bằng `flattenColorImage(input.getImage())` (`src/base/flat_image.hpp`) và upload lên VRAM qua `DeviceBuffer<std::uint8_t>` (`src/cuda/cuda_buffer.cuh`).
- **Kernel 1 — `v1_grayscale_kernel` (Lưới 1D `block = 256`):**
  - `int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= W * H) return;`
  - Đọc `d_rgb[idx * 3 + 0..2]`, tính `llround(0.299 * r + 0.587 * g + 0.114 * b)`, clamp `[0, 255]`, ghi `d_gray[idx]`.
- **Kernel 2 — `v1_gaussian_blur_2d_kernel` (Lưới 2D `dim3 block(16, 16)`):**
  - `x = blockIdx.x * blockDim.x + threadIdx.x`, `y = blockIdx.y * blockDim.y + threadIdx.y`.
  - Tích chập 2D 5x5 (`sigma = 1.0`) với `__device__ v1_reflect101()`, đọc trực tiếp `d_gray[py * W + px]` và `d_kernel25` từ global memory.
- Đo riêng `grayscale_time_ms` và `blur_time_ms` bằng `CudaEventTimer`, tách biệt `transfer_ms` qua `DeviceBuffer`. *(Giữ separable blur + shared-memory halo + constant memory cho V2.)*

### 3. Kiểm thử
```powershell
cmake --build build-cuda --config Release --target test_v1_stage1 -j
.\\build-cuda\\Release\\test_v1_stage1.exe
```
- Đối chiếu trên ảnh `1280x720`, `1920x1080`, `3840x2160` và ảnh biên nhỏ (`1x1`, `5x5`) so với `V0PreprocessingController`.

### 4. Đầu ra mong muốn
- [ ] Hoàn thiện `V1_grayscale()`, `V1_blur()`, `V1_grayscaleThenBlur()` trong `src/1-preprocessing/V1-preprocessing.cu` (không dùng fallback V0).
- [ ] Sai số pixel tối đa `|V1 - V0| <= 1` trên cả ảnh xám và ảnh blur.
- [ ] Thời gian kernel mục tiêu: `~1.5 – 3.5 ms` (`medium`), `~5 – 12 ms` (`large`).
- [ ] Cập nhật bảng kết quả vào `src/1-preprocessing/README.md` và mở PR sạch (0 conflict).
""",
    },
    {
        "title": "[V1-CUDA] Stage 2: Song song hóa Keypoint Detection (FAST-9, NMS & Top-K)",
        "labels": ["v1-cuda", "stage-2"],
        "body": """**Nhánh Git:** `feat/v1-stage2`  
**File sở hữu:** `src/2-keypoint-detection/V1-FAST.cu` · **Bảng lịch sử:** `src/2-keypoint-detection/README.md`

---

### 1. Vấn đề cần song song hóa
- **Đoạn code V0:**
  - `src/2-keypoint-detection/V0-FAST-algorithm.cpp` (dòng 145–168): lọc 4 điểm cực `1, 5, 9, 13` duyệt tuần tự toàn ảnh `[3, W-4] x [3, H-4]`.
  - `src/2-keypoint-detection/V0-FAST-algorithm.cpp` (dòng 185–201 & 218–238): kiểm tra vòng tròn 16 điểm Bresenham và tính điểm phản hồi FAST score lặp lại 2 lần trên từng ứng viên.
  - `src/2-keypoint-detection/V0-FAST-algorithm.cpp` (dòng 258–304 & 319–326): cấp phát `scoreMap` 2D vector, duyệt cửa sổ NMS 7x7 (`nms_radius = 3`) có tie-breaking, rồi `std::partial_sort` chọn Top-5000.
- **Lí giải:** Chi phí tăng tuyến tính theo số pixel, chiếm **`63.13 ms` (`medium`)** và **`243.97 ms` (`large`)**. Bước tính điểm FAST và lọc cực đại NMS là các phép toán cục bộ theo từng pixel nên hoàn toàn song song hóa được theo lưới 2D.

### 2. Phương án tối ưu song song hóa basic cho V1
- Upload ảnh xám phẳng qua `flattenGrayImage()` -> `DeviceBuffer<std::uint8_t>`.
- **Kernel 1 — `v1_fast_score_kernel` (Lưới 2D `dim3 block(16, 16)`):**
  - `x = blockIdx.x * blockDim.x + threadIdx.x`, `y = blockIdx.y * blockDim.y + threadIdx.y`, `idx = y * W + x`.
  - Ngoài biên `[3, W-4] x [3, H-4]` ghi `d_score[idx] = 0.0f`. Trong vùng hợp lệ: lọc 4 điểm cực -> kiểm tra 16 điểm Bresenham (cung liên tục >= 9) -> tính đúng FAST score của V0 và ghi `d_score[idx]`.
- **Kernel 2 — `v1_fast_nms_compact_kernel` (Lưới 2D `dim3 block(16, 16)`):**
  - Duyệt cửa sổ lân cận `[-nms_radius, +nms_radius]` (**lưu ý: `nms_radius = 3` theo `V0-FAST.hpp`**) với đúng quy tắc tie-breaking của V0 (`ny < y || (ny == y && nx < x)` thắng).
  - Gom keypoint đạt chuẩn bằng `int pos = atomicAdd(d_count, 1);` ghi `DeviceKeypoint{x, y, score}` vào `d_keypoints[pos]`.
- **Top-K tất định trên GPU (100% tự viết, KHÔNG dùng Thrust/CUB):** Pad mảng `d_keypoints` lên lũy thừa của 2 gần nhất (`response = -1.0f`), chạy kernel tự viết **`v1_bitonic_sort_step_kernel`** (Parallel Bitonic Sort theo `(response DESC, y ASC, x ASC)`) để khử thứ tự ngẫu nhiên của `atomicAdd`, rồi lấy `min(count, max_keypoints)` phần tử đầu.

### 3. Kiểm thử
```powershell
cmake --build build-cuda --config Release --target test_v1_stage2 -j
.\\build-cuda\\Release\\test_v1_stage2.exe
```
- Kiểm tra trên ảnh thật (`small`/`medium`/`large`), kiểm tra tính xác định qua 2 lần chạy liên tiếp và nhánh `use_nms = false`.

### 4. Đầu ra mong muốn
- [ ] Hoàn thiện `V1_keypoint_detection_FAST()` trong `src/2-keypoint-detection/V1-FAST.cu`.
- [ ] Trùng khớp >= 99% tập Top-K keypoints với V0; 2 lần chạy V1 liên tiếp cho kết quả giống nhau 100%.
- [ ] Thời gian kernel mục tiêu: `~3 – 6 ms` (`medium`), `~10 – 20 ms` (`large`).
- [ ] Cập nhật bảng kết quả vào `src/2-keypoint-detection/README.md` và mở PR sạch (0 conflict).
""",
    },
    {
        "title": "[V1-CUDA] Stage 3: Song song hóa Feature Description (BRIEF-256)",
        "labels": ["v1-cuda", "stage-3"],
        "body": """**Nhánh Git:** `feat/v1-stage3`  
**File sở hữu:** `src/3-description/V1-BRIEF.cu` · **Bảng lịch sử:** `src/3-description/README.md`

---

### 1. Vấn đề cần song song hóa
- **Đoạn code V0:** `src/3-description/V0-BRIEF-algorithm.cpp` (dòng 224–265) — vòng lặp tuần tự qua từng keypoint (`N <= 5000`/ảnh); mỗi keypoint cấp phát `std::vector<BriefSamplePair>` tạm, duyệt 256 cặp kiểm tra biên (dòng 236–246), rồi duyệt thêm 256 cặp so sánh pixel và đóng gói 8 từ `uint32_t` (dòng 257–261).
- **Lí giải:** Với 2 ảnh (~10.000 keypoints x 256 phép thử = 2,56 triệu lần truy cập ảnh + cấp phát vector liên tục), V0 tốn **`30.34 ms` (`medium`)** và **`40.91 ms` (`large`)**. Quá trình tính descriptor của từng keypoint hoàn toàn độc lập nhau.

### 2. Phương án tối ưu song song hóa basic cho V1
- Sinh 256 cặp mẫu trên Host bằng đúng `V0__description_generate_pattern(config)` (4 KB, `< 0.01 ms`) rồi upload lên `DeviceBuffer<DeviceBriefPair>` (global memory).
- Upload ảnh xám phẳng (`DeviceBuffer<std::uint8_t>`) và danh sách keypoints (`DeviceBuffer<DeviceKeypoint>`).
- **Kernel — `v1_brief_describe_kernel` (Lưới 1D `block = 256`):**
  - `int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= N_kp) return;`
  - Kiểm tra `isfinite` và biên `BriefBorderMode::Reject` trên 256 cặp (hỗ trợ cả nhánh `use_keypoint_angle`). Nếu ngoài biên -> `d_valid[idx] = 0; return;`.
  - Nếu hợp lệ: so sánh `d_gray[p1_y * W + p1_x] < d_gray[p2_y * W + p2_x]`, đóng gói bit vào mảng thanh ghi `uint32_t words[8]`, ghi `d_descriptors[idx]` và `d_valid[idx] = 1`.
- Compact giữ nguyên thứ tự keypoint hợp lệ & đếm chính xác `skipped_border_keypoints`. *(Giữ `__constant__` memory và layout SoA cho V2/V3.)*

### 3. Kiểm thử
```powershell
cmake --build build-cuda --config Release --target test_v1_stage3 -j
.\\build-cuda\\Release\\test_v1_stage3.exe
```
- Kiểm thử trên cùng tập keypoints V0 (gồm cả keypoint sát biên ảnh và tọa độ `NaN`).

### 4. Đầu ra mong muốn
- [ ] Hoàn thiện `V1_description_BRIEF()` trong `src/3-description/V1-BRIEF.cu`.
- [ ] **Khớp 100% bit-for-bit** cả 8 từ `uint32_t` của từng descriptor và đúng tuyệt đối `skipped_border_keypoints` so với V0.
- [ ] Thời gian kernel mục tiêu: `~0.3 – 1.0 ms`.
- [ ] Cập nhật bảng kết quả vào `src/3-description/README.md` và mở PR sạch (0 conflict).
""",
    },
    {
        "title": "[V1-CUDA] Stage 4: Song song hóa Brute-Force Hamming Matching & Ratio Test",
        "labels": ["v1-cuda", "stage-4"],
        "body": """**Nhánh Git:** `feat/v1-stage4`  
**File sở hữu:** `src/4-matching/V1-matching.cu` · **Bảng lịch sử:** `src/4-matching/README.md`

---

### 1. Vấn đề cần song song hóa
- **Đoạn code V0:** `src/4-matching/V0-bruteforce.cpp` (dòng 121–190) — 2 vòng lặp lồng nhau `O(N_A * N_B)` tính khoảng cách Hamming 256-bit (dòng 125–127), quét tìm `best` & `second_best` (dòng 138–142) và lọc Lowe's ratio test (dòng 150–160).
- **Lí giải:** Với `5000 x 5000 = 25 triệu` cặp (tương đương 200 triệu phép XOR + popcount), CPU tuần tự tốn **`230.49 ms` (`medium`)** và **`323.66 ms` (`large`)**. Mỗi descriptor truy vấn `i` của ảnh A hoàn toàn độc lập nhau.

### 2. Phương án tối ưu song song hóa basic cho V1
- Upload `d_descA` và `d_descB` lên global memory qua `DeviceBuffer<DeviceDescriptor>`.
- **Kernel chính — `v1_matching_bruteforce_kernel` (Lưới 1D `block = 256`):**
  - `int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= N_A) return;`
  - Nạp 8 từ `uint32_t qa[8]` của `d_descA[i]` vào thanh ghi.
  - Duyệt `j = 0 .. N_B - 1` đọc `d_descB[j]` từ global memory, tính khoảng cách Hamming bằng lệnh phần cứng **`__popc(qa[w] ^ qb[w])`** cộng dồn qua `w = 0..7`.
  - Cập nhật `(best_idx, best_dist, second_best_dist)` theo so sánh `<` nghiêm ngặt giống V0; áp dụng `best_dist <= max_hamming_distance` và Lowe's ratio test (`ratio <= ratio_threshold`), ghi `d_matches[i]`.
- Hỗ trợ nhánh `config.cross_check == true` bằng kernel phụ `v1_matching_crosscheck_kernel`; sắp xếp tăng dần theo `distance` nếu `config.sort_by_distance == true`. *(Giữ Shared-Memory Tiling + Coalesced SoA layout cho V3.)*

### 3. Kiểm thử
```powershell
cmake --build build-cuda --config Release --target test_v1_stage4 -j
.\\build-cuda\\Release\\test_v1_stage4.exe
```
- Kiểm thử cả `cross_check = false/true` và các trường hợp biên (`N_A = 0`, `N_B = 1`).

### 4. Đầu ra mong muốn
- [ ] Hoàn thiện `V1_match()` trong `src/4-matching/V1-matching.cu`.
- [ ] **Khớp 100%** số lượng match, cặp `(index_a, index_b)`, `distance` và `ratio` so với V0.
- [ ] Thời gian kernel mục tiêu: `~2 – 6 ms` (tăng tốc ~50x – 130x).
- [ ] Cập nhật bảng kết quả vào `src/4-matching/README.md` và mở PR sạch (0 conflict).
""",
    },
    {
        "title": "[V1-CUDA] Stage 5: Song song hóa Homography Estimation (RANSAC 4-Point Normalized DLT)",
        "labels": ["v1-cuda", "stage-5"],
        "body": """**Nhánh Git:** `feat/v1-stage5`  
**File sở hữu:** `src/5-homography-estimation/V1-homography.cu` · **Bảng lịch sử:** `src/5-homography-estimation/README.md`

---

### 1. Vấn đề cần song song hóa
- **Đoạn code V0:** `src/5-homography-estimation/V0-homography-algorithm.cpp` (dòng 301–343) — vòng lặp `max_iterations = 1000` giả thuyết độc lập; mỗi lần lặp kiểm tra collinear 8 bộ ba (dòng 60–91), giải chuẩn hóa Hartley + khử Gauss 8x8 chọn trục từng phần (dòng 135–248) và chiếu toàn bộ `M` matches đếm inliers (dòng 257–277).
- **Lí giải:** 1000 giả thuyết RANSAC độc lập nhau hoàn toàn về mặt dữ liệu; đưa Stage 5 lên GPU đáp ứng yêu cầu *"Every stage runs on the GPU"* của `Final.pdf` và tạo tiền đề giữ dữ liệu trên VRAM ở V2.

### 2. Phương án tối ưu song song hóa basic cho V1
- **Bảo đảm tính tất định 100% với V0:** Sinh sẵn bảng 1000 bộ 4 chỉ số `samples[max_iterations * 4]` bằng `V0__homography_sample_4_points` trên Host (16 KB, `< 0.02 ms`) rồi upload lên `DeviceBuffer<int>`; upload `M` correspondences lên `DeviceBuffer<DeviceCorrespondence>`.
- **Kernel 1 — `v1_ransac_dlt_kernel` (Lưới 1D `block = 128`, 1 thread / giả thuyết):**
  - `int iter = blockIdx.x * blockDim.x + threadIdx.x; if (iter >= max_iterations) return;`
  - Thực hiện bằng kiểu **`double`** (tránh suy biến trên ảnh 4K): kiểm tra thẳng hàng (`|cross| < 1e-4`) -> chuẩn hóa Hartley -> khử Gauss 8x8 partial pivoting -> giải chuẩn hóa `H = T_a^-1 * H_norm * T_b` (`h[8] = 1.0`) -> ghi `d_H[iter * 9]` và `d_valid[iter] = 1`.
- **Kernel 2 — `v1_ransac_eval_kernel` (Lưới 1D `block = 128`, 1 thread / giả thuyết):**
  - Duyệt toàn bộ `M` điểm trong `d_corrs`, tính sai số chiếu Euclid, đếm inliers (`err <= inlier_threshold`) và `avg_error`, ghi `d_counts[iter]`, `d_avg_err[iter]`.
- Chọn `best_iter` có `(count lớn nhất, hòa thì avg_err nhỏ nhất)`, trích `best_H` và danh sách `inlier_indices`. *(Giữ 1 warp/block per hypothesis + `__shfl_down_sync` reduction cho V3.)*

### 3. Kiểm thử
```powershell
cmake --build build-cuda --config Release --target test_v1_stage5 -j
.\\build-cuda\\Release\\test_v1_stage5.exe
```
- Kiểm thử trên cặp điểm tổng hợp sạch (100% inliers), trường hợp 50% outliers, điểm thẳng hàng suy biến và dữ liệu thật từ Stage 4.

### 4. Đầu ra mong muốn
- [ ] Hoàn thiện `V1_estimate_homography()` trong `src/5-homography-estimation/V1-homography.cu`.
- [ ] Trên cùng đầu vào: **`MACE(H_V1, H_V0) < 0.01 px`**, `inlier_count` và `avg_inlier_error` khớp V0.
- [ ] Cập nhật bảng kết quả & nhận xét về hiệu năng FP64 vào `src/5-homography-estimation/README.md` và mở PR sạch (0 conflict).
""",
    },
    {
        "title": "[V1-CUDA] Stage 6: Song song hóa Warping & Feather Blending (Separable L1 Distance Transform)",
        "labels": ["v1-cuda", "stage-6"],
        "body": """**Nhánh Git:** `feat/v1-stage6`  
**File sở hữu:** `src/6-warping-blending/V1-warping-blending.cu` · **Bảng lịch sử:** `src/6-warping-blending/README.md`

---

### 1. Vấn đề cần song song hóa
- **Đoạn code V0:**
  - `src/6-warping-blending/V0-warping.cpp` (dòng 103–144): vòng lặp 2D trên toàn bộ canvas (tới `50M–123M` pixel trên ảnh `large`) chiếu nghịch đảo `H^-1` + nội suy bilinear 3 kênh RGB (`580.04 ms` ở `medium`, `1955.94 ms` ở `large`).
  - `src/6-warping-blending/V0-blending.cpp` (dòng 50–78 & 102–118): 2 lượt quét raster xuôi–ngược tính khoảng cách Manhattan `edgeDistances()` có **phụ thuộc tuần tự (loop-carried dependency)** `distance[i - 1]`, `distance[i - w]`, rồi trộn màu toàn canvas (`288.98 ms` ở `medium`, `1004.21 ms` ở `large`).
- **Lí giải:** **Stage 6 chiếm tới 64,8% tổng thời gian V0 (`3028.78 ms / 4673.02 ms` trên `large`)** — nút cổ chai lớn nhất toàn pipeline. Riêng `edgeDistances(mask)` không thể song song 1 thread/pixel trực tiếp mà phải tách chiều L1.

### 2. Phương án tối ưu song song hóa basic cho V1
- Tính khung canvas `(origin_x, origin_y, W_c, H_c)` và `H^-1` trên Host (`< 0.01 ms`), upload `d_srcA`, `d_srcB` phẳng 1D qua `DeviceBuffer<std::uint8_t>` (RAII tự giải phóng để an toàn trong **6 GB VRAM RTX 4050**).
- **4 Kernels cơ bản:**
  1. `v1_warp_bilinear_kernel` (Lưới 2D `16x16` trên canvas `W_c x H_c`): chiếu ngược bằng `double`, dung sai biên `1e-7`, bilinear 3 kênh RGB, ghi `d_warped` và `d_mask` (`0/255`).
  2. `v1_dist_transform_rows_kernel` (Lưới 1D `block = 256`, 1 thread / hàng `y`): quét trái->phải rồi phải->trái trên `d_mask`, ghi khoảng cách ngang tối thiểu vào `d_dist[y * W_c + x]`.
  3. `v1_dist_transform_cols_kernel` (Lưới 1D `block = 256`, 1 thread / cột `x`): quét trên->dưới rồi dưới->trên trên `d_dist` kèm biên `y + 1`, `H_c - y` -> **khớp bit-for-bit 100% với `edgeDistances()` V0**.
  4. `v1_feather_blend_kernel` (Lưới 1D `block = 256` trên `W_c * H_c` pixel): `idx = blockIdx.x * blockDim.x + threadIdx.x`, tính `llround((wa * A + wb * B) / (wa + wb))`.
- *(Giữ CUDA Texture Memory, kernel fusion bỏ buffer `warped_a/b` trung gian và tối ưu coalesced Col-DT cho V2/V3.)*

### 3. Kiểm thử
```powershell
cmake --build build-cuda --config Release --target test_v1_stage6 -j
.\\build-cuda\\Release\\test_v1_stage6.exe
```
- Kiểm thử riêng Separable L1 Distance Transform so với oracle `edgeDistances()` (sai khác = `0`), pixel đen hợp lệ (`mask == 255`), và ghép panorama `small`/`medium`/`large`.

### 4. Đầu ra mong muốn
- [ ] Hoàn thiện `V1_warping_blending()` trong `src/6-warping-blending/V1-warping-blending.cu`.
- [ ] Bản đồ khoảng cách Manhattan khớp **100%**; panorama V1 vs V0 đạt **`MAE <= 1.0`**, **`PSNR >= 45 dB`**, **`SSIM >= 0.999`**.
- [ ] Thời gian kernel mục tiêu: `~20 – 45 ms` (`medium`), `~75 – 165 ms` (`large`).
- [ ] Cập nhật bảng kết quả vào `src/6-warping-blending/README.md` và mở PR sạch (0 conflict).
""",
    },
]


def api_request(
    method: str,
    url: str,
    token: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "parallel-programing-v1-issue-creator",
    }
    if data is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            err_body = json.loads(raw)
        except Exception:
            err_body = raw
        return e.code, err_body


def ensure_labels_via_api(repo: str, token: str) -> None:
    base = f"https://api.github.com/repos/{repo}/labels"
    for name, color, desc in LABELS:
        status, _ = api_request(
            "POST",
            base,
            token,
            {"name": name, "color": color, "description": desc},
        )
        if status == 201:
            print(f"[LABEL] Created '{name}'")
        elif status == 422:
            # Already exists
            pass
        else:
            print(f"[WARN] Could not ensure label '{name}' (HTTP {status})")


def get_existing_issue_titles_via_api(repo: str, token: str) -> set[str]:
    titles: set[str] = set()
    page = 1
    while True:
        url = f"https://api.github.com/repos/{repo}/issues?state=all&per_page=100&page={page}"
        status, body = api_request("GET", url, token)
        if status != 200 or not isinstance(body, list):
            raise RuntimeError(f"Failed to list existing issues (HTTP {status}): {body}")
        if not body:
            break
        for item in body:
            if "pull_request" not in item:
                titles.add(str(item.get("title", "")))
        if len(body) < 100:
            break
        page += 1
    return titles


def create_via_api(repo: str, token: str) -> int:
    ensure_labels_via_api(repo, token)
    existing = get_existing_issue_titles_via_api(repo, token)
    created = 0
    for spec in ISSUES:
        if spec["title"] in existing:
            print(f"[SKIP] Already exists: {spec['title']}")
            continue
        url = f"https://api.github.com/repos/{repo}/issues"
        status, body = api_request(
            "POST",
            url,
            token,
            {"title": spec["title"], "body": spec["body"], "labels": spec["labels"]},
        )
        if status == 201:
            print(f"[CREATED] #{body['number']} {spec['title']} -> {body['html_url']}")
            created += 1
        else:
            print(f"[ERROR] Failed to create '{spec['title']}' (HTTP {status}): {body}", file=sys.stderr)
            return 1
    print(f"Done: created {created} issue(s) on {repo}.")
    return 0


def create_via_gh_cli(repo: str) -> int:
    for name, color, desc in LABELS:
        subprocess.run(
            ["gh", "label", "create", name, "--repo", repo, "--color", color, "--description", desc, "--force"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    res = subprocess.run(
        ["gh", "issue", "list", "--repo", repo, "--state", "all", "--limit", "200", "--json", "title"],
        capture_output=True,
        text=True,
        check=True,
    )
    existing = {item["title"] for item in json.loads(res.stdout)}
    created = 0
    for spec in ISSUES:
        if spec["title"] in existing:
            print(f"[SKIP] Already exists: {spec['title']}")
            continue
        cmd = [
            "gh", "issue", "create",
            "--repo", repo,
            "--title", spec["title"],
            "--body", spec["body"],
        ]
        for lb in spec["labels"]:
            cmd.extend(["--label", lb])
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"[CREATED] {spec['title']} -> {out.stdout.strip()}")
        created += 1
    print(f"Done: created {created} issue(s) on {repo}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Create the 6 V1-CUDA Stage GitHub issues.")
    parser.add_argument("--repo", default=DEFAULT_REPO, help=f"GitHub repo (default: {DEFAULT_REPO})")
    parser.add_argument("--dry-run", action="store_true", help="Preview issues without calling GitHub")
    args = parser.parse_args()

    if args.dry_run:
        print(f"=== DRY RUN: {len(ISSUES)} issues for {args.repo} ===")
        for idx, spec in enumerate(ISSUES, 1):
            print(f"{idx}. {spec['title']}  [labels: {', '.join(spec['labels'])}]")
            print(f"   Body length: {len(spec['body'])} chars")
        return 0

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        return create_via_api(args.repo, token)

    if shutil.which("gh"):
        return create_via_gh_cli(args.repo)

    print(
        "Chua tim thay xac thuc GitHub (thieu GITHUB_TOKEN va chua cai GitHub CLI `gh`).\n"
        "Chon 1 trong 2 cach sau de chay lai:\n"
        "  Cach 1 (PowerShell + Personal Access Token co quyen Issues: Read and write):\n"
        "    $env:GITHUB_TOKEN = \"ghp_...\"\n"
        "    .\\.venv\\Scripts\\python.exe tools\\create_v1_github_issues.py\n"
        "  Cach 2 (Cai GitHub CLI):\n"
        "    winget install GitHub.cli\n"
        "    gh auth login\n"
        "    .\\.venv\\Scripts\\python.exe tools\\create_v1_github_issues.py",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
