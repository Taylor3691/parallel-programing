# CUDA Panorama Image Stitching — CSC14120 Parallel Programming (Group 03)

Dự án môn **CSC14120 – Lập trình Song song** (Khoa Công nghệ Thông tin, Trường ĐH Khoa học Tự nhiên, ĐHQG-HCM): xây dựng và tối ưu hóa theo lộ trình APOD pipeline ghép hai ảnh có vùng chồng lấp thành ảnh panorama hoàn chỉnh trên GPU NVIDIA bằng **CUDA C++17**, gồm phiên bản tuần tự chuẩn **V0 (CPU)** và **4 phiên bản CUDA (`V1`, `V2`, `V3`, `V4`)**.

- **Nhóm thực hiện (Nhóm 03):**
  - `23120146` — **Hoàng Ngọc**
  - `23120165` — **Lê Đức Thành**
  - `23122007` — **Nguyễn Tấn Hùng**
  - `23122014` — **Hoàng Minh Trung**
- **Báo cáo Final (Notebook đầy đủ kết quả & biểu đồ):** [notebooks/Group03_Final_Report.ipynb](notebooks/Group03_Final_Report.ipynb)
- **Dataset (`datasets/`):** Không lưu trực tiếp trên Git để giữ repo gọn nhẹ; tự động tải và kiểm tra SHA-256 (`132/132`) qua `python tools/colab_setup.py --project-root .` (bản sao tham khảo trên Google Drive: [Google Drive — datasets/](https://drive.google.com/drive/folders/1MuCBHI5fh7QiydnyyQKsaTzYCUOiIcCx?usp=sharing))
- **Presentation Slides:** [Canva Slides (16 trang, 16:9)](https://www.canva.com/d/VfmdNWc7YvEacZA)
- **Presentation Video (YouTube Unlisted, 20–30 phút):** `Nộp đợt hoàn thiện`

---

## 1. Pipeline 6 Stage & Tham số cố định (`V0`–`V4`)

Tất cả các phiên bản dùng **cùng thuật toán và tham số** để so sánh hiệu năng công bằng (*apples-to-apples*):

| Stage | Phương pháp | Tham số cố định |
| :--- | :--- | :--- |
| **1. Preprocessing** | Grayscale BT.601 + Gaussian Blur $5\times 5$ | `0.299R + 0.587G + 0.114B`; $\sigma = 1.0$, biên `reflect-101` |
| **2. Keypoint Detection** | FAST-9 + NMS $7\times 7$ + Top-$K$ | `threshold = 20`, `consecutive_pixels = 9`, `nms_radius = 3`, `max_keypoints = 5000` |
| **3. Feature Description** | BRIEF-256 | `descriptor_bits = 256` (`8×uint32_t`), `patch_radius = 15`, `pattern_seed = 0x42524945u`, `Reject` |
| **4. Feature Matching** | Brute-Force Hamming + Lowe's Ratio Test | `ratio_threshold = 0.75f`, `max_hamming_distance = 256`, `cross_check = false`, `sort_by_distance = true` |
| **5. Homography Estimation** | RANSAC + 4-Point Normalized DLT (FP64) | `max_iterations = 1000`, `inlier_threshold = 3.0 * max(1.0, width_A / 1280.0)`, `seed = 42` |
| **6. Warping & Blending** | Inverse Bilinear Warping + Separable L1 DT Feathering | `max_canvas_pixels = 200,000,000`, `--fmad=false` ở Stage 6 CUDA |

---

## 2. Tổng quan 5 Phiên bản (`V0` + 4 Phiên bản CUDA `V1`–`V4`)

| Version | Tên | Chiến lược kỹ thuật chính | File mã nguồn chính | Kiểm chứng độ chính xác |
| :--- | :--- | :--- | :--- | :--- |
| **V0** | Sequential CPU | Triển khai C++17 đơn luồng tuần tự 6 stage làm baseline đối chiếu | [src/pipeline/v0_pipeline_runner.cpp](src/pipeline/v0_pipeline_runner.cpp) | `15/15` standard PASS (mốc đối chứng) |
| **V1** | Basic CUDA | Toàn bộ 6 stage chạy trên GPU bằng kernel cơ bản (global memory, cấp phát/chép H2D-D2H rời từng stage) | [src/pipeline/v1_pipeline_runner.cpp](src/pipeline/v1_pipeline_runner.cpp) | `15/15` standard PASS (`MACE(V1, GT) = 2.52 px`) |
| **V2** | System & Pipeline Opt | Buffer *device-resident* (`GpuPipelineWorkspace`), `PinnedBuffer`, 2 CUDA streams (`streamA`/`streamB`), 4-chunk async D2H | [src/pipeline/v2_pipeline_runner.cu](src/pipeline/v2_pipeline_runner.cu) | **Bit-exact 100%** với V1 (`max_px_diff = 0 px`, `PSNR = 99.99 dB`) |
| **V3** | Memory Hierarchy & Fusion (**Nhanh nhất**) | S1 fused gray+blur-H Q8.8 + SMEM halo; S3 `__constant__` + `__ldg()` + `uint4`; S4 SMEM tiled B + `__popcll`; S6 Analytical A + SMEM-transposed DT + Fused Blend (`19 → 13 B/px`) | [src/pipeline/v3_pipeline_runner.cu](src/pipeline/v3_pipeline_runner.cu) | S3/S4/S6 **bit-exact** với V2; `15/15` standard PASS (`MACE = 4.06 px`); nhanh nhất cả 3 độ phân giải (`8.74 / 15.99 / 54.62 ms`) |
| **V4** | Stage 2 SMEM + Scan Radix Sort | S2 SMEM Halo `22×22` (`v4_fast_score_smem_kernel`) + 1-Bit Counting Sort dùng Brent-Kung Parallel Scan (`V4-FAST.cu`, không dùng thư viện ngoài) | [src/pipeline/v4_pipeline_runner.cu](src/pipeline/v4_pipeline_runner.cu), [src/2-keypoint-detection/V4-FAST.cu](src/2-keypoint-detection/V4-FAST.cu) | **Bit-exact 100%** với V3 (`max_px_diff = 0 px`, `PSNR = 99.99 dB` trên `15/15` standard); bộc lộ đánh đổi launch overhead (`582 → 729`) vs Turing L1 cache |

---

## 3. Yêu cầu phần cứng & phần mềm (Setup & Requirements)

- **GPU:** NVIDIA CUDA GPU (Compute Capability $\ge 6.0$; toàn bộ số liệu báo cáo đo trên **Google Colab Tesla T4 — 15360 MiB VRAM, `sm_75`**).
- **Trình biên dịch & Build tools:**
  - `CUDA Toolkit` 12.x / 13.0 (`nvcc`)
  - `g++` $\ge 11$ (hỗ trợ C++17)
  - `CMake` $\ge 3.16$ (khuyến nghị cài thêm `ninja-build` để biên dịch nhanh)
  - **Không bắt buộc OpenCV cho phần C++:** dự án tự động dùng `stb_image` / `stb_image_write` tích hợp sẵn tại [src/third-party/](src/third-party/).
- **Python (chạy notebook báo cáo & tải dataset):** Python $\ge 3.10$, cài thư viện qua [requirements.txt](requirements.txt); script [tools/colab_setup.py](tools/colab_setup.py) dùng `gdown` để tải & giải nén `datasets/`.
- **Profiling (tùy chọn):** `NVIDIA Nsight Systems` (`nsys`) để thu thập timeline và CUDA API/Kernel summary.

---

## 4. Hướng dẫn Biên dịch (Compilation Commands)

```bash
# 1. Cài đặt thư viện Python (nếu chạy notebook/script phân tích)
pip install -r requirements.txt

# 2. Tải và giải nén datasets/ (132 files) nếu chưa có
python tools/colab_setup.py --project-root .

# 3. Cấu hình CMake ở chế độ Release (ví dụ Tesla T4: CMAKE_CUDA_ARCHITECTURES=75; bỏ qua cờ này để dùng native)
cmake -S . -B build-release \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -G Ninja

# 4. Biên dịch chương trình chính ./stitch (CMake tự động copy ./stitch về thư mục gốc repo) và các bộ kiểm thử tự động
cmake --build build-release --target \
  stitch \
  test_benchmark \
  test_cuda_foundation \
  test_v2_pipeline \
  test_v3_pipeline \
  test_v4_pipeline \
  -j
```

*(Lưu ý: Trên GPU kiến trúc khác, thay `75` bằng Compute Capability tương ứng, ví dụ `86` cho RTX 30xx hoặc `89` cho RTX 40xx.)*

---

## 5. Hướng dẫn Thực thi & Kiểm thử (Execution Instructions)

### 5.1. Chạy chương trình hợp nhất `./stitch`

Cú pháp:

```bash
./build-release/stitch <left_image> <right_image> <output_image> --version <0|1|2|3|4> [--runs N]
```

Ví dụ chạy trên cặp ảnh 4K `site_01_pair_01` (`3840×2160`) qua cả 5 phiên bản (1 lượt warm-up + 5 lượt đo):

```bash
mkdir -p output/demo

# V0: Sequential CPU
./build-release/stitch \
  datasets/processed/large/standard/site_01_pair_01_left_3840x2160.jpg \
  datasets/processed/large/standard/site_01_pair_01_right_3840x2160.jpg \
  output/demo/site01_v0.jpg --version 0 --runs 5

# V1..V4: Basic CUDA -> Optimized CUDA
for v in 1 2 3 4; do
  ./build-release/stitch \
    datasets/processed/large/standard/site_01_pair_01_left_3840x2160.jpg \
    datasets/processed/large/standard/site_01_pair_01_right_3840x2160.jpg \
    "output/demo/site01_v${v}.jpg" --version "$v" --runs 5
done
```

### 5.2. Chạy bộ kiểm thử tự động & Profiling `nsys`

```bash
./build-release/test_benchmark
./build-release/test_cuda_foundation
./build-release/test_v2_pipeline
./build-release/test_v3_pipeline
./build-release/test_v4_pipeline

# Profiling Nsight Systems trên cặp 4K (ví dụ V4)
nsys profile --force-overwrite=true --stats=true -o output/demo/v4_4k \
  ./build-release/stitch \
  datasets/processed/large/standard/site_01_pair_01_left_3840x2160.jpg \
  datasets/processed/large/standard/site_01_pair_01_right_3840x2160.jpg \
  output/demo/v4_4k.jpg --version 4 --runs 2
```

### 5.3. Chạy toàn bộ Báo cáo trên Google Colab

Mở [notebooks/Group03_Final_Report.ipynb](notebooks/Group03_Final_Report.ipynb) trên Google Colab (Runtime GPU **T4**) và chọn **`Runtime → Run all`**. Cell 1 sẽ tự động tải [tools/colab_setup.py](tools/colab_setup.py) để clone repo, tải `datasets/` (`132/132` SHA-256 verified), rồi biên dịch Release và benchmark toàn bộ `V0–V4` + profiling `nsys` trong cùng một phiên T4 sạch.

---

## 6. Kết quả đầu ra kỳ vọng (Expected Outputs)

1. **Console & JSON đi kèm (`<output_image>.json`):**
   - In bảng phân rã chi tiết từng stage (`Stage 1`–`6`), `Host-Device Transfer`, `Host Glue Overhead`, `Total Processing Time` (trung bình/min/max qua `N` lượt chạy, tách biệt khỏi `io_read_ms` và `io_write_ms`), kèm số lượng keypoint, inliers và ma trận homography $3\times 3$.
   - Xuất ảnh panorama `<output_image>` và file thống kê `<output_image>.json`.
2. **Kết quả thực đo chuẩn trên `Tesla T4` (`sm_75`, trung bình 5 cặp `standard`, `--runs 5`):**

| Độ phân giải | V0 CPU (ms) | V1 Basic (ms) | V2 System (ms) | V3 MemOpt (ms) | V4 AlgoOpt (ms) | Best Speedup vs V0 | Best FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Small (`1280×720`)** | 1034.63 | 44.90 (`23.04×`) | 11.87 (`87.17×`) | **8.74** (`118.36×`) | 10.33 (`100.19×`) | **118.36×** (V3) | **114.4** |
| **Medium (`1920×1080`)** | 1678.85 | 89.09 (`18.84×`) | 21.66 (`77.52×`) | **15.99** (`104.96×`) | 19.67 (`85.34×`) | **104.96×** (V3) | **62.5** |
| **Large (`3840×2160`)** | 5240.02 | 296.89 (`17.65×`) | 70.64 (`74.18×`) | **54.62** (`95.94×`) | 56.88 (`92.13×`) | **95.94×** (V3) | **18.3** |

- **Kiểm chứng tính đúng đắn & Failure Case:** `V2` khớp bit-exact 100% với `V1`, `V4` khớp bit-exact 100% với `V3` (`max_px_diff = 0 px`, `min_PSNR = 99.99 dB` trên `15/15` cặp `standard`). Độ chính xác `15/15` cặp `standard` đạt PASS với `MACE(V0, GT) = 3.01 px`, `MACE(V1/V2, GT) = 2.52 px`, `MACE(V3/V4, GT) = 4.06 px`. Trường hợp lỗi dự kiến `large/challenging/site_06_pair_01` do ngược sáng/flare trực diện + overlap `25.9%` khiến ảnh phải chỉ còn `109` keypoints.
- **Phân tích `nsys` & Overhead @ 4K (`site_01_pair_01`):** V1 chịu `78.0%` overhead (`132× cudaMalloc = 199.85 ms`, `102× cudaMemcpyAsync` với `399.43 MB` H2D + `177.02 MB` D2H) → V2 giảm `4.20×` Wall Time (`cudaMalloc 2.00 ms`, PCIe `-5.65×`, Host Glue `-15.37×`) → V3 giảm `1.40×` tổng GPU kernel time (`277.07 → 197.95 ms`) và `-31.6%` đỉnh VRAM Stage 6 (`19 → 13 B/px`) → V4 bit-exact với V3 (`cudaLaunchKernel` tăng `582 → 729` do `34–36` bit passes).

---

## 7. Cấu trúc thư mục

```text
parallel-programing/
|-- CMakeLists.txt
|-- README.md
|-- requirements.txt
|-- datasets/                        # 8 cặp ảnh gốc & 24 test cases + GT + SHA-256 (tải tự động qua tools/colab_setup.py, không lưu trên Git)
|-- documents/
|   `-- report/assets/v2/            # Ảnh timeline tham chiếu Nsight Systems (v1-timeline, v2-timeline, v2-2-stream-concurrency)
|-- notebooks/
|   `-- Group03_Final_Report.ipynb   # Báo cáo Final hoàn chỉnh (đã chạy đầy đủ output V0-V4 trên T4)
|-- src/
|   |-- 1-preprocessing/             # Stage 1: V0, V1, V3 (SMEM halo + Q8.8)
|   |-- 2-keypoint-detection/        # Stage 2: V0, V1, V4 (SMEM Halo 22x22 + 1-Bit Scan Radix Sort)
|   |-- 3-description/               # Stage 3: V0, V1, V3 (__constant__ + __ldg() + uint4)
|   |-- 4-matching/                  # Stage 4: V0, V1, V3 (SMEM tiled B + __popcll)
|   |-- 5-homography-estimation/     # Stage 5: V0, V1 (RANSAC + 4-pt Normalized DLT FP64)
|   |-- 6-warping-blending/          # Stage 6: V0, V1, V2, V3 (Analytical A + SMEM-transposed DT + Fused Blend)
|   |-- base/                        # ColorImage, GrayImage, image I/O
|   |-- benchmark/                   # BenchmarkHarness & CLI options
|   |-- cuda/                        # GpuPipelineWorkspace, PinnedBuffer, device types
|   |-- include/                     # Headers & stage service interfaces
|   |-- pipeline/                    # V0..V4 PipelineRunner & V2 stage launchers
|   |-- third-party/                 # stb_image / stb_image_write
|   |-- utils/                       # final_report_utils.py & Python analysis helpers
|   `-- main.cpp                     # Unified CLI ./stitch
|-- tests/                           # Unit & E2E verification tests (test_v2..v4_pipeline, test_benchmark, ...)
`-- tools/                           # colab_setup.py, run_all_t4_experiments.py & các script hỗ trợ dataset/benchmark
```
