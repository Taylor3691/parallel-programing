# CUDA Panorama Image Stitching

Dự án môn **CSC14120 - Parallel Programming** về xây dựng pipeline ghép hai ảnh có vùng chồng lấp thành một ảnh panorama. Mục tiêu chính là triển khai cùng một pipeline qua nhiều phiên bản, sau đó đo và phân tích hiệu năng giữa CPU, CUDA cơ bản và các phiên bản CUDA được tối ưu.

Stage 1 V0 đã có source, cấu hình, kiểm thử và notebook riêng; xem [hướng dẫn preprocessing](README_STAGE1.md).

## Tổng quan project

Pipeline xử lý gồm sáu giai đoạn:

1. **Preprocessing**: chuyển ảnh RGB sang grayscale và làm mượt bằng Gaussian blur.
2. **Keypoint detection**: tìm các điểm đặc trưng góc bằng FAST.
3. **Description**: tạo binary descriptor BRIEF-256 cho vùng lân cận của mỗi keypoint.
4. **Matching**: tìm các cặp keypoint tương ứng giữa hai ảnh bằng Hamming distance và Lowe's ratio test.
5. **Homography estimation**: ước lượng ma trận biến đổi phối cảnh 3x3 bằng RANSAC và 4-point DLT.
6. **Warping and blending**: warp ảnh thứ hai vào hệ tọa độ của ảnh thứ nhất và blend vùng chồng lấp (đang hoàn thiện).

Các stage 1-3 xử lý độc lập cho từng ảnh. Các stage 4-6 kết hợp dữ liệu của cả hai ảnh và sẽ được tối ưu song song hóa trên GPU bằng CUDA.

## Mục tiêu các phiên bản

| Phiên bản | Tên | Yêu cầu kỹ thuật |
|---|---|---|
| **V0** | Sequential CPU | Triển khai đơn luồng C++ chuẩn của pipeline đã chọn làm baseline đối chiếu về tính đúng đắn và tốc độ (speedup). |
| **V1** | Basic CUDA | Toàn bộ các stage chạy trên GPU bằng các kernel cơ bản (1 thread/pixel hoặc keypoint/match). |
| **V2** | Optimized | Tối ưu hóa có định hướng từ profiling (bộ nhớ shared, kernel fusion, constant memory, texture). |
| **V3, V4...** | Advanced Optimized | Tối ưu hóa sâu hơn (warp shuffle reduction, prefix-sum compaction, CUDA streams xử lý đồng thời hai ảnh). |

Mọi phiên bản phải dùng cùng phương pháp, tham số và input để kết quả benchmark có thể so sánh công bằng. Output của các phiên bản CUDA phải được kiểm tra đối chiếu với V0.

## Trạng thái hiện tại

- **Merged Stages 1–5 (V0 Sequential CPU)**:
  - **Stage 1 (Preprocessing)**: Chuyển xám và làm mờ Gaussian (`V0PreprocessingController`).
  - **Stage 2 (FAST Detection)**: Phát hiện keypoint FAST với NMS và Top-K (`V0FASTController`).
  - **Stage 3 (BRIEF Description)**: Trích xuất vector nhị phân 256-bit xác định (`V0BriefController`).
  - **Stage 4 (Hamming Matching)**: So khớp brute-force khoảng cách Hamming kết hợp Lowe's ratio test (`V0BruteMatchingController`).
  - **Stage 5 (RANSAC Homography)**: Ước lượng ma trận Homography bằng RANSAC và giải hệ 4 điểm DLT (`V0HomographyController`).
- **Core Pipeline & Benchmark Framework**:
  - **Pipeline Abstraction (`src/pipeline/`)**: Định nghĩa giao diện `IPipelineRunner` thống nhất và hiện thực `V0PipelineRunner` chuỗi hóa các stage từ 1 đến 5, sẵn sàng tích hợp Stage 6 khi hoàn thiện.
  - **Benchmark Harness (`src/benchmark/`)**: Quản lý đo đạc hiệu năng tuân thủ nghiêm ngặt Mục 4.2 của `Final.pdf`:
    - Chạy 1 vòng warm-up (loại khỏi thống kê).
    - Lặp $N$ lần đo có bấm giờ (mặc định 5 lần) bằng `std::chrono::high_resolution_clock`.
    - Tách biệt hoàn toàn thời gian đọc/ghi đĩa khỏi pipeline time.
    - Xuất bảng báo cáo chi tiết thời gian trung bình, thời gian tối thiểu của từng stage và tổng thời gian end-to-end.
  - **Unified CLI Application (`./stitch`)**: Điều phối phiên bản và tham số chạy qua giao diện dòng lệnh.
- **Bộ kiểm thử tự động (Unit Tests)**:
  - `test_stage3`: 16/16 test case passed.
  - `test_stage4`: 9/9 test case passed.
  - `test_stage5`: 14/14 test case passed.
  - `test_benchmark`: 11/11 test case passed (kiểm tra phân tích cú pháp CLI, xử lý lỗi, telemetry và thống kê benchmark).

## Hướng dẫn biên dịch và thực thi

### Yêu cầu môi trường
- Trình biên dịch C++ hỗ trợ C++17 (`g++` hoặc `clang++`).
- `cmake` (phiên bản $\ge 3.16$).
- `OpenCV` (tùy chọn, tự động dùng thư viện fallback `stb_image` nếu không tìm thấy).

### Các bước biên dịch
```bash
# 1. Tạo thư mục build và cấu hình
cmake -B build -S .

# 2. Biên dịch toàn bộ project
cmake --build build -j
```

### Chạy các bộ kiểm thử
```bash
# Chạy bộ test tích hợp Pipeline & Benchmark
./build/test_benchmark

# Chạy các bộ unit test từng stage
./build/test_stage3
./build/test_stage4
./build/test_stage5
```

### Chạy chương trình Panorama Benchmark (`./stitch`)
Cú pháp theo yêu cầu đề bài:
```bash
./build/stitch <left_image> <right_image> <output_image> --version <0|1|2|...> [--runs N]
```

- `<left_image>`: Đường dẫn ảnh RGB bên trái (Ảnh A, hệ quy chiếu chuẩn).
- `<right_image>`: Đường dẫn ảnh RGB bên phải (Ảnh B, cần warp vào A).
- `<output_image>`: Đường dẫn lưu ảnh kết quả (ví dụ `.jpg`, `.png`).
- `--version <V>`: Chọn phiên bản (hiện tại hỗ trợ `0`–`3`: V0 Sequential CPU, V1 Basic CUDA, V2 Device-Resident CUDA, V3 Memory-Optimized CUDA).
- `[--runs N]`: Số lần chạy đo đạc lấy trung bình (mặc định: `5`).

**Ví dụ chạy thực tế trên dataset:**
```bash
./build/stitch \
    data/processed/small/standard/site_03_pair_01_left_1280x720.jpg \
    data/processed/small/standard/site_03_pair_01_right_1280x720.jpg \
    output/panorama_site03.jpg \
    --version 0 \
    --runs 5
```

## Cấu trúc thư mục

```text
image-stitching/
|-- CMakeLists.txt
|-- README.md
|-- PROJECT_PLAN.md
|-- configs/
|-- data/
|-- documents/
|   |-- proposal/
|   |-- report/
|   `-- requirements/
|       |-- Final.pdf
|       `-- MidTerm.pdf
|-- src/
|   |-- 1-preprocessing/              # Stage 1: Grayscale & Gaussian Blur
|   |-- 2-keypoint-detection/         # Stage 2: FAST Keypoint Detection
|   |-- 3-description/                # Stage 3: BRIEF Feature Description
|   |-- 4-matching/                   # Stage 4: Brute-Force Feature Matching
|   |-- 5-homography-estimation/      # Stage 5: RANSAC Homography Estimation
|   |-- 6-warping-blending/           # Stage 6: Warping & Blending (In progress)
|   |-- base/                         # Xử lý ảnh cơ bản (ColorImage, GrayImage)
|   |-- include/                      # Headers chung và interface Service
|   |-- pipeline/                     # Pipeline Runner & Interfaces (V0, V1, ...)
|   |   |-- ipipeline_runner.hpp
|   |   |-- pipeline_types.hpp
|   |   |-- v0_pipeline_runner.hpp
|   |   `-- v0_pipeline_runner.cpp
|   |-- benchmark/                    # Benchmark Harness & CLI argument parser
|   |   |-- cli_options.hpp
|   |   |-- benchmark_harness.hpp
|   |   `-- benchmark_harness.cpp
|   `-- main.cpp                      # Điểm vào chính của CLI ./stitch
|-- tests/
|   |-- test_stage3.cpp
|   |-- test_stage4.cpp
|   |-- test_stage5.cpp
|   `-- test_benchmark.cpp            # Kiểm thử tích hợp CLI và Benchmark Harness
`-- .gitignore
```

## Kế hoạch triển khai

1. Hoàn thiện V0 trên CPU cho đủ sáu stage và tạo panorama mẫu.
2. Cố định dataset, tham số và cách đo thời gian.
3. Triển khai V1 bằng các CUDA kernel cơ bản.
4. Đo từng stage để xác định bottleneck.
5. Triển khai V2 và V3, mỗi phiên bản tập trung vào một nhóm tối ưu có bằng chứng profiling.
6. Kiểm tra độ tương đồng output giữa các phiên bản.
7. Chạy benchmark tối thiểu năm lần cho mỗi version và ba resolution.
8. Hoàn thiện notebook report, biểu đồ speedup, results gallery, failure analysis và tài liệu nộp bài.

## Dataset và benchmark

Dataset hiện có **8 cặp** tại các vị trí do người chụp đặt tên: **5 standard, 3 challenging**, gồm 16 ảnh raw nguyên byte và 48 ảnh processed. [Metadata](data/metadata.csv) có 24 dòng theo cặp × resolution. Xem nhanh các cặp ảnh trong [contact sheet](data/contact_sheet.jpg).

Mỗi cặp được crop giữa theo tỉ lệ 16:9 và resize thành small `1280x720`, medium `1920x1080`, large `3840x2160`. Cặp site 08 chụp dọc nên bản large được phóng 1.25 lần. `overlap_note` chỉ ghi một tỷ lệ phần trăm chung cho cả hai ảnh.

Xem [data/README.md](data/README.md) để đọc cách chuẩn hóa ảnh, kiểm tra SHA-256 và sử dụng đường dẫn trong metadata. Việc đăng ký site và họ tên/MSSV người phụ trách dataset cần nhóm bổ sung trước khi nộp. Panorama và timing được tạo từ chương trình stitching của nhóm.

Benchmark cần ghi nhận GPU, version, resolution, thời gian từng stage, tổng kernel time, host-device transfer time, end-to-end time, average và minimum khi cần. Không tính thời gian đọc và ghi file vào pipeline.
