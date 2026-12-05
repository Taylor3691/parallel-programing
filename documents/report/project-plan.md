# Kế hoạch dự án - CUDA Panorama Image Stitching

## 1. Mục tiêu

Xây dựng một pipeline ghép hai ảnh panorama cùng một bộ phương pháp và tham số cho tất cả phiên bản:

1. V0: Sequential, chạy trên CPU, làm baseline về độ đúng và tốc độ.
2. V1: Basic CUDA, mỗi stage chạy bằng kernel GPU cơ bản.
3. V2: Tối ưu memory và phép lọc, tập trung vào separable Gaussian blur và dữ liệu truy cập coalesced.
4. V3: Tối ưu matching, tập trung vào Hamming distance với `__popc`, shared-memory tiling và giữ dữ liệu trên GPU.

Tất cả phiên bản phải tạo kết quả tương đương V0, đo cùng một GPU và trên cùng input.

## 2. Phạm vi pipeline

| Stage | Phương pháp dự kiến | Kết quả cần lưu |
|---|---|---|
| 1. Preprocessing | RGB to grayscale + Gaussian blur | Ảnh grayscale/blur của A và B |
| 2. Keypoint detection | FAST hoặc Harris, giới hạn top-K | Danh sách keypoint |
| 3. Description | BRIEF/ORB-like binary descriptor 256 bit | Descriptor của mỗi keypoint |
| 4. Matching | Brute-force Hamming + Lowe ratio test | Cặp match giữa A và B |
| 5. Homography | RANSAC 4-point DLT | Ma trận homography 3x3 + inliers |
| 6. Warping/blending | Inverse warp bilinear + feather blending | Ảnh panorama cuối |

### Tham số cần cố định

- Số keypoint tối đa: `K`.
- Kích thước descriptor: 256 bit.
- Ngưỡng ratio test: `ratio_threshold`.
- Số lần lặp RANSAC: `ransac_iterations`.
- Ngưỡng inlier: `inlier_threshold`.
- Kích thước block CUDA: `block_size`.
- Số lần benchmark mặc định: 5.

Các giá trị thật phải được đặt trong một file config hoặc một khu vực cấu hình chung, không thay đổi giữa V0, V1, V2 và V3.

## 3. Kế hoạch triển khai

### Giai đoạn A - Chuẩn bị và baseline

- [ ] Chốt 3 cặp ảnh standard và 1 cặp ảnh challenging.
- [ ] Crop ảnh theo tỉ lệ 16:9.
- [ ] Tạo ba kích thước cho mỗi cặp: 1280x720, 1920x1080, 3840x2160.
- [ ] Chọn một bộ phương pháp có thể cài đặt cả CPU và CUDA.
- [ ] Viết hàm đọc ảnh, kiểm tra kích thước và lưu output.

### Giai đoạn B - V0 Sequential

- [ ] Cài đặt đầy đủ 6 stage trên CPU.
- [ ] Dùng `std::chrono::high_resolution_clock` để đo thời gian.
- [ ] Đo thời gian từng stage và end-to-end, không tính đọc/ghi file.
- [ ] Lưu ảnh panorama, homography, số match và số inlier.
- [ ] Kiểm tra các trường hợp ít match hoặc không tìm thấy homography.

### Giai đoạn C - V1 Basic CUDA

- [ ] Chuyển preprocessing sang CUDA kernel, một thread xử lý một pixel.
- [ ] Chuyển keypoint response và descriptor sang CUDA.
- [ ] Chuyển matching sang CUDA, ban đầu dùng global memory.
- [ ] Chuyển warp/blend sang CUDA, một thread xử lý một pixel output.
- [ ] RANSAC có thể chạy CUDA nếu phù hợp; phần tính toán/kiểm tra phải được ghi rõ.
- [ ] Dùng CUDA events để đo từng stage và tổng kernel time.
- [ ] So sánh output V1 với V0 bằng ảnh và metric sai số.

### Giai đoạn D - V2: Tối ưu preprocessing và memory

- [ ] Chạy profiling V1 để xác định stage chiếm nhiều thời gian nhất.
- [ ] Thay Gaussian blur 2D bằng separable blur ngang + dọc.
- [ ] Sử dụng shared-memory tile và halo cho blur nếu profiling ủng hộ.
- [ ] Fuse grayscale và blur nếu không làm thay đổi kết quả quá ngưỡng cho phép.
- [ ] Giảm host-device transfer bằng cách giữ trung gian trên GPU.
- [ ] Đo lại từng stage, total kernel, transfer và end-to-end.

### Giai đoạn E - V3: Tối ưu matching

- [ ] Profiling V2 và ghi lại bottleneck của matching.
- [ ] Lưu descriptor theo dạng phù hợp với truy cập coalesced.
- [ ] Dùng `__popc` để tính Hamming distance trên các word 32-bit.
- [ ] Dùng shared-memory tiling cho các descriptor của image B.
- [ ] Áp dụng ratio test và early termination nếu vẫn giữ cùng quy tắc kết quả.
- [ ] Kiểm tra lại số match, homography, inlier và chất lượng panorama.

### Giai đoạn F - Benchmark và phân tích

- [ ] Warm-up một lần trước khi đo.
- [ ] Chạy tối thiểu 5 lần cho mỗi version và mỗi resolution.
- [ ] In tên GPU trong mỗi kết quả.
- [ ] Báo cáo average và minimum nếu variance lớn.
- [ ] Tính speedup so với V0 và so với version trước.
- [ ] Lưu kết quả dạng CSV/JSON để notebook đọc lại, không nhập tay.
- [ ] Chụp profiling evidence bằng Nsight Systems/Compute hoặc công cụ tương đương.

### Giai đoạn G - Notebook và deliverables

- [ ] Notebook chạy từ trên xuống dưới trên Colab GPU sau khi upload dataset.
- [ ] Hiển thị thông tin team và bảng đóng góp.
- [ ] Giải thích method, tham số, V0, V1, V2, V3.
- [ ] Hiển thị output panorama và kết quả verification.
- [ ] Tạo bảng speedup và biểu đồ theo resolution.
- [ ] Tạo results gallery cho 3 cặp standard và 1 cặp challenging.
- [ ] Viết failure analysis.
- [ ] Thêm references, external code citation và AI usage declaration.
- [ ] Cập nhật README với setup, build, run, hardware và expected output.
- [ ] Kiểm tra notebook Run All và lưu output cells trước khi nộp.

## 4. Cấu trúc folder dự kiến

```text
parallel-programing/
|-- README.md
|-- PROJECT_PLAN.md
|-- .gitignore
|
|-- data/
|   |-- raw/
|   |   |-- site_01/
|   |   |   |-- left.jpg
|   |   |   `-- right.jpg
|   |   |-- site_02/
|   |   |-- site_03/
|   |   `-- challenging/
|   |-- processed/
|   |   |-- small/              # 1280x720
|   |   |-- medium/             # 1920x1080
|   |   `-- large/              # 3840x2160
|   `-- README.md               # Nguồn ảnh và quy tắc dataset
|
|-- include/
|   |-- common.hpp
|   |-- config.hpp
|   |-- image.hpp
|   |-- pipeline.hpp
|   `-- benchmark.hpp
|
|-- src/
|   |-- main.cpp                # CLI: --version, --runs
|   |-- common/
|   |   |-- image_io.cpp
|   |   |-- metrics.cpp
|   |   `-- config.cpp
|   |-- cpu/                    # V0
|   |   |-- preprocessing_cpu.cpp
|   |   |-- keypoints_cpu.cpp
|   |   |-- descriptors_cpu.cpp
|   |   |-- matching_cpu.cpp
|   |   |-- homography_cpu.cpp
|   |   |-- warp_blend_cpu.cpp
|   |   `-- pipeline_v0.cpp
|   |-- cuda_basic/              # V1
|   |   |-- preprocessing_basic.cu
|   |   |-- keypoints_basic.cu
|   |   |-- descriptors_basic.cu
|   |   |-- matching_basic.cu
|   |   |-- homography_basic.cu
|   |   |-- warp_blend_basic.cu
|   |   `-- pipeline_v1.cu
|   |-- cuda_optimized/          # V2, V3
|   |   |-- preprocessing_v2.cu
|   |   |-- matching_v3.cu
|   |   |-- memory_utils.cu
|   |   `-- pipeline_optimized.cu
|   `-- benchmark/
|       |-- timer_cpu.cpp
|       |-- timer_cuda.cu
|       `-- result_writer.cpp
|
|-- notebooks/
|   |-- V0/
|   |   `-- main.ipynb
|   |-- V1/
|   |   `-- main.ipynb
|   |-- V2/
|   |   `-- main.ipynb
|   |-- V3/
|   |   `-- main.ipynb
|   `-- report.ipynb        # Notebook report chinh de nop
|
|-- benchmarks/
|   |-- configs/
|   |   `-- benchmark_config.json
|   |-- raw_results/
|   |-- processed_results/
|   `-- run_benchmarks.py
|
|-- profiling/
|   |-- V1/
|   |-- V2/
|   |-- V3/
|   `-- README.md
|
|-- outputs/
|   |-- panoramas/
|   |-- keypoints_matches/
|   |-- tables/
|   `-- figures/
|
|-- documents/
|   |-- proposal/
|   |-- report/
|   |-- requirements/
|   `-- presentation/
|
|-- tests/
|   |-- test_cpu_pipeline.cpp
|   |-- test_cuda_pipeline.cu
|   |-- test_homography.cpp
|   `-- test_output_consistency.py
|
|-- CMakeLists.txt
`-- requirements.txt
```

## 5. Quy ước quản lý kết quả

- Không commit ảnh raw dung lượng lớn nếu không cần; ghi rõ cách tải dataset trong `data/README.md`.
- Mỗi kết quả benchmark phải có: version, GPU, resolution, input pair, số runs, average, minimum, transfer time và end-to-end time.
- Mỗi output sinh bởi code đặt trong `outputs/`; không sửa bằng tay.
- Mỗi optimization phải có một file profiling hoặc bảng timing làm bằng chứng.
- Không dùng số liệu giả lập trong notebook. Tất cả số liệu phải được tạo từ lệnh benchmark.
- Giữ nguyên bộ tham số giữa các version khi so sánh tốc độ.

## 6. Definition of Done

Dự án được xem là hoàn thành khi:

- V0, V1, V2 và V3 build và chạy bằng cùng CLI.
- Mỗi version tạo panorama hợp lệ trên các cặp ảnh standard.
- Kết quả được kiểm tra với V0 và có failure analysis cho cặp challenging.
- Có benchmark ít nhất 5 lần cho 3 resolution.
- Có speedup table, per-stage timing và profiling evidence.
- Notebook chạy được từ đầu đến cuối trên Colab GPU và đã lưu output.
- README, source code, report, slides và video link đầy đủ.
