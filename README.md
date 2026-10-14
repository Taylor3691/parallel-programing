# CUDA Panorama Image Stitching

Dự án môn **CSC14120 - Parallel Programming** về xây dựng pipeline ghép hai ảnh có vùng chồng lấp thành một ảnh panorama. Mục tiêu chính là triển khai cùng một pipeline qua nhiều phiên bản, sau đó đo và phân tích hiệu năng giữa CPU, CUDA cơ bản và các phiên bản CUDA được tối ưu.

## Tổng quan project

Pipeline dự kiến gồm sáu giai đoạn:

1. **Preprocessing**: chuyển ảnh RGB sang grayscale và làm mượt bằng Gaussian blur.
2. **Keypoint detection**: tìm các điểm đặc trưng như góc bằng Harris hoặc FAST.
3. **Description**: tạo binary descriptor cho vùng lân cận của mỗi keypoint.
4. **Matching**: tìm các cặp keypoint tương ứng giữa hai ảnh bằng Hamming distance và ratio test.
5. **Homography estimation**: ước lượng ma trận biến đổi phối cảnh bằng RANSAC và DLT.
6. **Warping and blending**: warp ảnh thứ hai vào hệ tọa độ của ảnh thứ nhất và blend vùng chồng lấp.

Các stage 1-3 có thể xử lý độc lập cho hai ảnh. Các stage 4-6 cần dữ liệu của cả hai ảnh và có thể tận dụng CUDA để song song hóa matching, ước lượng homography, warp và blending.

## Mục tiêu các phiên bản

| Phiên bản | Mục tiêu |
|---|---|
| V0 | Sequential trên CPU, dùng làm baseline về độ đúng và thời gian. |
| V1 | Basic CUDA, chuyển các phép tính chính sang kernel GPU cơ bản. |
| V2 | Tối ưu preprocessing và memory bằng separable blur, shared memory hoặc giảm host-device transfer. |
| V3 | Tối ưu matching bằng Hamming distance với `__popc`, shared-memory tiling và truy cập coalesced. |

Mọi phiên bản phải dùng cùng phương pháp, tham số và input để kết quả benchmark có thể so sánh công bằng. Output của các phiên bản CUDA phải được kiểm tra với V0.

## Trạng thái hiện tại

- **Stage 2 (Keypoint Detection - Harris V0 CPU)**: Đã hoàn thiện thuật toán baseline tuần tự trên CPU, đạt độ chính xác cao và tính xác định (determinism).
- **Hệ thống build CMake**: Dự án sử dụng `CMakeLists.txt` chuẩn C++17, tự động biên dịch thư viện tĩnh `stage2_harris`, test runner `test_stage2` và ứng dụng pipeline `image_stitching_app`.
- **Cấu trúc dữ liệu & Interface chuẩn**: Định nghĩa cấu trúc ảnh flat-buffer (`GrayImage`, `FloatImage`, `ColorImage` trong `src/include/image.hpp`) và kiến trúc OOP mở rộng (`Object`, `Input`, `Output`, `Service` trong `src/include/data.hpp`, `service.hpp`).
- **Bộ kiểm thử & Báo cáo**: Bộ test tự động (`tests/test_stage2.cpp`) sinh ảnh tổng hợp đa dạng góc trên bộ nhớ, xuất kết quả CSV/JSON/BMP ra thư mục `output/`. Báo cáo thực nghiệm chi tiết tại `documents/report/stage2_harris_report.ipynb`.

## Hướng dẫn biên dịch và thực thi

### Yêu cầu môi trường
- Trình biên dịch C++ hỗ trợ C++17 (`g++` hoặc `clang++`).
- `cmake` (phiên bản $\ge 3.16$).

### Các bước biên dịch và chạy
```bash
# 1. Tạo thư mục build và sinh cấu hình
cmake -B build

# 2. Biên dịch toàn bộ dự án
cmake --build build

# 3. Thực thi bộ kiểm thử tự động Stage 2 (Harris Corner)
./build/test_stage2

# 4. Chạy ứng dụng pipeline chính
./build/image_stitching_app
```

## Cấu trúc thư mục

```text
image-stitching/
|-- CMakeLists.txt
|-- README.md
|-- PROJECT_PLAN.md
|-- documents/
|   |-- proposal/
|   |-- report/
|   |   `-- stage2_harris_report.ipynb
|   `-- requirements/
|       |-- Final.pdf
|       `-- MidTerm.pdf
|-- src/
|   |-- 1-preprocessing/
|   |   |-- V0-bluring.cpp
|   |   `-- V0-coverting-grayscale.cpp
|   |-- 2-keypoint-detection/
|   |   |-- V0-harris.cpp
|   |   |-- V0-harris.hpp
|   |   `-- stage2_types.hpp
|   |-- 3-description/
|   |-- 4-matching/
|   |-- 5-homography-estimation/
|   |-- 6-warping-blending/
|   |-- include/
|   |   |-- data.hpp
|   |   |-- image.hpp
|   |   `-- service.hpp
|   |-- utils/
|   |   |-- image_io.cpp
|   |   |-- image_io.hpp
|   |   `-- timer.hpp
|   `-- main.cpp
|-- tests/
|   `-- test_stage2.cpp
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

Theo yêu cầu project, dataset cần có:

- Ba cặp ảnh standard từ ba địa điểm khác nhau.
- Một cặp ảnh challenging để phân tích trường hợp thất bại.
- Mỗi cặp được crop theo tỉ lệ 16:9 và resize thành:
	- Small: `1280x720`
	- Medium: `1920x1080`
	- Large: `3840x2160`

Benchmark cần ghi nhận GPU, version, resolution, thời gian từng stage, tổng kernel time, host-device transfer time, end-to-end time, average và minimum khi cần. Không tính thời gian đọc và ghi file vào pipeline.
