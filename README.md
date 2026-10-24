# CUDA Panorama Image Stitching

Dự án môn **CSC14120 - Parallel Programming** về xây dựng pipeline ghép hai ảnh có vùng chồng lấp thành một ảnh panorama. Mục tiêu chính là triển khai cùng một pipeline qua nhiều phiên bản, sau đó đo và phân tích hiệu năng giữa CPU, CUDA cơ bản và các phiên bản CUDA được tối ưu.

Stage 1 V0 đã có source, cấu hình, kiểm thử và notebook riêng; xem [hướng dẫn preprocessing](README_STAGE1.md).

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

- **Stage 3 (Keypoint Description - BRIEF-256 V0 CPU)**: Đã hoàn thiện thuật toán baseline tuần tự trên CPU, đạt 100% tính xác định (determinism) và đóng gói nhị phân 256 bit tối ưu cho Stage 4 Matching. Xem chi tiết tại [README_STAGE3.md](README_STAGE3.md).
- **Hệ thống build CMake**: Sử dụng `CMakeLists.txt` chuẩn C++17, tự động biên dịch thư viện tĩnh `stage3_brief`, test runner `test_stage3` và ứng dụng pipeline `image_stitching_app`.
- **Cấu trúc dữ liệu & Interface chuẩn**: Sử dụng cấu trúc ảnh flat-buffer (`GrayImage` trong `src/include/image.hpp`) và kiến trúc OOP mở rộng (`Object`, `Input`, `Output`, `Service` trong `src/include/data.hpp`, `service.hpp`).
- **Bộ kiểm thử & Báo cáo**: Bộ test tự động (`tests/test_stage3.cpp`) gồm 14 test case tổng hợp kiểm thử toàn diện độ đúng thuật toán. Báo cáo thực nghiệm chi tiết tại `documents/report/stage3_brief_report.ipynb`.
- **Dataset**: Dataset đã được chuẩn bị, kèm metadata, checksum và contact sheet; xem [hướng dẫn dataset](data/README.md).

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

# 3. Thực thi bộ kiểm thử tự động Stage 3 (BRIEF Description)
./build/test_stage3

# 4. Chạy ứng dụng pipeline
./build/image_stitching_app configs/stage3.ini
```

## Cấu trúc hiện tại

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

Dataset hiện có **8 cặp** tại các vị trí do người chụp đặt tên: **5 standard, 3 challenging**, gồm 16 ảnh raw nguyên byte và 48 ảnh processed. [Metadata](data/metadata.csv) có 24 dòng theo cặp × resolution. Xem nhanh các cặp ảnh trong [contact sheet](data/contact_sheet.jpg).

Mỗi cặp được crop giữa theo tỉ lệ 16:9 và resize thành small `1280x720`, medium `1920x1080`, large `3840x2160`. Cặp site 08 chụp dọc nên bản large được phóng 1.25 lần. `overlap_note` chỉ ghi một tỷ lệ phần trăm chung cho cả hai ảnh.

Xem [data/README.md](data/README.md) để đọc cách chuẩn hóa ảnh, kiểm tra SHA-256 và sử dụng đường dẫn trong metadata. Việc đăng ký site và họ tên/MSSV người phụ trách dataset cần nhóm bổ sung trước khi nộp. Panorama và timing được tạo từ chương trình stitching của nhóm.

Benchmark cần ghi nhận GPU, version, resolution, thời gian từng stage, tổng kernel time, host-device transfer time, end-to-end time, average và minimum khi cần. Không tính thời gian đọc và ghi file vào pipeline.
