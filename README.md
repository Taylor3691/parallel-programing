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

Repository đang ở giai đoạn khởi tạo và phân chia các stage:

- Đã có khung thư mục cho sáu stage của pipeline.
- Đã có một số file thử nghiệm cho preprocessing và keypoint detection ở V0.
- `src/main.cpp` hiện chưa có nội dung và chưa có executable hoàn chỉnh.
- Các thư mục CUDA, benchmark và test đang nằm trong kế hoạch nhưng chưa được triển khai đầy đủ.
- Chưa có `CMakeLists.txt`, file dependency hoàn chỉnh hoặc dataset được commit vào repository.

## Cấu trúc hiện tại

```text
parallel-programing/
|-- README.md
|-- PROJECT_PLAN.md
|-- documents/
|   |-- proposal/
|   |-- report/
|   `-- requirements/
|       |-- Final.pdf
|       `-- MidTerm.pdf
|-- notebooks/
|   |-- report.ipynb
|   |-- V0/
|   `-- V1/
|-- src/
|   |-- 1-preprocessing/
|   |   |-- V0-bluring.cpp
|   |   `-- V0-coverting-grayscale.cpp
|   |-- 2-keypoint-detection/
|   |   `-- V0-haris.cpp
|   |-- 3-description/
|   |-- 4-matching/
|   |-- 5-homography-estimation/
|   |-- 6-warping-blending/
|   |-- base/
|   |-- benchmark/
|   |-- utils/
|   `-- main.cpp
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
