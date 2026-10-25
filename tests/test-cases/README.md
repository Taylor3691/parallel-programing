# Hồ sơ kiểm thử Stage 5 và Stage 6

Bộ kiểm thử riêng theo master test plan: 16 case Stage 5 và 15 case Stage 6. Giữ nguyên các file test cũ và source thuật toán.

## Chạy kiểm thử

Tại thư mục gốc repository, dùng CMake >=3.16, compiler C++17 và Python 3. Các notebook cần thêm pandas/matplotlib; kiểm tra ảnh CLI cần Pillow.

```bash
python -m pip install cmake pandas matplotlib pillow
python tests/run_stage_tests.py --stage 5
python tests/run_stage_tests.py --stage 6
```

Runner tự build target cần thiết. Có thể chọn riêng case bằng `--case 7`, chỉ định build bằng `--build build/stage56-testing`, và cập nhật mục Result của hồ sơ bằng `--update-reports`. Lệnh trả exit code 1 nếu có bất kỳ FAIL nào. Không coi exit code này là lỗi runner nếu log đã ghi assertion thất bại.

- Source riêng: `tests/stage5/test_stage5_master.cpp`, `tests/stage6/test_stage6_master.cpp`.
- Helper chung: `tests/test_support.hpp`; điều phối và kiểm tra artifacts: `tests/run_stage_tests.py`.
- Notebook: [`stage5-testing.ipynb`](../../notebooks/stage5-testing.ipynb), [`stage6-testing.ipynb`](../../notebooks/stage6-testing.ipynb). Notebook lưu output lượt chạy và hiển thị cả PASS/FAIL; không tự sửa hồ sơ Markdown.
- Mỗi case có process và timeout riêng, thư mục lượt chạy mới tránh dùng nhầm artifact cũ.
- Log, artifacts, command, working directory, môi trường, commit nền và SHA-256 source: `output/stage5/testing/` hoặc `output/stage6/testing/`. Đây là output local được gitignore; hồ sơ Markdown giữ log, notebook giữ bảng/ảnh để xem khi review.
- CTest đăng ký 29 case C++ (16 Stage 5 + 13 Stage 6). Chạy runner Python để có đủ kiểm tra JSON/CSV, suite Stage 5 cũ và 2 case CLI Stage 6.

## Kết quả đã chạy

Đã chạy trên CPU local và Google Colab runtime CPU (GCC 13.3.0), Release. Hai notebook chứa output Colab trước bản sửa Stage 6, Run all không lỗi cell; PASS/FAIL trùng local. Kết quả: **28/31 PASS** — Stage 5: **14/16**; Stage 6: **14/15**.

Các FAIL giữ nguyên để xác nhận sau khi sửa:

- [#4](https://github.com/Taylor3691/parallel-programing/issues/4): Stage 5 thiếu refit trên toàn bộ inliers, giao `leducthanhig`.
- [#5](https://github.com/Taylor3691/parallel-programing/issues/5): Stage 5 bỏ qua config override và chấp nhận threshold NaN/Inf, giao `leducthanhig`.
- [#6](https://github.com/Taylor3691/parallel-programing/issues/6): Stage 6 thêm hàng canvas khi tịnh tiến nguyên, giao `Trung0Minh`.

## Cách diễn giải tiêu chí

- Tọa độ H ánh xạ B → A. Identity chỉ cho panorama trùng ảnh gốc khi A và B giống nhau.
- Timing hữu hạn, không âm; bước rất ngắn có thể bằng 0. Total phải bao phủ thành phần, có dung sai serialize. Không assert thứ tự tỉ trọng timing vì phụ thuộc máy/tải.
- CSV Stage 5 hiện có hai phần: ma trận 9 cột rồi danh sách inlier_index, không phải một bảng chữ nhật duy nhất.
- CLI ảnh thật xuất **8** artifacts. CLI synthetic không chạy Stage 1–5 nên không có stage5.json/pipeline_timing.csv.
- Các hàm trong source được dùng đúng tên thực tế: `V0__homography_solve_4pt_dlt`, `V0__homography_check_collinear`, `V0__homography_RANSAC`; API hiện chưa có hàm refine công khai.
- CLI ảnh thật dùng một cặp site_03 Small. Không suy rộng PASS này cho mọi dataset, mọi ảnh 4K hoặc đường nối hoàn toàn không vết. Notebook hỗ trợ xem ảnh để đánh giá thêm.

## Ma trận test case

| Mã TC | Nội dung | Kết quả |
|---|---|---|
| [TC-Stage5-01](TC-Stage5-01.md) | Phép chiếu và nghịch đảo HomographyMatrix | PASS |
| [TC-Stage5-02](TC-Stage5-02.md) | Kiểm thực dữ liệu đầu vào | PASS |
| [TC-Stage5-03](TC-Stage5-03.md) | Lấy mẫu 4 điểm phân biệt bằng LCG | PASS |
| [TC-Stage5-04](TC-Stage5-04.md) | Phát hiện mẫu thẳng hàng suy biến | PASS |
| [TC-Stage5-05](TC-Stage5-05.md) | DLT 4 điểm trên biến đổi biết trước | PASS |
| [TC-Stage5-06](TC-Stage5-06.md) | Sai số reprojection và đếm inliers | PASS |
| [TC-Stage5-07](TC-Stage5-07.md) | Tinh chỉnh ma trận trên toàn bộ inliers | FAIL |
| [TC-Stage5-08](TC-Stage5-08.md) | Luồng RANSAC Stage 5 | PASS |
| [TC-Stage5-09](TC-Stage5-09.md) | Handoff Stage 4 sang Stage 5 | PASS |
| [TC-Stage5-10](TC-Stage5-10.md) | Data container và Service Stage 5 | PASS |
| [TC-Stage5-11](TC-Stage5-11.md) | Tham số RANSAC, seed và cấu hình không hợp lệ | FAIL |
| [TC-Stage5-12](TC-Stage5-12.md) | RANSAC với 50% outliers | PASS |
| [TC-Stage5-13](TC-Stage5-13.md) | Thiếu điểm và dữ liệu suy biến | PASS |
| [TC-Stage5-14](TC-Stage5-14.md) | Timing và getters Stage 5 | PASS |
| [TC-Stage5-15](TC-Stage5-15.md) | Reset và cộng dồn timing Stage 5 | PASS |
| [TC-Stage5-16](TC-Stage5-16.md) | Xuất JSON/CSV và suite Stage 5 cũ | PASS |
| [TC-Stage6-01](TC-Stage6-01.md) | Canvas, gốc tọa độ và ma trận tịnh tiến | PASS |
| [TC-Stage6-02](TC-Stage6-02.md) | Inverse warping và bilinear | PASS |
| [TC-Stage6-03](TC-Stage6-03.md) | Mask nhị phân và vùng rỗng | PASS |
| [TC-Stage6-04](TC-Stage6-04.md) | Feather blending theo Manhattan | PASS |
| [TC-Stage6-05](TC-Stage6-05.md) | Identity khớp ảnh gốc từng pixel | PASS |
| [TC-Stage6-06](TC-Stage6-06.md) | Luồng tích hợp Stage 6 | PASS |
| [TC-Stage6-07](TC-Stage6-07.md) | Handoff Stage 5 sang Stage 6 | PASS |
| [TC-Stage6-08](TC-Stage6-08.md) | Data container và Service Stage 6 | PASS |
| [TC-Stage6-09](TC-Stage6-09.md) | Giới hạn max_canvas_pixels | PASS |
| [TC-Stage6-10](TC-Stage6-10.md) | Tịnh tiến, co giãn và quay góc nhỏ | FAIL |
| [TC-Stage6-11](TC-Stage6-11.md) | H suy biến và chiếu qua vô cực | PASS |
| [TC-Stage6-12](TC-Stage6-12.md) | Timing và getters Stage 6 | PASS |
| [TC-Stage6-13](TC-Stage6-13.md) | Reset và cộng dồn timing Stage 6 | PASS |
| [TC-Stage6-14](TC-Stage6-14.md) | CLI synthetic và ground truth | PASS |
| [TC-Stage6-15](TC-Stage6-15.md) | CLI pipeline ảnh thực Stage 1 đến Stage 6 | PASS |

Nhánh `test/stage-5-6` chỉ chứa bộ kiểm thử và kết quả **trước sửa**: Stage 5 có 2 FAIL, Stage 6 có 1 FAIL. Bản sửa thuật toán được tách riêng ở nhánh `fix/stage-6`.
