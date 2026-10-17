# Stage 1 — Preprocessing V0 CPU

**Tác giả:** Nguyễn Tấn Hùng — MSSV **23122007**. OpenAI Codex hỗ trợ triển khai, kiểm thử và soạn báo cáo; người phụ trách cần hiểu và giải thích mã khi bảo vệ.

Stage 1 nhận một ảnh màu RGB/BGR 8 bit, chuyển thành grayscale rồi Gaussian blur 2D tuần tự. Output là hai buffer một kênh `uint8`, `[0,255]`, cùng kích thước input. [Notebook](notebooks/stage1_preprocessing.ipynb) chứa đầy đủ lý thuyết, hình từ chương trình, kiểm thử, timing và nhận xét. Đây là executable cho riêng Stage 1, dùng để tích hợp vào pipeline panorama sau này.

## Cài đặt và chạy lại

Cần Linux/Colab, `g++` hỗ trợ C++17, Python **3.12 trở lên** và các dependency đã khóa. V0 không cần GPU, CUDA hoặc OpenCV C++. stb đọc/ghi ảnh được vendor trong source cùng license và commit upstream.

Chạy từ gốc checkout nhánh `feature/stage1-preprocessing`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-stage1.txt
python scripts/stage1.py all
```

`all` build executable release, chạy unit test và ASan/UBSan kèm leak detection, xử lý đủ 48 ảnh × 5 lượt đo, kiểm chứng từng ảnh, rồi chạy thí nghiệm tham số. Có thể chạy từng bước:

```bash
python scripts/stage1.py build
python scripts/stage1.py test
python scripts/stage1.py run --runs 5
python scripts/stage1.py sweep
```

Ví dụ xử lý độc lập một ảnh:

```bash
./build/stage1 data/processed/small/standard/site_03_pair_01_left_1280x720.jpg \
  --config configs/stage1.ini --output-dir output/stage1/full/demo \
  --version 0 --runs 5 --dump-input
```

`--dump-input` lưu RGB PNG từ đúng pixel stb đã decode cho đối chiếu. Mỗi ảnh tạo `_grayscale.png`, `_blur.png` và JSON định danh, kích thước, dtype, format, cấu hình, warm-up và timing từng lượt. Việc đọc/ghi PNG/JPEG nằm ngoài timing. Lỗi trả exit code khác 0 và thông báo trên stderr.

Mở notebook sau khi checkout/giải nén repository có `src/`, `scripts/`, `configs/`, `tests/`, `requirements-stage1.txt` và `data/`. Chọn **Run all**. Trong Colab, cell setup cho phép upload ZIP repository nếu chưa có checkout; dataset private cần được cung cấp cùng source. Notebook build từ các file C++ được nộp, không chứa bản sao thuật toán.

## Cấu hình và giao diện

`configs/stage1.ini` là cấu hình chuẩn: kernel 5, sigma 1, `reflect101`, RGB, miền output `[0,255]`. `kernel_size` phải lẻ trong `[1,255]`, sigma hữu hạn và dương. V0 hỗ trợ `reflect101`/`replicate`, RGB/BGR; output range chỉ chấp nhận `[0,255]`. Grayscale có sẵn, RGBA, file hỏng hoặc buffer thiếu đều bị từ chối rõ ràng; không tự chuyển kênh ngầm.

API công khai nằm trong `src/1-preprocessing/stage1.hpp`:

```cpp
Stage1Result V0__preprocessing_process(const Stage1Input&, const Stage1Config&);
GrayImage V0__preprocessing_convert_grayscale(const ColorImage&, const Stage1Config&);
GrayImage V0__preprocessing_gaussian_blur(const GrayImage&, const Stage1Config&);
```

`Stage1Input : Input`, `Stage1Result : Output`, cấu hình/timing kế thừa `Data`, service kế thừa `Service`. `Stage1Service::execute` trả con trỏ do caller sở hữu; dùng `std::unique_ptr<Output>`. Các hàm typed trả giá trị và tự quản lý bộ nhớ.

`ColorImage` gồm `width`, `height`, `vector<uint8_t>` interleaved; `GrayImage` gồm cùng kích thước và buffer row-major `y*width+x`. Bố cục/API dựa trên nhánh Harris của cùng nhóm, có thêm kiểm tra kích thước. Truyền `result.blurred` trực tiếp cho `Stage2Input` cùng `image_id`, giữ `[0,255]`; không chia cho 255 vì ngưỡng Harris đang dùng miền 8 bit.

Header `.hpp` là định nghĩa chuẩn; `.h` chuyển tiếp để giữ đường dẫn include cũ. `Data` được chèn giữa `Object` và `Input/Output`; `clear()` không `const`, đồng nhất với nhánh Harris. Khi merge các nhánh, giữ một bộ header chung, tránh định nghĩa lại kiểu ảnh. Hàm `clear()` trả cấu hình về mặc định, trả buffer ảnh về rỗng.

## Quy tắc tính toán và bằng chứng

- Grayscale: `floor(0.299R + 0.587G + 0.114B + 0.5)`, clamp `[0,255]`.
- Gaussian 2D chuẩn hóa bằng tổng trọng số, tích lũy `double`, làm tròn một lần khi kết thúc mỗi pixel. Không separable trong V0 này.
- `reflect101`: phản chiếu không lặp pixel biên; chiều dài 1 luôn ánh xạ về pixel 0. `replicate`: kẹp tọa độ vào biên.
- Không OpenMP, `std::thread`, CUDA hay SIMD viết tay. Cờ build và CPU được lưu trong báo cáo môi trường.
- Một warm-up và ít nhất năm lượt đo cho mỗi ảnh. `total_ms = grayscale_ms + kernel_ms + blur_ms` trong sai số timer; kernel chỉ tạo một lần mỗi lượt. Timing bao gồm cấp phát buffer trong từng phép xử lý, loại I/O và kiểm chứng. Đây là timing Stage 1 trên từng ảnh, không phải timing panorama toàn pipeline.
- So sánh cùng pixel đã decode với NumPy và OpenCV; Gaussian tham chiếu chạy float64 rồi làm tròn half-up. Chấp nhận `max_abs_error <= 1` mức xám; test tính tay phải khớp chính xác. Đây là ngưỡng kiểm chứng thuật toán, không phải cam kết bitwise với kernel integer tối ưu của OpenCV.
- Bộ C++ kiểm tra giá trị pixel, kernel, biên, ảnh rất nhỏ, input không đổi, ownership/clone, lỗi và giao diện Stage 2. Python kiểm tra nhiều pattern × kernel × border × format, I/O và giảm variance nhiễu có seed. ASan/UBSan/leak detection được chạy trên bộ C++; benchmark dùng release riêng.

`reports/stage1/validation.json` chứa sai số, min/max, SHA input/output và kết quả đủ 48 ảnh; `timings.csv` chứa 240 lượt đo; `environment.json` ghi CPU, compiler, cờ build, thư viện và hash source; `tests.txt` chứa test log; `parameter_sweep.csv` chứa thí nghiệm blur. Notebook tính bảng và nhận xét từ các file vừa được chương trình tạo.

Git chỉ lưu **6 PNG mẫu** tại `output/stage1/samples/`: grayscale/blur/diff của ảnh trái site 03 và site 05, bản small. Diff là sai số tuyệt đối blur C++ so với tham chiếu, giữ `[0,255]` và không phóng đại; notebook giải thích khi diff trông đen. Đủ 96 ảnh grayscale/blur được tái tạo trong thư mục `full/` đã ignore. Dataset và manifest checksum được giữ nguyên.

## Giới hạn và hướng cải thiện

Grayscale bỏ thông tin màu nên hai vật khác màu có thể trùng cường độ; công thức là xấp xỉ luma trên RGB mã hóa, không hiệu chỉnh gamma/ánh sáng. Blur giảm nhiễu nhưng làm yếu góc/chi tiết; kernel/sigma cần chọn theo dữ liệu. Preprocessing không sửa chuyển động người, họa tiết lặp, parallax hoặc thiếu overlap. Các cảnh challenging vẫn là input hợp lệ, không tự được xem là ca stitching thất bại.

Nhánh này chỉ triển khai V0. Hướng CUDA: một thread/pixel cho grayscale và blur, chia block 16×16, sau đó đo bottleneck trước khi thử separable, shared-memory tile có halo hoặc giữ buffer trên GPU giữa các stage. Gaussian 2D hiện có độ phức tạp `O(HWk²)` và cần hai output; bản separable giảm thành `O(HWk)` nhưng phải kiểm chứng sai số và quy tắc làm tròn.

## Nguồn và AI

- Yêu cầu Stage 1 do nhóm cung cấp; yêu cầu môn học trong `documents/requirements/`.
- [OpenCV color conversions](https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html): trọng số RGB → gray.
- [OpenCV image filtering](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html): Gaussian và tham chiếu lọc ảnh.
- [OpenCV border types](https://docs.opencv.org/4.x/d2/de8/group__core__array.html): quy ước biên.
- [stb upstream](https://github.com/nothings/stb), commit `2c980bb59875b0d32144a71867fbdebb2f77cd20`; hai header giữ nguyên, license đi kèm.
- Kiểu ảnh/giao diện tham khảo code cùng nhóm trên `feature/stage2-Harris`, commit `2e9aaed56f8cb3f9bee890c6ad094800364a2546`.
- OpenAI Codex hỗ trợ viết code, thiết kế/chạy test, đối chiếu, benchmark và báo cáo. Ảnh gốc do nhóm tự thu thập. Mọi timing/ảnh báo cáo sinh từ source C++ được nộp.
