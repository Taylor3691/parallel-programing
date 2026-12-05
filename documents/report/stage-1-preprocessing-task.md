# Yêu cầu thực hiện Stage 1 - Image Preprocessing

## 1. Phạm vi Stage 1

Nhóm phải xây dựng stage tiền xử lý ảnh cho pipeline ghép ảnh panorama. Stage 1 nhận ảnh màu đầu vào và tạo ảnh grayscale đã được làm mượt để cung cấp cho Stage 2 - Keypoint Detection.

Phạm vi bắt buộc là triển khai và kiểm thử phiên bản **V0 chạy tuần tự trên CPU**. Nhóm có thể triển khai thêm phiên bản **V1 bằng CUDA** nếu đủ thời gian, nhưng V1 không được thay thế hoặc làm giảm yêu cầu của V0.

Stage 1 gồm hai chức năng chính:

1. Chuyển ảnh RGB/BGR sang ảnh grayscale.
2. Làm mượt ảnh grayscale bằng Gaussian blur.

Các bước phải được thực hiện theo cùng thứ tự cho ảnh trái và ảnh phải. Nếu dùng cách biểu diễn hoặc thứ tự kênh khác, nhóm phải ghi rõ trong report và bảo đảm kết quả được sử dụng nhất quán ở Stage 2.

---

## 2. Phần 1 - Yêu cầu lý thuyết

Nhóm phải viết phần lý thuyết về Stage 1. Nội dung phải trình bày các yêu cầu sau.

### 2.1. Mô tả bài toán

Mỗi người phải:

1. Nêu mục đích của preprocessing trong pipeline ghép ảnh panorama.
2. Mô tả vị trí của Stage 1 và mối liên hệ với Stage 2.
3. Giải thích input là ảnh màu và output là ảnh grayscale/blur.
4. Giải thích vì sao cần giảm số kênh màu trước khi phát hiện keypoint.
5. Giải thích vì sao Gaussian blur giúp giảm nhiễu trước các bước tính gradient.
6. Nêu các vấn đề có thể ảnh hưởng đến kết quả: nhiễu, biên ảnh, sai thứ tự kênh, tràn giá trị và thay đổi kiểu dữ liệu.

### 2.2. Chuyển ảnh màu sang grayscale

Nhóm phải:

1. Ghi rõ input dùng RGB hay BGR.
2. Trình bày công thức chuyển đổi được sử dụng.
3. Giải thích ý nghĩa của trọng số từng kênh màu.
4. Ghi rõ kiểu dữ liệu và miền giá trị của ảnh trước và sau khi chuyển đổi.
5. Mô tả cách xử lý ảnh đã là grayscale hoặc ảnh có số kênh không hợp lệ.

Có thể sử dụng công thức luminance phổ biến:

```text
Gray = 0.299 * R + 0.587 * G + 0.114 * B
```

Nếu nhóm sử dụng công thức hoặc thư viện khác, phải ghi rõ công thức/quy tắc tương ứng và lý do lựa chọn.

### 2.3. Gaussian blur

Nhóm phải:

1. Giải thích nguyên lý tích chập giữa ảnh và kernel Gaussian (Ngắn gọn).
2. Trình bày công thức Gaussian hai chiều:

```text
G(x, y) = 1 / (2 * pi * sigma^2)
           * exp(-(x^2 + y^2) / (2 * sigma^2))
```

3. Giải thích ý nghĩa của `kernel_size` và `sigma`.
4. Mô tả cách chuẩn hóa kernel để tổng các phần tử bằng 1.
5. Nêu cách xử lý vùng biên ảnh.
6. Nếu dùng Gaussian separable, giải thích vì sao kernel hai chiều có thể tách thành hai phép lọc một chiều.
7. Nếu triển khai V1 CUDA, nêu cách chia pixel, thread, block và vùng lân cận cần đọc.

### 2.4. Các bước thực hiện

Nhóm phải mô tả đúng thứ tự xử lý, dưới đây là thứ tự xử lý tham khảo, khi làm thì có thể thay đổi:

1. Đọc ảnh màu và kiểm tra kích thước, số kênh, kiểu dữ liệu.
2. Xác định thứ tự kênh màu và chuẩn hóa giá trị pixel.
3. Chuyển ảnh màu sang grayscale.
4. Tạo hoặc nạp Gaussian kernel.
5. Chuẩn hóa kernel.
6. Áp dụng Gaussian blur trên ảnh grayscale.
7. Xử lý vùng biên theo quy tắc đã chọn.
8. Kiểm tra kích thước, kiểu dữ liệu và miền giá trị của output.
9. Lưu ảnh grayscale, ảnh blur và thông tin timing.

Mỗi bước phải có mô tả input, phép xử lý chính và output tạo ra.

### 2.5. Ảnh và ví dụ minh họa

Phần lý thuyết phải có ít nhất ba ảnh được tạo từ kết quả chạy thật:

1. Ảnh màu input.
2. Ảnh grayscale sau khi chuyển đổi.
3. Ảnh sau Gaussian blur.

Mỗi ảnh phải có chú thích, tên input, kích thước, tham số blur và giải thích ngắn về sự thay đổi quan sát được. Không sử dụng ảnh minh họa không liên quan đến output của chương trình.

### 2.6. Kết luận lý thuyết

Nhóm phải nêu:

1. Ưu điểm và hạn chế của grayscale conversion.
2. Ưu điểm và hạn chế của Gaussian blur.
3. Ảnh hưởng của `kernel_size` và `sigma` đến chi tiết ảnh.
4. Các trường hợp blur quá mạnh hoặc quá yếu.
5. Các điểm có thể tối ưu bằng CUDA.

---

## 3. Phần 2 - Yêu cầu code

### 3.1. Input của Stage 1

Chương trình phải nhận ảnh màu từ dataset. Input phải đáp ứng:

1. Ảnh có ba kênh màu RGB hoặc BGR và thứ tự kênh phải được ghi rõ.
2. Kích thước ảnh và kiểu dữ liệu được xác định rõ.
3. Giá trị pixel được chuẩn hóa nhất quán giữa các phiên bản.
4. Có thể xử lý độc lập ảnh trái và ảnh phải của một cặp panorama.
5. Các tham số blur được truyền qua cấu hình thay vì ghi rải rác trong code.

Các tham số tối thiểu gồm `kernel_size`, `sigma`, `border_mode` và miền giá trị output.

### 3.2. Output của Stage 1

Với mỗi ảnh input, chương trình phải tạo:

1. Ảnh grayscale một kênh.
2. Ảnh grayscale sau Gaussian blur một kênh.
3. Thông tin kích thước, kiểu dữ liệu và tham số đã sử dụng.
4. Thời gian xử lý tổng và thời gian của chuyển grayscale, tạo kernel và blur.

Output phải ghi rõ tên ảnh, phiên bản chạy, kích thước ảnh, thứ tự kênh input và tham số blur.

### 3.3. Kiểu dữ liệu dự kiến

```cpp
struct Stage1Input {
    ColorImage image;
    std::string image_id;
};

struct Stage1Config {
    int kernel_size;
    float sigma;
    BorderMode border_mode;
    PixelFormat input_format;
};

struct Stage1Timing {
    double grayscale_ms;
    double kernel_ms;
    double blur_ms;
    double total_ms;
};

struct Stage1Result {
    GrayImage grayscale;
    GrayImage blurred;
    Stage1Timing timing;
};
```

Trong đó:

- `Stage1Input` chứa ảnh màu và định danh ảnh được xử lý.
- `Stage1Config` chứa tham số chuyển đổi và Gaussian blur.
- `Stage1Timing` ghi thời gian của các bước chính.
- `Stage1Result` bao gói toàn bộ output của Stage 1.
- `ColorImage`, `GrayImage`, `BorderMode` và `PixelFormat` là các kiểu dữ liệu dùng chung của project; nhóm có thể sử dụng kiểu tương đương theo thiết kế hiện tại.

Nhóm được phép điều chỉnh kiểu dữ liệu, nhưng phải giữ đầy đủ thông tin để Stage 2 sử dụng ảnh grayscale/blur.

### 3.4. Các nguyên mẫu hàm dự kiến

Chỉ yêu cầu các nguyên mẫu chắc chắn xuất hiện trong chương trình. Các hàm phụ như tạo kernel, truy cập pixel, xử lý biên hoặc lưu file có thể được nhóm tổ chức bên trong hàm thuật toán và không bắt buộc phải công bố riêng.

| Prototype | Mô tả chức năng | Input | Output trả ra |
|---|---|---|---|
| `Stage1Result V0__preprocessing_process(const Stage1Input&, const Stage1Config&)` | Hàm xử lý chính Stage 1 trên CPU; gọi chuyển grayscale và Gaussian blur. | Ảnh màu, cấu hình Stage 1. | Grayscale, ảnh blur và timing. |
| `GrayImage V0__preprocessing_convert_grayscale(const ColorImage&, const Stage1Config&)` | Chuyển ảnh màu thành ảnh grayscale. | Ảnh màu, format input. | Ảnh grayscale một kênh. |
| `GrayImage V0__preprocessing_gaussian_blur(const GrayImage&, const Stage1Config&)` | Làm mượt ảnh grayscale bằng Gaussian blur. | Ảnh grayscale, kernel size, sigma và border mode. | Ảnh grayscale sau blur. |

Tên hàm phải tuân theo mẫu `<Version>__<Tên stage>_<động từ/tên thuật toán>`. Với Stage 1, `<Tên stage>` là `preprocessing`.

```cpp
Stage1Result V0__preprocessing_process(
    const Stage1Input& input,
    const Stage1Config& config
);

GrayImage V0__preprocessing_convert_grayscale(
    const ColorImage& input,
    const Stage1Config& config
);

GrayImage V0__preprocessing_gaussian_blur(
    const GrayImage& grayscale,
    const Stage1Config& config
);
```

Nếu triển khai V1, dùng cùng quy tắc đặt tên cho phiên bản CUDA, ví dụ:

```cpp
Stage1Result V1__preprocessing_process(
    const Stage1Input& input,
    const Stage1Config& config
);
```

V1 chỉ được triển khai sau khi V0 đã chạy đúng.

### 3.5. Yêu cầu chất lượng code

Code phải đáp ứng các yêu cầu sau:

1. Không truy cập pixel ngoài phạm vi ảnh.
2. Không làm thay đổi kích thước ảnh nếu không được nêu rõ trong config.
3. Kernel Gaussian phải được chuẩn hóa trước khi tích chập.
4. Output grayscale và blur phải có miền giá trị hợp lệ.
5. Không tạo output chứa `NaN` hoặc `Inf`.
6. Kết quả có cùng kích thước và cùng quy ước kiểu dữ liệu giữa các phiên bản.
7. Tách được thời gian chuyển grayscale, tạo kernel, blur và tổng Stage 1.
8. Có kiểm tra lỗi đọc ảnh, tham số không hợp lệ và output không hợp lệ.
9. Nếu có V1, phải kiểm tra lỗi CUDA và giải phóng bộ nhớ đúng cách.

---

## 4. Phần 3 - Yêu cầu kiểm thử

Nhóm phải đưa ra phương thức kiểm thử và bằng chứng cho thấy Stage 1 chạy đúng. Không chỉ kiểm tra chương trình chạy không bị lỗi; phải kiểm tra cả giá trị pixel, kích thước, miền giá trị và chất lượng ảnh output.


### 4.1. Tiêu chí Stage 1 đạt yêu cầu

Stage 1 được xem là đạt khi:

1. Hoàn thành đầy đủ phần lý thuyết và có ảnh minh họa từ output thật.
2. V0 CPU chạy thành công trên ảnh kiểm thử và ảnh dataset.
3. Output gồm grayscale và blur đúng format, đúng kích thước và có thể sử dụng cho Stage 2.
4. Kernel Gaussian được chuẩn hóa và các giá trị output nằm trong miền hợp lệ.
5. Tất cả kiểm thử chức năng bắt buộc đều đạt.
6. Có bảng sai số với kết quả tham chiếu, timing và nhận xét các trường hợp thất bại.
7. Nếu có triển khai V1, V1 phải được kiểm chứng với V0 và có số liệu benchmark thực tế.

### 4.7. Hồ sơ cần nộp

Nhóm phải nộp và cập nhật lên repository:

1. Phần lý thuyết theo Mục 2.
2. Source code V0 và V1 nếu có.
3. File cấu hình và hướng dẫn chạy.
4. Ảnh grayscale, ảnh blur và ảnh visualization/diff.
5. Nhận xét giới hạn, lỗi và hướng cải thiện của Stage 1.
