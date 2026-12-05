# Yêu cầu thực hiện Stage 2 - Keypoint Detection

## 1. Phạm vi Stage 2

Nhóm phải xây dựng stage phát hiện các điểm đặc trưng (**keypoint detection**) trên ảnh grayscale/blur được tạo từ Stage 1. Kết quả của Stage 2 sẽ được sử dụng làm input cho Stage 3 - Description.

Phạm vi bắt buộc là triển khai và kiểm thử phiên bản **V0 chạy tuần tự trên CPU**. Nhóm có thể triển khai thêm phiên bản **V1 bằng CUDA** nếu đủ thời gian, nhưng V1 không được thay thế hoặc làm giảm yêu cầu của V0.

Nhóm có thể lựa chọn một hoặc nhiều thuật toán phát hiện keypoint. Harris Corner Detector được đề xuất làm thuật toán chính; nếu lựa chọn FAST, Shi-Tomasi hoặc thuật toán khác, nhóm phải trình bày lý do lựa chọn và bảo đảm output tương thích với Stage 3.

---

## 2. Phần 1 - Yêu cầu lý thuyết

Nhóm phải viết phần lý thuyết về Stage 2. Nội dung phải trình bày các yêu cầu sau.


### 2.1. Thuật toán được lựa chọn

Mỗi người phải:

1. Ghi rõ tên thuật toán được sử dụng trong V0.
2. Giải thích nguyên lý hoạt động của thuật toán.
3. Trình bày các tham số chính và ý nghĩa của từng tham số.
4. Giải thích lý do lựa chọn thuật toán so với các lựa chọn khác.
5. Nếu triển khai nhiều thuật toán, phải mô tả từng thuật toán và chỉ ra điểm giống/khác nhau.
6. Nếu triển khai V1 CUDA, phải nêu phần nào của thuật toán được song song hóa và vì sao phần đó phù hợp với GPU.


Việc trình bày dài hay ngắn tùy vào mỗi người, những trình bày sao cho người khác đọc vô hiểu ý tưởng và các bước thực hiện thuật toán mới là quan trọng.

Ví dụ đối với Harris, phần lý thuyết tối thiểu phải có:

```text
Ix = dI/dx
Iy = dI/dy

M = [ sum(Ix * Ix)  sum(Ix * Iy) ]
    [ sum(Ix * Iy)  sum(Iy * Iy) ]

R = det(M) - k * trace(M)^2
```

Phải giải thích ngắn gọn ý nghĩa của gradient, ma trận cấu trúc, định thức, trace, hệ số `k` và Harris response.

### 2.2. Các bước thực hiện thuật toán

Nhóm phải mô tả theo đúng thứ tự các bước xử lý, thuật toán có thể có những bước sau:

1. Đọc và kiểm tra ảnh input.
2. Tính gradient hoặc đặc trưng trung gian cần thiết.
3. Tính response/candidate theo thuật toán.
4. Lọc theo ngưỡng.
5. Thực hiện non-maximum suppression hoặc phương pháp loại điểm gần nhau tương đương.
6. Chọn tối đa số lượng keypoint được quy định.
7. Kiểm tra vùng biên và tính hợp lệ của tọa độ.
8. Lưu keypoint và tạo ảnh minh họa.

Mỗi bước phải có mô tả input, phép xử lý chính và kết quả tạo ra. Nhóm phải nêu rõ cách xử lý biên, cách xử lý các response bằng nhau và cách sắp xếp keypoint.

### 2.3. Ảnh và ví dụ minh họa

Phần lý thuyết phải có ít nhất hai ảnh minh họa được tạo từ kết quả chạy thật:

1. Ảnh input cùng gradient hoặc response trung gian.
2. Response map hoặc ảnh input có vẽ các keypoint cuối cùng.

Ảnh phải có chú thích, tên thuật toán, tên input và giải thích ngắn về hiện tượng quan sát được. Không sử dụng ảnh minh họa không liên quan đến output của chương trình.

### 2.4. Kết luận lý thuyết

Nhóm phải nêu ưu điểm, hạn chế và các trường hợp thuật toán có thể phát hiện sai. Nếu có nhiều thuật toán, phải kết luận thuật toán nào được chọn làm baseline chính và lý do.

---

## 3. Phần 2 - Yêu cầu code

### 3.1. Input của Stage 2

Chương trình phải nhận ảnh grayscale/blur từ Stage 1. Input phải đáp ứng:

1. Ảnh có một kênh grayscale.
2. Kích thước ảnh và kiểu dữ liệu được xác định rõ.
3. Giá trị pixel được chuẩn hóa nhất quán giữa các phiên bản.
4. Có thể xử lý độc lập ảnh trái và ảnh phải của một cặp panorama.
5. Các tham số detector được truyền qua cấu hình thay vì ghi rải rác trong code.

Các tham số tối thiểu gồm `response_threshold`, `nms_radius`, `max_keypoints`, `border_size` và các tham số riêng của thuật toán được chọn.

### 3.2. Output của Stage 2

Với mỗi ảnh input, chương trình phải tạo:

1. Danh sách keypoint ở dạng CSV hoặc JSON.
2. Response map hoặc bản đồ candidate phù hợp với thuật toán.
3. Ảnh visualization có vẽ keypoint lên ảnh input.
4. Thời gian xử lý tổng và thời gian của các bước chính.

Mỗi keypoint tối thiểu phải có:

| Trường | Ý nghĩa |
|---|---|
| `x` | Tọa độ theo chiều ngang |
| `y` | Tọa độ theo chiều dọc |
| `response` | Mức độ nổi bật theo thuật toán |
| `scale` | Scale của keypoint; có thể là `1.0` nếu chưa hỗ trợ multi-scale |
| `angle` | Hướng của keypoint; có thể là `0.0` nếu chưa tính ở Stage 2 |
| `image_id` | Định danh ảnh trái/phải |

Output phải ghi rõ tên thuật toán, kích thước input và phiên bản chạy.

### 3.3. Kiểu dữ liệu dự kiến

```cpp
struct Stage2Input {
    GrayImage image;
    std::string image_id;
};

struct Keypoint {
    float x;
    float y;
    float response;
    float scale;
    float angle;
};

struct Stage2Config {
    int sobel_kernel_size;
    int harris_window_size;
    float harris_k;
    float response_threshold;
    int nms_radius;
    int max_keypoints;
    int border_size;
};

struct Stage2Result {
    std::vector<Keypoint> keypoints;
    FloatImage response_map;
    ColorImage visualization;
    Stage2Timing timing;
};
```

Trong đó:

- `Stage2Input` chứa ảnh grayscale/blur và định danh ảnh được xử lý.
- `Keypoint` mô tả một điểm đặc trưng được phát hiện.
- `Stage2Config` chứa các tham số điều khiển thuật toán.
- `Stage2Result` là kiểu dữ liệu bao gói toàn bộ kết quả trả ra của Stage 2, gồm danh sách keypoint, response map, ảnh visualization và timing.
- `Stage2Timing` là kiểu dữ liệu ghi thời gian xử lý tổng và thời gian các bước chính.

`GrayImage`, `FloatImage`, `ColorImage` và `Stage2Timing` là các kiểu dữ liệu dùng chung của project; nhóm có thể sử dụng kiểu tương đương theo thiết kế hiện tại. Nhóm được phép điều chỉnh kiểu dữ liệu, nhưng phải giữ đầy đủ thông tin cần thiết cho Stage 3 và report.

### 3.4. Các nguyên mẫu hàm dự kiến

Chỉ yêu cầu các nguyên mẫu chắc chắn xuất hiện trong chương trình. Các hàm phụ như tính gradient, threshold, NMS, lưu file hoặc vẽ ảnh có thể được nhóm tổ chức bên trong hàm thuật toán và không bắt buộc phải công bố trong danh sách prototype của Stage 2.

| Prototype | Mô tả chức năng | Input | Output trả ra |
|---|---|---|---|
| `Stage2Result V0__keypoint_detection_process(const Stage2Input&, const Stage2Config&)` | Hàm xử lý chính của Stage 2 trên CPU; đọc input, gọi thuật toán được chọn, tạo output và timing. | Ảnh grayscale/blur, cấu hình Stage 2. | Danh sách keypoint, response map, visualization và timing. |
| `Stage2Result V0__keypoint_detection_<TenThuatToan>(const Stage2Input&, const Stage2Config&)` | Chạy một thuật toán keypoint cụ thể trong phiên bản V0 CPU. | Ảnh input và tham số của thuật toán. | Keypoint và các output trung gian cần thiết. |

Tên hàm phải thể hiện rõ phiên bản và thuật toán, ví dụ:

```cpp
Stage2Result V0__keypoint_detection_process(
    const Stage2Input& input,
    const Stage2Config& config
);

Stage2Result V0__keypoint_detection_Harris(
    const Stage2Input& input,
    const Stage2Config& config
);

Stage2Result V0__keypoint_detection_FAST(
    const Stage2Input& input,
    const Stage2Config& config
);
```

Tên hàm phải tuân theo mẫu `<Version>__<Tên stage>_<động từ/tên thuật toán>`. Với Stage 2, `<Tên stage>` là `keypoint_detection`; ví dụ `V0__keypoint_detection_process` là hàm xử lý stage và `V0__keypoint_detection_Harris` là hàm chạy thuật toán Harris. Chỉ khai báo hàm cho các thuật toán nhóm thực sự triển khai.

Nếu triển khai V1, dùng cùng quy tắc đặt tên cho thuật toán CUDA:

```cpp
Stage2Result V1__keypoint_detection_Harris(
    const Stage2Input& input,
    const Stage2Config& config
);
```

V1 chỉ áp dụng cho thuật toán được chọn làm baseline chính và chỉ được triển khai sau khi V0 đã chạy đúng.

### 3.5. Yêu cầu chất lượng code

Code phải đáp ứng các yêu cầu sau:

1. Không truy cập pixel ngoài phạm vi ảnh.
2. Không tạo keypoint có tọa độ ngoài ảnh, `NaN` hoặc `Inf`.
3. Không trả về quá `max_keypoints`.
4. Kết quả có thứ tự ổn định để có thể so sánh giữa các lần chạy.
5. Tách được thời gian của các bước chính.
6. Có kiểm tra lỗi đọc ảnh, tham số không hợp lệ và output không hợp lệ.
7. Nếu có V1, phải kiểm tra lỗi CUDA và giải phóng bộ nhớ đúng cách.

---

## 4. Phần 3 - Yêu cầu kiểm thử

Nhóm phải đưa ra phương thức kiểm thử và bằng chứng cho thấy Stage 2 chạy đúng. Không chỉ kiểm tra chương trình chạy không bị lỗi; phải kiểm tra cả tính hợp lệ và chất lượng của keypoint.


### 4.1. Tiêu chí Stage 2 đạt yêu cầu

Stage 2 được xem là đạt khi:

1. Hoàn thành đầy đủ phần lý thuyết và có ảnh minh họa từ output thật.
2. V0 CPU chạy thành công trên ảnh nhân tạo và ảnh dataset.
3. Output đúng format, đủ trường dữ liệu và có thể sử dụng cho Stage 3.
4. Tất cả kiểm thử chức năng bắt buộc đều đạt.
5. Có bảng kết quả kiểm thử, timing và nhận xét các trường hợp thất bại.
6. Nếu có triển khai V1, V1 phải được kiểm chứng với V0 và có số liệu benchmark thực tế.

### 4.1. Những file cần nộp

Nhóm phải nộp + up repository:

1. Phần lý thuyết theo Mục 2.
2. Source code V0 và V1 nếu có.
3. File cấu hình và hướng dẫn chạy.
4. Danh sách keypoint, response map và ảnh visualization.
5. Nhận xét giới hạn, lỗi và hướng cải thiện của Stage 2.