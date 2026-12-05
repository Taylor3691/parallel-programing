# Kế hoạch triển khai Stage 3 - BRIEF Description

## 1. Mục tiêu

Xây dựng Stage 3 của pipeline ghép panorama, nhận ảnh grayscale/blur từ Stage 1 và danh sách keypoint từ Stage 2 để tạo binary descriptor bằng thuật toán BRIEF.

Mục tiêu của phiên bản đầu tiên:

- Triển khai V0 tuần tự trên CPU.
- Tạo descriptor có kích thước cố định 256 bit cho mỗi keypoint hợp lệ.
- Giữ mapping giữa keypoint và descriptor để Stage 4 có thể matching.
- Bảo đảm kết quả deterministic và có thể so sánh giữa các phiên bản.
- Chuẩn bị API để sau này triển khai V1 CUDA.

## 2. Quy ước thuật toán

BRIEF dùng phép kiểm tra:

```text
bit_i = 1 nếu I(p_i) < I(q_i)
bit_i = 0 nếu I(p_i) >= I(q_i)
```

### 2.1. Các bước thực hiện thuật toán BRIEF

#### Bước 1 - Chuẩn bị ảnh và keypoint

- Nhận ảnh grayscale/blur từ Stage 1 và danh sách keypoint từ Stage 2.
- Kiểm tra ảnh có một kênh, kích thước dương và buffer pixel hợp lệ.
- Kiểm tra `x`, `y`, `scale` và `angle` của từng keypoint là số hữu hạn.
- Không thay đổi hệ tọa độ hoặc kích thước ảnh trước khi tạo descriptor.

**Input:** `Stage3Input`.

**Output:** ảnh và danh sách keypoint hợp lệ để xử lý.

#### Bước 2 - Tạo pattern BRIEF cố định

- Tạo 256 cặp điểm kiểm tra `(p_i, q_i)` trong patch quanh tâm `(0, 0)`.
- Dùng `pattern_seed` cố định để pattern có thể tái lập.
- Giới hạn offset của mỗi điểm trong bán kính `patch_radius`.
- Sinh pattern một lần cho toàn bộ ảnh, không sinh lại cho từng keypoint.

**Input:** `BriefConfig`.

**Output:** `BriefPattern` gồm 256 `BriefTestPair`.

#### Bước 3 - Chuyển offset về vị trí quanh keypoint

Với mỗi keypoint và mỗi cặp điểm, chuyển offset tương đối thành tọa độ ảnh:

```text
x_sample = x_keypoint + dx
y_sample = y_keypoint + dy
```

Nếu bật `use_keypoint_angle`, xoay offset quanh tâm keypoint trước khi cộng tọa độ:

```text
dx_rotated = cos(angle) * dx - sin(angle) * dy
dy_rotated = sin(angle) * dx + cos(angle) * dy
```

Trong V0, tọa độ sau biến đổi được làm tròn theo cùng một quy tắc cho mọi keypoint.

**Input:** keypoint và một `BriefTestPair`.

**Output:** hai tọa độ sample trong ảnh.

#### Bước 4 - Kiểm tra vùng biên

- Kiểm tra cả hai sample của toàn bộ 256 cặp điểm.
- Với `BorderMode::Reject`, bỏ keypoint nếu bất kỳ sample nào nằm ngoài ảnh.
- Tăng `skipped_border_keypoints` khi keypoint bị loại.
- Không tạo descriptor một phần cho keypoint không hợp lệ.

**Input:** tọa độ sample và kích thước ảnh.

**Output:** keypoint hợp lệ hoặc trạng thái bị loại.

#### Bước 5 - Lấy cường độ pixel

- Đọc cường độ tại hai sample `p_i` và `q_i` trên ảnh grayscale/blur.
- V0 dùng pixel gần nhất để xác định vị trí đọc.
- Không truy cập pixel ngoài phạm vi ảnh.
- Nếu sau này dùng bilinear interpolation, phải áp dụng cùng quy tắc cho cả hai sample và ghi rõ trong config/report.

**Input:** ảnh và hai tọa độ sample hợp lệ.

**Output:** hai giá trị cường độ `I(p_i)` và `I(q_i)`.

#### Bước 6 - Thực hiện phép so sánh nhị phân

- So sánh `I(p_i)` với `I(q_i)`.
- Ghi bit `1` nếu `I(p_i) < I(q_i)`.
- Ghi bit `0` nếu `I(p_i) >= I(q_i)`, bao gồm trường hợp hai giá trị bằng nhau.
- Lặp lại cho toàn bộ 256 cặp điểm.

**Input:** hai giá trị cường độ của từng cặp.

**Output:** 256 bit descriptor tạm thời.

#### Bước 7 - Đóng gói descriptor

- Đặt bit thứ `i` vào `words[i / 32]` tại vị trí `i % 32`.
- Khởi tạo toàn bộ 8 word bằng `0` trước khi ghi bit.
- Giữ nguyên thứ tự của pattern để Stage 4 có thể tính Hamming distance.

**Input:** kết quả của 256 phép so sánh.

**Output:** `BriefDescriptor` gồm 8 word `uint32_t`.

#### Bước 8 - Gắn descriptor với keypoint

- Tạo một `DescribedKeypoint` từ keypoint gốc và descriptor vừa tạo.
- Giữ lại `response`, `scale`, `angle` và thứ tự keypoint đầu vào.
- Thêm kết quả vào `Stage3Output::descriptors`.

**Input:** keypoint hợp lệ và `BriefDescriptor`.

**Output:** một phần tử output có thể truyền sang Stage 4.

#### Bước 9 - Kiểm tra và ghi kết quả

- Kiểm tra số word bằng 8 và số bit bằng 256.
- Kiểm tra không có dữ liệu descriptor ngoài layout đã quy định.
- Ghi số keypoint đầu vào, số keypoint bị loại và số descriptor đầu ra.
- Ghi timing của sinh pattern, kiểm tra border, tạo descriptor và tổng thời gian.
- Serialize output cùng `image_id`, tọa độ keypoint, descriptor và phiên bản V0.

Quy ước baseline:

| Thành phần | Quy ước |
|---|---|
| Số bit | 256 |
| Số word lưu trữ | 8 word `uint32_t` |
| Patch mặc định | Bán kính 15, kích thước 31 x 31 |
| Pattern | Sinh một lần từ seed cố định |
| Keypoint gần biên | Loại nếu sample nằm ngoài ảnh |
| Hai pixel bằng nhau | Ghi bit `0` |
| Pixel sample | Pixel gần nhất trong V0 |
| Orientation | V0 có thể tắt; bản mở rộng xoay pattern theo `angle` |
| Bit layout | Bit thứ `i` nằm tại `words[i / 32]` và vị trí `i % 32` |

Pattern phải giống nhau giữa ảnh trái/phải, giữa các lần chạy và giữa V0/V1.

**Trước mắt V0** chỉ cần cài đặt cấu hình không xoay.

## 3. Thiết kế dữ liệu

### 3.1. Input

```cpp
class Stage3Input: public Input {
public:
    GrayImage image;
    std::vector<Keypoint> keypoints;
    std::string image_id;

    std::string getType() const override;
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() const override;
};
```

`Stage3Input` là object dữ liệu đầu vào của service Stage 3 và bắt buộc kế thừa `Input`. Các hàm virtual phải được implement theo contract của `Object`:

- `getType()` trả về tên ổn định, ví dụ `"Stage3Input"`.
- `printInfo()` trả về thông tin ngắn gồm `image_id`, kích thước ảnh và số keypoint.
- `clone()` tạo bản sao độc lập của input bằng `new Stage3Input(*this)`.
- `clear()` xóa dữ liệu ảnh, keypoint và `image_id` theo quy ước quản lý object của project.

`Keypoint` được lấy từ Stage 2 và tối thiểu gồm:

```cpp
struct Keypoint {
    float x;
    float y;
    float response;
    float scale;
    float angle;
};
```

### 3.2. Cấu hình

```cpp
struct BriefConfig {
    int descriptor_bits = 256;
    int patch_radius = 15;
    bool use_keypoint_angle = false;
    std::uint32_t pattern_seed = 0x42524945u;
    BorderMode border_mode = BorderMode::Reject;
};
```

### 3.3. Pattern và descriptor

```cpp
struct BriefPoint {
    int x;
    int y;
};

struct BriefTestPair {
    BriefPoint first;
    BriefPoint second;
};

struct BriefPattern {
    std::vector<BriefTestPair> tests;
};

struct BriefSample {
    int x;
    int y;
};

struct BriefSamplePair {
    BriefSample first;
    BriefSample second;
};

struct BriefDescriptor {
    std::array<std::uint32_t, 8> words;
};
```

### 3.4. Output

```cpp
struct DescribedKeypoint {
    Keypoint keypoint;
    BriefDescriptor descriptor;
};

struct Stage3Timing {
    double pattern_ms;
    double border_check_ms;
    double descriptor_ms;
    double total_ms;
};

class Stage3Output final : public Output {
public:
    std::vector<DescribedKeypoint> descriptors;
    Stage3Timing timing;
    std::size_t skipped_border_keypoints;

    std::string getType() const override;
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() const override;
};
```

`Stage3Output` là output chuẩn của Stage 3 và bắt buộc kế thừa `Output`. `clone()` phải sao chép đầy đủ descriptor, timing và số keypoint bị loại. `clear()` dùng để giải phóng dữ liệu output khi object được service quản lý qua `Object*` hoặc `Output*`.

`Stage3Output` là kiểu thay thế cho result struct trong toàn bộ API public. `BriefPattern`, `BriefDescriptor` và các kiểu phụ trợ không cần kế thừa `Input`/`Output` vì chúng là dữ liệu trung gian được truyền bằng value/reference bên trong thuật toán.

## 4. Thiết kế class và hàm

### 4.1. Các hàm helper của BRIEF

Các helper được khai báo trong `V0-BRIEF.hpp` và được định nghĩa sau trong `V0-BRIEF-algothirm.cpp`. Mỗi hàm phụ trách một bước nhỏ của thuật toán:

```cpp
BriefPattern V0__description_generate_pattern(const BriefConfig& config);

BriefSamplePair V0__description_transform_test_pair(
    const Keypoint& keypoint,
    const BriefTestPair& test,
    const BriefConfig& config
);

bool V0__is_description_inside_image(
    const GrayImage& image,
    const BriefSample& sample
);

bool V0__is_description_inside_patch(
    const GrayImage& image,
    const Keypoint& keypoint,
    const BriefPattern& pattern,
    const BriefConfig& config
);

std::uint8_t V0__description_sample_pixel(
    const GrayImage& image,
    const BriefSample& sample
);

bool V0__description_compare_samples(
    const GrayImage& image,
    const BriefSamplePair& samples
);

void V0__description_set_descriptor_bit(
    BriefDescriptor& descriptor,
    std::size_t bit_index,
    bool value
);

BriefDescriptor V0__description_compute_descriptor(
    const GrayImage& image,
    const Keypoint& keypoint,
    const BriefPattern& pattern,
    const BriefConfig& config
);

bool V0__description_describe_keypoint(
    const Stage3Input& input,
    const Keypoint& keypoint,
    const BriefPattern& pattern,
    const BriefConfig& config,
    DescribedKeypoint& output
);
```

### 4.2. Controller của Stage 3

`V0BriefController` là class lớn nhất của stage và kế thừa `Service`. Controller không thực hiện trực tiếp phép so sánh pixel; nó kiểm tra input/config, gọi các helper BRIEF, quản lý output và đo thời gian.

```cpp
class V0BriefController : public Service {
public:
    explicit V0BriefController(BriefConfig config = {});

    Output* execute(const Input* input) const override;
    std::string getName() const override;
    double getExecutionTime() const override;

private:
    BriefConfig config_;
    double execution_time_ms_ = 0.0;

    void validateConfig() const;
    void validateInput(const Stage3Input& input) const;
    void appendDescriptor(
        Stage3Output& output,
        const DescribedKeypoint& described_keypoint
    ) const;

    Stage3Output V0__description_BRIEF(
        const Stage3Input& input,
        const BriefConfig& config
    );
};
```

### 4.3. Hàm entry point

```cpp
Stage3Output V0__description_BRIEF(
    const Stage3Input& input,
    const BriefConfig& config
);
```

Hàm này nhận một `Stage3Input`, sinh pattern và xử lý toàn bộ keypoint. Các bước chi tiết được ủy quyền cho helper trong section 4.1. `V0BriefController::execute` là adapter để gọi stage thông qua interface `Service` và trả về `Output*`.

### 4.4. Trách nhiệm từng hàm

| Hàm | Trách nhiệm |
|---|---|
| `V0__description_generate_pattern` | Sinh pattern deterministic gồm 256 cặp điểm |
| `V0__description_transform_test_pair` | Chuyển offset thành tọa độ sample quanh keypoint |
| `V0__is_description_inside_image` | Kiểm tra một sample có nằm trong ảnh |
| `V0__is_description_inside_patch` | Kiểm tra toàn bộ sample của một keypoint |
| `V0__description_sample_pixel` | Đọc giá trị grayscale tại sample |
| `V0__description_compare_samples` | So sánh hai pixel và tạo một bit |
| `V0__description_set_descriptor_bit` | Ghi bit vào đúng word trong descriptor |
| `V0__description_compute_descriptor` | Lặp 256 cặp điểm để tạo descriptor một keypoint |
| `V0__description_describe_keypoint` | Kiểm tra và tạo output cho một keypoint |
| `V0__description_BRIEF` | Điều phối toàn bộ danh sách keypoint |
| `validateConfig` | Kiểm tra descriptor bits, patch radius và border mode |
| `validateInput` | Kiểm tra ảnh và danh sách keypoint đầu vào |
| `appendDescriptor` | Thêm keypoint đã mô tả vào `Stage3Output` |
| `execute` | Chuyển `Input*` thành `Stage3Input` và trả `Output*` |

## 5. Luồng xử lý dự kiến

1. Nhận `Stage3Input` và `BriefConfig`.
2. Kiểm tra ảnh có một kênh, kích thước hợp lệ và buffer đủ lớn.
3. Kiểm tra keypoint có tọa độ hữu hạn và nằm trong ảnh.
4. Kiểm tra `descriptor_bits == 256`, `patch_radius > 0` và seed hợp lệ.
5. Sinh pattern một lần trước khi xử lý keypoint.
6. Với mỗi keypoint, kiểm tra vùng patch và các sample sau khi xoay nếu bật orientation.
7. Bỏ qua keypoint không đủ border và tăng `skipped_border_keypoints`.
8. Đọc cường độ tại từng cặp điểm.
9. So sánh hai cường độ và set bit tương ứng.
10. Gắn descriptor với keypoint gốc.
11. Ghi timing và trả `Stage3Output`.
12. Serialize output thành CSV, JSON hoặc binary kèm metadata.

## 6. Rủi ro và hướng xử lý

| Rủi ro | Hướng xử lý |
|---|---|
| Keypoint gần biên | Loại bằng `BorderMode::Reject` trong baseline |
| BRIEF nhạy với xoay | Dùng `angle` khi Stage 2 cung cấp đáng tin cậy |
| Pattern khác nhau giữa lần chạy | Dùng seed cố định và sinh pattern một lần |
| Sai thứ tự bit | Viết test kiểm tra từng bit và cố định layout |
| Ảnh blur quá mạnh | Ghi nhận trong benchmark, không tự thay đổi tham số giữa version |
| Descriptor không tương thích Stage 4 | Dùng trực tiếp 8 word `uint32_t` và thống nhất Hamming distance |
| Khác biệt CPU/CUDA | So sánh bit-by-bit với cùng pattern, rounding và border policy |

## 7. Sản phẩm cần nộp
- Hoàn thiện tất cả các hàm
- file báo cáo trình bày lý thuyết mô tả stage 3 bao gồm các nội dung sau
  - Mô tả chức năng chính của stage 3
  - Input, Output và thuật toán lựa chọn
  - Trình bày các bước của thuật toán (ngắn gọn)
  - Trình bày các bước thuật toán với 1 ví dụ.
