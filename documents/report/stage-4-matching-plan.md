# Kế hoạch triển khai Stage 4 - Brute-force Matching với Hamming Distance

## 1. Mục tiêu

Xây dựng Stage 4 của pipeline ghép panorama, nhận descriptor BRIEF của hai ảnh từ Stage 3 và tìm các cặp keypoint tương ứng bằng brute-force matching kết hợp Hamming distance.

Mục tiêu của phiên bản đầu tiên:

- Triển khai V0 tuần tự trên CPU.
- So sánh mỗi descriptor của ảnh A với toàn bộ descriptor của ảnh B.
- Tính khoảng cách Hamming trên descriptor 256 bit.
- Chọn ứng viên tốt nhất và tốt thứ hai cho mỗi descriptor.
- Lọc match bằng ngưỡng khoảng cách và Lowe ratio test.
- Giữ chỉ số keypoint để Stage 5 có thể dùng cho homography.
- Chuẩn bị dữ liệu để tối ưu bằng CUDA ở các phiên bản sau.

## 2. Quy ước thuật toán

Với hai descriptor BRIEF `A` và `B`, mỗi descriptor gồm 8 word `uint32_t`. Khoảng cách Hamming được tính bằng số bit khác nhau:

```text
hamming(A, B) = sum(popcount(A.words[i] XOR B.words[i]))
                với i từ 0 đến 7
```

Với mỗi descriptor truy vấn `q` của ảnh A:

1. Tính khoảng cách Hamming tới toàn bộ descriptor của ảnh B.
2. Chọn ứng viên có khoảng cách nhỏ nhất `d1`.
3. Chọn ứng viên có khoảng cách nhỏ thứ hai `d2`.
4. Chấp nhận match nếu:

```text
d1 <= max_hamming_distance
và d1 < ratio_threshold * d2
```

Khi `d2 = 0`, chỉ chấp nhận nếu `d1 = 0` để tránh chia cho 0. Nếu có nhiều ứng viên cùng khoảng cách, chọn index nhỏ hơn để kết quả ổn định.

### 2.1. Các bước thực hiện thuật toán matching

#### Bước 1 - Chuẩn bị input hai ảnh

- Nhận danh sách descriptor của ảnh A và ảnh B từ Stage 3.
- Kiểm tra mỗi descriptor có đúng 8 word `uint32_t`.
- Kiểm tra chỉ số keypoint tương ứng với descriptor là hợp lệ.
- Kiểm tra `image_id` của hai input không rỗng và khác nhau nếu yêu cầu matching hai ảnh độc lập.

**Input:** `Stage4Input`.

**Output:** hai tập descriptor hợp lệ và metadata của hai ảnh.

#### Bước 2 - Khởi tạo trạng thái tìm kiếm

- Duyệt từng descriptor của ảnh A theo thứ tự input.
- Khởi tạo `best_distance` và `second_best_distance` bằng giá trị lớn nhất.
- Khởi tạo index ứng viên tốt nhất và tốt thứ hai.

**Input:** descriptor truy vấn và danh sách descriptor ảnh B.

**Output:** trạng thái tìm kiếm cho một descriptor ảnh A.

#### Bước 3 - Tính Hamming distance

- XOR từng cặp word tương ứng giữa descriptor A và descriptor B.
- Đếm số bit `1` trong từng kết quả XOR bằng `std::popcount` hoặc hàm fallback tương đương.
- Cộng kết quả của 8 word thành khoảng cách từ 0 đến 256.

**Input:** hai `BriefDescriptor`.

**Output:** một số nguyên `HammingDistance`.

#### Bước 4 - Cập nhật ứng viên tốt nhất

- Nếu khoảng cách nhỏ hơn `best_distance`, chuyển ứng viên tốt nhất hiện tại xuống vị trí thứ hai.
- Nếu khoảng cách nằm giữa best và second best, cập nhật `second_best_distance`.
- Khi khoảng cách bằng nhau, dùng index nhỏ hơn để bảo đảm thứ tự ổn định.
- Không lưu toàn bộ ma trận khoảng cách nếu V0 chỉ cần hai ứng viên tốt nhất.

**Input:** index descriptor ảnh B và khoảng cách vừa tính.

**Output:** best candidate và second-best candidate.

#### Bước 5 - Áp dụng ngưỡng khoảng cách

- Loại ứng viên tốt nhất nếu `best_distance` lớn hơn `max_hamming_distance`.
- Ngưỡng này giúp loại các cặp descriptor quá khác nhau.
- Ghi nhận số ứng viên bị loại do khoảng cách nếu cần benchmark.

**Input:** best candidate và `max_hamming_distance`.

**Output:** trạng thái đạt hoặc không đạt distance threshold.

#### Bước 6 - Áp dụng Lowe ratio test

- So sánh khoảng cách tốt nhất với khoảng cách tốt thứ hai.
- Chấp nhận nếu `best_distance < ratio_threshold * second_best_distance`.
- Nếu không có second-best candidate, loại match vì chưa đủ bằng chứng phân biệt.
- Nếu hai khoảng cách bằng nhau, loại match trong baseline.

**Input:** best distance, second-best distance và `ratio_threshold`.

**Output:** trạng thái match hợp lệ hoặc bị loại.

#### Bước 7 - Tạo match output

- Lưu index keypoint/descriptor của ảnh A.
- Lưu index keypoint/descriptor tương ứng của ảnh B.
- Lưu `distance` và `ratio` để Stage 5 và report có thể phân tích chất lượng match.
- Giữ thứ tự match theo thứ tự descriptor ảnh A hoặc sắp xếp theo distance nếu config yêu cầu.

**Input:** hai index, distance và ratio.

**Output:** một `Match` hợp lệ.

#### Bước 8 - Kiểm tra và ghi kết quả

- Kiểm tra index match không vượt số lượng descriptor tương ứng.
- Kiểm tra distance nằm trong `[0, 256]`.
- Kiểm tra không có match trùng hoặc dữ liệu `NaN`/`Inf` trong ratio.
- Ghi số candidate đã xét, số match qua distance threshold và số match cuối cùng.
- Ghi timing của Hamming, candidate search, filtering và tổng Stage 4.

**Input:** danh sách match và timing.

**Output:** `Stage4Output` có thể truyền sang Stage 5.

Quy ước baseline:

| Thành phần | Quy ước |
|---|---|
| Phương pháp tìm kiếm | Brute-force toàn bộ descriptor ảnh B |
| Descriptor | BRIEF 256 bit, 8 word `uint32_t` |
| Khoảng cách | Hamming distance trên XOR từng word |
| Match tốt nhất | Khoảng cách nhỏ nhất |
| Match tốt thứ hai | Khoảng cách nhỏ thứ hai |
| Lọc khoảng cách | `best_distance <= max_hamming_distance` |
| Lọc ratio | `best_distance < ratio_threshold * second_best_distance` |
| Tie-break | Index nhỏ hơn được ưu tiên |
| Cross-check | Tắt trong baseline, có thể bổ sung sau |
| Thứ tự output | Theo thứ tự descriptor ảnh A |

## 3. Thiết kế dữ liệu

### 3.1. Input

```cpp
class Stage4Input : public Input {
public:
    std::vector<DescribedKeypoint> descriptors_a;
    std::vector<DescribedKeypoint> descriptors_b;
    std::string image_id_a;
    std::string image_id_b;

    std::string getType() const override;
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() const override;
};
```

`Stage4Input` chứa output Stage 3 của hai ảnh. `descriptors_a[i].keypoint` và `descriptors_a[i].descriptor` phải luôn cùng thuộc một keypoint; quy tắc tương tự áp dụng cho ảnh B.

### 3.2. Cấu hình

```cpp
struct MatchingConfig {
    int max_hamming_distance = 256;
    float ratio_threshold = 0.75F;
    bool cross_check = false;
    bool sort_by_distance = false;
};
```

Ràng buộc:

- `0 <= max_hamming_distance <= 256`.
- `0.0F < ratio_threshold < 1.0F`.
- `cross_check = false` là baseline brute-force một chiều.
- Nếu bật `sort_by_distance`, thứ tự output phải được ghi rõ; mặc định giữ thứ tự descriptor ảnh A.

### 3.3. Match và timing

```cpp
struct Match {
    std::size_t index_a;
    std::size_t index_b;
    int distance;
    float ratio;
};

struct Stage4Timing {
    double validation_ms;
    double hamming_ms;
    double search_ms;
    double filtering_ms;
    double total_ms;
};
```

### 3.4. Output

```cpp
class Stage4Output : public Output {
public:
    std::vector<Match> matches;
    Stage4Timing timing;
    std::size_t query_count;
    std::size_t candidate_count;
    std::size_t rejected_count;

    std::string getType() const override;
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() const override;
};
```

`Stage4Output` phải chứa đủ index và distance để Stage 5 lấy tọa độ từ keypoint của hai ảnh. Không nên chỉ lưu tọa độ hoặc chỉ lưu distance vì sẽ mất mapping với descriptor gốc.

## 4. Thiết kế class và hàm

### 4.1. Các hàm helper matching

Các helper được khai báo trong header Stage 4 và được định nghĩa trong file algorithm. Mỗi hàm phụ trách một bước nhỏ:

```cpp
int V0__matching_hamming_distance(
    const BriefDescriptor& descriptor_a,
    const BriefDescriptor& descriptor_b
);

void V0__matching_update_best_candidates(
    std::size_t candidate_index,
    int distance,
    std::size_t& best_index,
    int& best_distance,
    std::size_t& second_best_index,
    int& second_best_distance
);

bool V0__matching_pass_distance_threshold(
    int best_distance,
    const MatchingConfig& config
);

bool V0__matching_pass_ratio_test(
    int best_distance,
    int second_best_distance,
    const MatchingConfig& config
);

Match V0__matching_create_match(
    std::size_t index_a,
    std::size_t index_b,
    int best_distance,
    int second_best_distance
);

bool V0__matching_validate_match(
    const Match& match,
    const Stage4Input& input
);
```

### 4.2. Controller của Stage 4

`V0BruteMatchingController` kế thừa `Service`, chịu trách nhiệm điều phối và đo thời gian.

```cpp
class V0BruteMatchingController : public Service {
public:
    explicit V0BruteMatchingController(MatchingConfig config = {});

    Output* execute(const Input* input) const override;
    std::string getName() const override;
    double getExecutionTime() const override;

private:
    MatchingConfig config_;
    mutable double execution_time_ms_ = 0.0;

    void validateConfig() const;
    void validateInput(const Stage4Input& input) const;
    void appendMatch(Stage4Output& output, const Match& match) const;
};
```

### 4.3. Hàm entry point

```cpp
Stage4Output V0__matching_brute_force(
    const Stage4Input& input,
    const MatchingConfig& config
);
```

Hàm entry point duyệt toàn bộ descriptor của ảnh A. Với mỗi descriptor, hàm duyệt toàn bộ descriptor ảnh B, tính Hamming distance, giữ hai candidate tốt nhất, áp dụng filter và thêm match hợp lệ vào output.

### 4.4. Trách nhiệm từng hàm

| Hàm | Trách nhiệm |
|---|---|
| `V0__matching_hamming_distance` | Tính khoảng cách Hamming của hai descriptor 256 bit |
| `V0__matching_update_best_candidates` | Cập nhật best và second-best candidate |
| `V0__matching_pass_distance_threshold` | Kiểm tra ngưỡng khoảng cách tuyệt đối |
| `V0__matching_pass_ratio_test` | Kiểm tra Lowe ratio test |
| `V0__matching_create_match` | Tạo object match từ hai index và distance |
| `V0__matching_validate_match` | Kiểm tra index, distance và ratio |
| `V0__matching_brute_force` | Điều phối matching cho toàn bộ descriptor |
| `validateConfig` | Kiểm tra các tham số matching |
| `validateInput` | Kiểm tra hai tập descriptor và image ID |
| `appendMatch` | Thêm match hợp lệ vào output |
| `execute` | Adapter từ `Input*` sang `Stage4Input` và từ output sang `Output*` |

### 4.5. Pseudo-code luồng điều phối

```text
V0__matching_brute_force(input, config)
    kiểm tra config và input

    với index_a từ 0 đến descriptors_a.size - 1:
        best_distance = INF
        second_best_distance = INF
        best_index = INVALID
        second_best_index = INVALID

        với index_b từ 0 đến descriptors_b.size - 1:
            distance = V0__matching_hamming_distance(
                descriptors_a[index_a].descriptor,
                descriptors_b[index_b].descriptor)

            V0__matching_update_best_candidates(...)

        nếu không đạt distance threshold:
            tiếp tục
        nếu không đạt ratio test:
            tiếp tục

        match = V0__matching_create_match(...)
        nếu V0__matching_validate_match(match, input):
            appendMatch(output, match)

    trả Stage4Output
```

Các file `.cpp` trước mắt chỉ khai báo hàm theo contract. Phần definition sẽ được triển khai sau khi nhóm chốt layout descriptor, ratio policy và tie-break policy.

## 5. Luồng xử lý dự kiến

1. Nhận hai `Stage3Output` và tạo `Stage4Input`.
2. Kiểm tra số lượng descriptor, image ID và layout 256 bit.
3. Kiểm tra config `max_hamming_distance` và `ratio_threshold`.
4. Duyệt từng descriptor truy vấn của ảnh A.
5. Duyệt toàn bộ descriptor ảnh B.
6. Tính Hamming distance bằng XOR + popcount.
7. Cập nhật best và second-best candidate.
8. Áp dụng distance threshold.
9. Áp dụng Lowe ratio test.
10. Tạo và kiểm tra `Match`.
11. Ghi match vào `Stage4Output`.
12. Ghi timing, thống kê candidate và số match bị loại.

## 6. Rủi ro và hướng xử lý

| Rủi ro | Hướng xử lý |
|---|---|
| Hai descriptor có cùng distance | Dùng index nhỏ hơn để tie-break ổn định |
| Không có second-best candidate | Loại match vì không tính được ratio đáng tin cậy |
| `second_best_distance = 0` | Chỉ chấp nhận khi `best_distance = 0` |
| Ratio threshold quá chặt | Ghi nhận số match giảm và cố định config giữa các version |
| Quá nhiều descriptor | V0 dùng brute-force làm baseline; V1/V3 tối ưu sau profiling |
| Sai layout 8 word | Dùng chung `BriefDescriptor` từ Stage 3 và test distance bằng 0 cho descriptor giống nhau |
| Match sai do vùng texture lặp | Dùng ratio test và phân tích challenging dataset |
| Không tương thích Stage 5 | Giữ index hai phía và distance trong `Match` |

## 7. Sản phẩm cần nộp

- File plan và phần lý thuyết brute-force matching, Hamming distance.
- Header/API của Stage 4.
- Source code V0 CPU.
- Test Hamming distance trên descriptor nhân tạo.
- Output match của các cặp ảnh mẫu.
- Bảng số descriptor, candidate, match hợp lệ và timing.
- Phân tích ảnh hưởng của `max_hamming_distance` và `ratio_threshold`.
- Nếu có V1/V3: kết quả so sánh với V0 và benchmark speedup.
