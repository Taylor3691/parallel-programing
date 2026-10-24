# Stage 3 - Keypoint Description (BRIEF-256 CPU Baseline V0)

Tài liệu chi tiết về thiết kế, cài đặt thuật toán và hướng dẫn sử dụng Stage 3 (Binary Robust Independent Elementary Features - BRIEF) trong pipeline ghép ảnh Panorama.

---

## 1. Tổng quan & Vai trò trong Pipeline

- **Vị trí pipeline**: Nhận ảnh grayscale/blur từ **Stage 1 (Preprocessing)** và danh sách keypoint từ **Stage 2 (Keypoint Detection - Harris/DoG)**.
- **Nhiệm vụ**: Với mỗi keypoint, tạo một **vector đặc trưng nhị phân (binary descriptor)** đại diện cho vùng lân cận (patch) kích thước $31 \times 31$ ($R = 15$).
- **Đầu ra**: Cung cấp danh sách `DescribedKeypoint` (gồm tọa độ keypoint và descriptor 256 bit đóng gói thành 8 từ `uint32_t`) cho **Stage 4 (Matching)** để tính khoảng cách Hamming bằng lệnh phần cứng `__builtin_popcount` / `__popc`.

---

## 2. Nguyên lý thuật toán BRIEF-256

### 2.1. Phép thử nhị phân (Binary Intensity Test)
Cho một keypoint $K(x, y)$ và patch kích thước $S \times S$ ($S = 31$, bán kính $R = 15$). Mỗi bit $i \in [0, 255]$ trong descriptor được xác định bằng phép so sánh cường độ giữa hai điểm lấy mẫu $p_i$ và $q_i$:

$$\tau(p_i, q_i) = \begin{cases} 1 & \text{nếu } I(p_i) < I(q_i) \\ 0 & \text{nếu } I(p_i) \ge I(q_i) \end{cases}$$

Quy ước: Nếu hai pixel có cường độ bằng nhau, bit nhận giá trị `0`.

### 2.2. Hình học lấy mẫu (Sampling Pattern Geometry)
- Thuật toán sinh $N = 256$ cặp điểm $(p_i, q_i)$ với tọa độ tương đối nằm trong $[-R, R] \times [-R, R]$.
- Mô hình phân phối: Xấp xỉ phân phối chuẩn 2D $\mathcal{N}(0, \frac{1}{25}S^2)$ thông qua tổng các biến ngẫu nhiên đều (Irwin-Hall $n=4$), đảm bảo mật độ điểm tập trung cao quanh tâm keypoint và giảm dần ra biên.
- Tính xác định (Determinism): Sử dụng PRNG tuyến tính với seed cố định (`0x42524945u` - `"BRIE"`). Pattern được sinh đúng một lần duy nhất khi khởi tạo pipeline, đảm bảo tính tái lập 100% giữa ảnh trái/phải, giữa các lần chạy và giữa CPU (V0) / GPU CUDA (V1).

### 2.3. Đóng gói Descriptor (Bit Packing Layout)
256 bit được đóng gói thành một mảng 8 từ `uint32_t` (`words[0..7]`):
- Bit thứ $i$ ($0 \le i < 256$) nằm tại từ `words[i / 32]` ở vị trí bit `i % 32`:
  $$\text{words}[i / 32] \mathrel{|}= (1 \ll (i \bmod 32)) \quad (\text{khi } \tau = 1)$$
- Định dạng này cho phép tính khoảng cách Hamming cực nhanh:
  $$\text{HammingDist}(A, B) = \sum_{w=0}^{7} \text{popcount}(A.\text{words}[w] \oplus B.\text{words}[w])$$

### 2.4. Xử lý biên (Border Rejection Policy)
- Áp dụng chế độ `BriefBorderMode::Reject`: Bất kỳ keypoint nào có ít nhất một điểm lấy mẫu vượt ra ngoài biên ảnh ($x < 0$, $x \ge W$, $y < 0$, $y \ge H$) hoặc tọa độ không hợp lệ ($\text{NaN}, \infty$) đều bị loại bỏ hoàn toàn.
- Số lượng keypoint bị loại được thống kê trong `skipped_border_keypoints`.

---

## 3. Cấu trúc Source Code

```text
src/
|-- include/
|   |-- V0-BRIEF.hpp            # Khai báo kiểu dữ liệu, helper functions và V0BriefController
|   |-- data.hpp                # Base classes: Object, Input, Output
|   |-- service.hpp             # Base class: Service (execute, getName, getExecutionTime)
|   `-- image.hpp               # Cấu trúc GrayImage contiguous buffer
|-- 2-keypoint-detection/
|   `-- stage2_types.hpp        # Cấu trúc Keypoint tiêu chuẩn
|-- 3-description/
|   |-- V0-BRIEF-algorithm.cpp  # Cài đặt PRNG, lấy mẫu, so sánh nhị phân và V0__description_BRIEF
|   |-- V0-BRIEF-controller.cpp # Cài đặt Service, Input/Output OOP methods, xuất CSV/JSON
|   |-- V0-BRIEF-config.hpp     # Khai báo đọc/ghi cấu hình INI
|   `-- V0-BRIEF-config.cpp     # Cài đặt parser cấu hình configs/stage3.ini
`-- utils/
    `-- timer.hpp               # Đo thời gian microsecond / millisecond
```

---

## 4. Cấu hình (`configs/stage3.ini`)

Stage 3 đọc cấu hình từ file INI:

```ini
[description]
descriptor_bits = 256
patch_radius = 15
use_keypoint_angle = false
seed = 1112693061 # 0x42524945u in decimal ("BRIE")
border_mode = reject
```

---

## 5. Hướng dẫn biên dịch và kiểm thử

### 5.1. Biên dịch
```bash
# Cấu hình build
cmake -B build

# Biên dịch thư viện và bộ test
cmake --build build
```

### 5.2. Chạy bộ Unit Test tự động
Dự án đi kèm bộ 14 test case tổng hợp kiểm thử toàn diện mọi khía cạnh thuật toán:
```bash
./build/test_stage3
```

Kết quả thực thi 14/14 test cases:
1. `test_pattern_generation_determinism`: Kiểm tra tính xác định tuyệt đối của pattern với cùng seed.
2. `test_pattern_bounded_offsets`: Kiểm tra offset nằm trong $[-15, 15]$ và $p \ne q$.
3. `test_bit_packing_and_retrieval`: Kiểm tra ghi/đọc bit trên ranh giới các từ 32-bit.
4. `test_uniform_image_descriptor_is_zero`: Kiểm tra ảnh đồng nhất tạo descriptor toàn 0.
5. `test_binary_comparison_rule`: Kiểm tra quy tắc so sánh nhị phân nghiêm ngặt $I(p) < I(q)$.
6. `test_border_rejection`: Kiểm tra cơ chế loại bỏ keypoint sát biên và giá trị NaN.
7. `test_photometric_invariance`: Kiểm tra tính bất biến tuyệt đối trước thay đổi độ sáng và độ tương phản đơn điệu.
8. `test_spatial_translation_invariance`: Kiểm tra tính bất biến tịnh tiến.
9. `test_steered_rotation_support`: Kiểm tra phép quay góc khi bật `use_keypoint_angle`.
10. `test_polymorphic_controller_execution`: Kiểm tra interface `Service` đa hình và dynamic casting.
11. `test_object_interface`: Kiểm tra các phương thức `clone()`, `clear()`, `printInfo()`, `getType()`.
12. `test_config_io`: Kiểm tra serialize và deserialize file cấu hình INI.
13. `test_output_export`: Kiểm tra xuất kết quả ra file JSON và CSV.
14. `test_generate_worked_example`: Sinh dữ liệu mẫu minh họa cho notebook báo cáo.

---

## 6. Định dạng xuất dữ liệu

### File JSON (`outputs/stage3_example.json`)
```json
{
  "stage": "Stage 3 - BRIEF Description",
  "version": "V0-CPU",
  "total_descriptors": 1,
  "skipped_border_keypoints": 0,
  "timing": {
    "pattern_ms": 0.037,
    "border_check_ms": 0.001,
    "descriptor_ms": 0.002,
    "total_ms": 0.041
  },
  "descriptors": [
    {
      "image_id": "worked_example_kp",
      "x": 30.0,
      "y": 30.0,
      "response": 25.0,
      "scale": 1.0,
      "angle": 0.0,
      "words": [3032438320, 1480926181, 807660029, 3501027525, 1287106306, 2705789622, 2744696260, 2028192996]
    }
  ]
}
```

### File CSV (`outputs/stage3_output.csv`)
```text
image_id,x,y,response,scale,angle,w0,w1,w2,w3,w4,w5,w6,w7
worked_example_kp,30,30,25,1,0,3032438320,1480926181,807660029,3501027525,1287106306,2705789622,2744696260,2028192996
```
