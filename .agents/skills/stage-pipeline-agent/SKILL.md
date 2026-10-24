---
name: stage-pipeline-agent
description: >-
  Quy chuẩn kiến trúc, quy tắc lập trình C++17 và workflow triển khai/kiểm thử
  cho các Stage tiếp theo (Stage 2 Keypoint Detection, Stage 3 Description, Stage 4 Matching, Stage 5 Blending).
  Kích hoạt skill này khi người dùng yêu cầu thiết kế, hiện thực, tái cấu trúc hoặc kiểm thử một stage mới trong pipeline.
---

# Hướng Dẫn Phát Triển Pipeline Stage (Stage Development Skill Agent)

Tài liệu này đóng gói toàn bộ quy chuẩn thiết kế phần mềm, quy tắc code C++17, cấu trúc thư mục, quy ước đặt tên và quy trình kiểm thử/đo thời gian chuẩn hóa đã được kiểm chứng từ **Stage 1 (Preprocessing)** để áp dụng nhất quán cho các stage tiếp theo (**Stage 2 FAST/Harris, Stage 3 Description, Stage 4 Matching, Stage 5 Blending**).

---

## 1. Kiến Trúc Cốt Lõi (Architecture Pattern)

Toàn bộ hệ thống tuân theo mô hình **Service - Controller - Data**:

```
           [Input]                     [Service]                   [Output]
              |                            |                          |
    +---------+---------+        +---------+---------+        +-------+---------+
    |    StageXInput    |        | VX...Controller   |        |   StageXOutput  |
    | - Inherits Input  | -----> | - Inherits Service| -----> | - Inherits Output|
    | - Data container  |        | - Orchestration   |        | - Data container |
    +-------------------+        +-------------------+        +-----------------+
                                           |
                                   (PreprocessingTiming)
                                   - Cộng dồn thời gian
```

### A. Quy tắc thiết kế Class Data (`StageXInput` & `StageXOutput`)
- Kế thừa trực tiếp từ `Input` hoặc `Output` (vốn kế thừa từ `Object`).
- Cần override đầy đủ các phương thức ảo của `Object`:
  - `std::string getType() const override;`
  - `std::string printInfo() const override;`
  - `Object* clone() const override;`
  - `void clear() override;`
- Cung cấp hàm `save(const std::string& filePath) const;` để lưu kết quả ra đĩa.

### B. Quy tắc thiết kế Controller (`VX<StageName>Controller`)
- Kế thừa từ `Service`.
- Override các phương thức của `Service`:
  - `Output* execute(const Input* input) const override;`
  - `std::string getName() const override;`
  - `double getExecutionTime() const override;`
- **Chỉ làm nhiệm vụ điều phối (Orchestration):** Controller KHÔNG cài đặt các hàm toán học cấp thấp hoặc vòng lặp xử lý pixel phức tạp. Controller chỉ gọi các hàm chức năng tương ứng từ các module thuật toán.
- **Quản lý thời gian:**
  - Chứa struct `mutable StageXTiming m_timing;`
  - Các hàm đo thời gian phải **cộng dồn (`+= elapsed_ms`)** mỗi khi được gọi để phục vụ đo lường trên nhiều ảnh liên tiếp.
  - Cung cấp các getter: `get<Step>Time() const`, `getTotalTime() const`, và hàm `resetTiming()`.

---

## 2. Quy Tắc Phân Tách Thư Mục & File (Separation of Concerns)

Mỗi stage gồm 4 nhóm file được phân chia rõ ràng:

```text
src/
├── include/
│   └── VX-<stagename>.hpp          # 1. FILE HEADER DUY NHẤT CHỨA PROTOTYPES
└── <X>-<stagename>/
    ├── VX-data.cpp                 # 2. TRIỂN KHAI STAGEXINPUT & STAGEXOUTPUT
    ├── VX-<algorithm_1>.cpp        # 3. TRIỂN KHAI THUẬT TOÁN 1 (kèm helper)
    ├── VX-<algorithm_2>.cpp        # 3. TRIỂN KHAI THUẬT TOÁN 2 (kèm helper)
    └── VX-<stagename>-controller.cpp # 4. CONTROLLER ĐIỀU PHỐI (không trùng helper)
```

### Chi tiết nhiệm vụ từng file:
1. **`src/include/VX-<stagename>.hpp`**:
   - **CHỈ CHỨA KHAI BÁO (PROTOTYPES)** của class, struct, và methods.
   - **TUYỆT ĐỐI KHÔNG** định nghĩa hàm (inline/body) trong header.
2. **`src/<X>-<stagename>/VX-data.cpp`**:
   - Cài đặt constructor, destructor, getter/setter, `save()`, `clone()`, `clear()` cho `StageXInput` và `StageXOutput`.
3. **`src/<X>-<stagename>/VX-<subtask>.cpp`**:
   - Cài đặt cụ thể thuật toán con (ví dụ: `V0-fast.cpp`, `V0-nms.cpp`, `V0-harris.cpp`).
   - Mọi hàm helper cấp thấp xử lý pixel/toán học phải nằm ở đây và được khai báo `static` hoặc `static inline`.
4. **`src/<X>-<stagename>/VX-<stagename>-controller.cpp`**:
   - Cài đặt lifecycle của controller, getters/setters timing, hàm `execute()`.
   - Cài đặt các pipeline kết hợp bằng cách gọi trực tiếp các hàm chức năng của controller đã được hiện thực ở các file thuật toán.
   - **KHÔNG ĐƯỢC CHỨA** các hàm helper toán học/pixel lặp lại từ các file thuật toán con.

---

## 3. Quy Chuẩn Đặt Tên Bắt Buộc (Strict Naming Conventions)

Để dễ nhận diện phiên bản (V0 sequential, V1 CUDA/OpenMP) và nguồn gốc hàm:

| Đối tượng | Quy tắc đặt tên | Ví dụ thực tế |
| :--- | :--- | :--- |
| **Hàm công khai Controller** | `VX_<tên_chức_năng>` | `V0_fast_detect()`, `V0_harris_response()`, `V0_grayscale()` |
| **Pipeline kết hợp** | `VX_<bước1>Then<bước2>` | `V0_grayscaleThenBlur()`, `V0_fastThenNMS()` |
| **Hàm Helper thuật toán** | `VX_<tên_thuật_toán>_<công_việc>` | `V0_blur_reflect101()`, `V0_blur_create_gaussian_kernel_5x5()` |
| **Struct Timing** | `<StageName>Timing` | `PreprocessingTiming`, `KeypointTiming` |
| **Biến đo thời gian** | `<tên_bước>_time_ms` | `fast_time_ms`, `nms_time_ms`, `grayscale_time_ms` |

---

## 4. Quy Tắc Code C++17 & Tối Ưu Hóa (Coding Rules)

1. **Tuyệt đối KHÔNG dùng `using namespace`:**
   - Không được viết `using namespace std;`, `using namespace cv;` ở bất kỳ đâu (cả trong `.hpp` lẫn `.cpp`).
   - Mọi kiểu dữ liệu chuẩn phải dùng tường minh: `std::vector`, `std::string`, `std::chrono`, `std::uint8_t`.
2. **Quản lý bộ nhớ:**
   - Ưu tiên truyền tham chiếu hằng: `const StageXInput& input`.
   - Kết quả trả về bằng giá trị (`StageXOutput`) tận dụng Move Semantics (RVO/NRVO của C++17).
   - Hàm `execute()` kế thừa từ `Service` trả con trỏ dynamically allocated `Output*`: caller chịu trách nhiệm quản lý (`std::unique_ptr<Output>`).
3. **Cờ biên dịch tối ưu (`CMakeLists.txt`):**
   - Luôn thiết lập `-O3` (GCC/Clang) hoặc `/O2` (MSVC) trong `CMakeLists.txt` để các vòng lặp tính toán ma trận/pixel đạt hiệu năng tối đa (nhanh gấp 10-15 lần so với `-O0` debug).
4. **Hỗ trợ Dual Backend:**
   - Sử dụng OpenCV nếu có sẵn (`#if HAVE_OPENCV`), fallback về thư viện thuần hoặc `stb_image` khi build local.

---

## 5. Quy Chuẩn Xây Dựng Demo Test & Benchmark

Mỗi stage khi hoàn thành bắt buộc phải có executable test tại `tests/demo_stage<X>.cpp` với đầy đủ 2 phần kiểm thử:

### Phần 1: Single Image Demo (Demo trên 1 ảnh mẫu)
- Đọc 1 ảnh kiểm thử tiêu chuẩn từ `data/processed/small/standard/`.
- In thông tin chi tiết: đường dẫn, độ phân giải ($W \times H$), số kênh màu.
- Chạy và đo thời gian từng hàm thành phần độc lập.
- Chạy quy trình kết hợp chuẩn và quy trình đối chứng (nếu có), so sánh hiệu năng.
- Lưu ảnh kết quả ra thư mục `output/stage<X>/demo_single/`.

### Phần 2: Batch Test (Demo trên toàn bộ ảnh dataset)
- Quét và duyệt toàn bộ ảnh trong thư mục dataset (`data/processed/small` gồm 16 ảnh hoặc toàn bộ `data/processed` gồm 48 ảnh).
- In bảng định dạng chi tiết từng ảnh:
  `STT | Tên File | Kích thước | T_Bước_1 (ms) | T_Bước_2 (ms) | Tổng (ms)`
- Lưu toàn bộ ảnh kết quả tiền xử lý/keypoint ra thư mục `output/stage<X>/demo_all/`.
- In bảng tổng kết cuối cùng:
  - Tổng số ảnh xử lý thành công.
  - Tổng thời gian từng bước (ms và giây).
  - Tổng thời gian toàn pipeline (ms và giây).
  - Thời gian trung bình trên mỗi ảnh (`ms / ảnh`).
  - Tốc độ xử lý trung bình (`FPS`).

### Notebook Jupyter Tái Hiện Kết Quả (`notebooks/VX-stage<X>.ipynb`)
Mỗi stage cần đi kèm notebook chứa các lệnh chạy shell:
```python
# 1. Cấu hình CMake
!cmake -B ..\build -S ..

# 2. Biên dịch executable demo
!cmake --build ..\build --target demo_stageX

# 3. Chạy demo trên 1 ảnh
!"..\build\demo_stageX.exe" --single data/processed/small/standard/site_03_pair_01_left_1280x720.jpg

# 4. Chạy demo trên toàn bộ ảnh
!"..\build\demo_stageX.exe" --all
```

---

## 6. Bộ Code Template Mẫu Cho Stage Tiếp Theo (Ví dụ: Stage 2)

### A. Template Header: `src/include/V0-stage2.hpp`
```cpp
#pragma once

#include "V0-preprocessing.hpp" // Kế thừa output của Stage 1
#include "service.hpp"
#include <string>
#include <vector>

// Định nghĩa cấu trúc Keypoint nếu cần
struct Keypoint {
    float x = 0.0f;
    float y = 0.0f;
    float response = 0.0f;
};

class Stage2Input : public Input {
public:
    Stage2Input();
    explicit Stage2Input(const Stage1Output& stage1Output);
    explicit Stage2Input(const GrayImage& grayImage, const std::string& imageId = "");
    ~Stage2Input() override;

    const GrayImage& getImage() const;
    void setImage(const GrayImage& image);
    const std::string& getImageId() const;
    void setImageId(const std::string& imageId);

    std::string getType() const override;
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

private:
    GrayImage m_image;
    std::string m_imageId;
};

class Stage2Output : public Output {
public:
    Stage2Output();
    explicit Stage2Output(const std::vector<Keypoint>& keypoints, const std::string& imageId = "");
    ~Stage2Output() override;

    const std::vector<Keypoint>& getKeypoints() const;
    void setKeypoints(const std::vector<Keypoint>& keypoints);
    std::size_t getKeypointCount() const;

    std::string getType() const override;
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

    bool save(const std::string& filePath) const;

private:
    std::vector<Keypoint> m_keypoints;
    std::string m_imageId;
};

struct KeypointTiming {
    double detect_time_ms = 0.0;
    double nms_time_ms = 0.0;
};

class V0KeypointController : public Service {
public:
    V0KeypointController();
    ~V0KeypointController() override;

    const KeypointTiming& getTiming() const;
    void setTiming(const KeypointTiming& timing);
    double getDetectTime() const;
    double getNmsTime() const;
    double getTotalTime() const;
    void resetTiming();

    Output* execute(const Input* input) const override;
    std::string getName() const override;
    double getExecutionTime() const override;

    // Các hàm chức năng chính của V0
    Stage2Output V0_detect(const Stage2Input& input);
    Stage2Output V0_non_max_suppression(const Stage2Output& rawCorners);
    Stage2Output V0_detectAndSuppress(const Stage2Input& input);

private:
    mutable KeypointTiming m_timing;
};
```

---

## 7. Checklist Kiểm Tra Khi Triển Khai Xong Một Stage

- [ ] Header `.hpp` chỉ chứa prototype, không có inline implementation.
- [ ] Hoàn toàn không có lệnh `using namespace` trong toàn bộ mã nguồn.
- [ ] Mọi hàm helper cấp thấp đều có tiền tố `VX_<subtask>_<action>`.
- [ ] Controller chỉ gọi các hàm chức năng, không bị lặp lại các hàm helper thuật toán.
- [ ] Thời gian thực thi được cộng dồn chính xác trong struct timing.
- [ ] Biên dịch thành công với cờ `-O3` không có warning/error.
- [ ] Executable demo test chạy tốt cả 2 chế độ: 1 ảnh và toàn bộ 48 ảnh.
- [ ] Toàn bộ ảnh kết quả được lưu đầy đủ vào thư mục `output/stage<X>/`.
- [ ] Notebook `notebooks/VX-stage<X>.ipynb` chạy trơn tru từ đầu đến cuối.

