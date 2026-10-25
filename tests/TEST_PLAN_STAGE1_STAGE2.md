
## 1. TỔNG QUAN VÀ MỤC TIÊU KIỂM THỬ

### 1.1. Mục tiêu (Objectives)
Tài liệu này xác định kế hoạch, phạm vi, thiết kế các hạng mục kiểm thử và quy chuẩn viết file Test Case cho 2 stage đầu tiên trong pipeline ghép ảnh song song (Parallel Image Stitching):
- **Stage 1 (Preprocessing):** Chuyển đổi ảnh xám (Grayscale ITU-R BT.601) và làm mờ Gaussian (Gaussian Blur $5 \times 5$, $\sigma = 1.0$, phản chiếu biên Reflect101).
- **Stage 2 (Keypoint Detection):** Phát hiện điểm đặc trưng góc bằng thuật toán FAST (FAST-9/FAST-12, tính FAST response score, khử cực đại địa phương NMS $3 \times 3$, chọn lọc Top-K).

### 1.2. 4 Trục kiểm tra bắt buộc (Core Testing Pillars)
Tất cả các Test Case của cả hai stage phải bao phủ đầy đủ 4 hạng mục:
1. **Kiểm tra các bước hoạt động đầy đủ:** Từng hàm chức năng thành phần, quy trình kết hợp, luồng điều phối Controller, tính liên kết dữ liệu giữa các stage và kiến trúc đa hình `Service`.
2. **Kiểm tra các tham số hoạt động oke:** Tính đơn điệu, các ngưỡng nhạy, chế độ biên, định dạng ảnh đặc biệt ($1 \times 1$, $1 \times N$, ảnh đồng nhất, ảnh rỗng).
3. **Kiểm tra các hàm time đều đo được:** Mọi hàm đo thời gian thành phần và tổng phải đo được giá trị dương, hữu hạn; tính năng `resetTiming()` và tính cộng dồn lũy tiến trên tập ảnh.
4. **Kiểm tra sử dụng CLI trên stage đó:** Cú pháp lệnh thực thi, các cờ tham số (`--single`, `--batch`, `--all`, đường dẫn tùy chọn), mã thoát (exit code) và kiểm tra file kết quả xuất ra đĩa.

```
## 2. HỆ THỐNG KIỂM THỬ & ĐỐI TƯỢNG ĐÁNH GIÁ (SYSTEM UNDER TEST)

[ColorImage] ---> (Stage1Input) 
                       |
             [V0PreprocessingController]
             ├── V0_grayscale()              -> Đo thời gian: grayscale_time_ms
             ├── V0_blur()                   -> Đo thời gian: blur_time_ms
             ├── V0_grayscaleThenBlur()      -> Quy trình chuẩn
             └── V0_blurThenGrayscale()      -> Quy trình đối chứng
                       |
                 (Stage1Output)
                       |
               [Handoff Pipeline]
                       |
                 (Stage2Input)
                       |
              [V0FASTController]
             ├── Bước 1: filter_candidates() -> Đo thời gian: candidate_filter_time_ms
             ├── Bước 2: test_circle()       -> Đo thời gian: circle_test_time_ms
             ├── Bước 3: compute_scores()    -> Đo thời gian: score_calculation_time_ms
             ├── Bước 4: non_max_suppression()-> Đo thời gian: nms_time_ms
             ├── Bước 5: select_top_k()      -> Đo thời gian: topk_selection_time_ms
             └── V0_keypoint_detection_FAST()-> Đo thời gian: algorithm & stage total
                       |
                 (Stage2Output) ------------> [Lưu CSV & Visualization]
```
### 2.1. Mã nguồn liên quan
- **Stage 1:**
  - Header: `src/include/V0-preprocessing.hpp`
  - Source: `src/1-preprocessing/V0-data.cpp`, `V0-grayscale.cpp`, `V0-bluring.cpp`, `V0-preprocessing-controller.cpp`
  - Executable CLI: `demo_stage1.exe` (mã nguồn tại `tests/demo_stage1.cpp`)
- **Stage 2:**
  - Header: `src/include/V0-FAST.hpp`
  - Source: `src/2-keypoint-detection/V0-data.cpp`, `V0-FAST-algorithm.cpp`, `V0-FAST-controller.cpp`
  - Executable CLI: `demo_stage2.exe` (mã nguồn tại `tests/demo_stage2.cpp`)


## 3. THIẾT KẾ CHI TIẾT CÁC HẠNG MỤC CẦN TEST

### 3.1. Thiết kế kiểm thử cho STAGE 1 (Preprocessing)

| Hạng mục | Nội dung cần kiểm thử cụ thể | Tiêu chuẩn đánh giá (Pass Criteria) |
| :--- | :--- | :--- |
| **1. Các bước hoạt động đầy đủ** | - Bước chuyển đổi xám `V0_grayscale`: chuyển đổi RGB 3 kênh thành Gray 1 kênh.<br>- Bước làm mờ Gaussian `V0_blur`: áp dụng ma trận $5 \times 5$ trên ảnh xám.<br>- Quy trình chuẩn `V0_grayscaleThenBlur`: chuyển xám rồi làm mờ.<br>- Quy trình đối chứng `V0_blurThenGrayscale`: làm mờ ảnh màu rồi chuyển xám.<br>- Data Container: `Stage1Input` và `Stage1Output` hỗ trợ `clone()`, `clear()`, `getType()`, `printInfo()`, `save()`.<br>- Service Polymorphism: `controller.execute(const Input*)` trả về con trỏ `Stage1Output*`. | - Công thức: $Y = 0.299R + 0.587G + 0.114B$ (làm tròn số nguyên, kẹp $[0, 255]$).<br>- Ảnh phẳng đồng nhất sau khi làm mờ không bị đổi giá trị.<br>- Quy trình chuẩn nhanh hơn quy trình đối chứng $\ge 2.0\times$.<br>- Clone tạo ra vùng nhớ độc lập (deep copy).<br>- Truyền `nullptr` trả về `nullptr`, không crash. |
| **2. Các tham số hoạt động oke** | - Kích thước ảnh đặc biệt: $1 \times 1$, dải $1 \times N$, $N \times 1$, kích thước lẻ ($23 \times 17$).<br>- Ảnh kích thước lớn: $3840 \times 2160$ (4K UHD trong dataset).<br>- Biên phản chiếu: `Reflect101` không làm tràn biên khi truy cập lân cận bán kính 2.<br>- Ảnh đồng nhất: toàn đen (0), toàn trắng (255), xám (128).<br>- Ảnh rỗng: `ColorImage` rỗng khi đưa vào không gây crash/lỗi bộ nhớ. | - Mọi ảnh đầu ra có cùng kích thước $(W, H)$ với ảnh đầu vào.<br>- Không có lỗi segmentation fault hoặc buffer overflow.<br>- Ảnh rỗng trả về output rỗng an toàn. |
| **3. Các hàm đo thời gian** | - `getGrayscaleTime()`: đo thời gian chuyển xám.<br>- `getBlurTime()`: đo thời gian lọc Gaussian.<br>- `getTotalTime()`: tổng thời gian của controller.<br>- `getExecutionTime()`: kế thừa từ `Service`.<br>- `resetTiming()`: đặt lại toàn bộ bộ đếm.<br>- Cơ chế cộng dồn (Accumulation) khi xử lý nhiều ảnh. | - Mọi giá trị đo trên ảnh thực tế $> 0.0\text{ ms}$, hữu hạn.<br>- Đảm bảo đẳng thức: $T_{\text{total}} = T_{\text{gray}} + T_{\text{blur}}$.<br>- Sau `resetTiming()`, mọi giá trị đều bằng $0.0\text{ ms}$.<br>- Khi chạy liên tiếp $N$ ảnh mà không reset, thời gian phải tăng dần. |
| **4. Sử dụng CLI trên Stage 1** | - Chạy CLI chế độ 1 ảnh: `demo_stage1.exe --single <path>`.<br>- Chạy CLI chế độ thư mục: `demo_stage1.exe --batch <dir>`.<br>- Chạy CLI toàn bộ dataset: `demo_stage1.exe --all`.<br>- Chạy CLI với đường dẫn file không tồn tại. | - Tạo đúng file ảnh kết quả tại `output/stage1/demo_single/`.<br>- In bảng thống kê chi tiết từng ảnh và bảng tổng kết FPS.<br>- File không tồn tại: in thông báo lỗi `[ERROR] Khong tim thay file...`, thoát an toàn. |


### 3.2. Thiết kế kiểm thử cho STAGE 2 (Keypoint Detection - FAST)

| Hạng mục | Nội dung cần kiểm thử cụ thể | Tiêu chuẩn đánh giá (Pass Criteria) |
| :--- | :--- | :--- |
| **1. Các bước hoạt động đầy đủ** | - Bước 1: `V0_keypoint_detection_FAST_filter_candidates` kiểm tra nhanh 4 cực 1, 5, 9, 13.<br>- Bước 2: `V0_keypoint_detection_FAST_test_circle` kiểm tra đường tròn 16 pixel Bresenham bán kính 3.<br>- Bước 3: `V0_keypoint_detection_FAST_compute_scores` tính FAST response score.<br>- Bước 4: `V0_keypoint_detection_FAST_non_max_suppression` khử cực đại lân cận $3 \times 3$.<br>- Bước 5: `V0_keypoint_detection_FAST_select_top_k` sắp xếp và giữ lại Top-K.<br>- Luồng tích hợp `V0_keypoint_detection_FAST(Stage2Input)`.<br>- Handoff từ Stage 1: `Stage2Input(Stage1Output)` nạp trực tiếp kết quả làm mờ.<br>- Data Container & Service Polymorphism: `clone()`, `clear()`, `execute()`. | - Bước 1 loại bỏ nhanh các pixel không phải góc.<br>- Bước 2 xác nhận cung liên tục $\ge N$ điểm chênh lệch $> \text{threshold}$.<br>- Bước 3: Keypoints có điểm `response > 0.0f` và hữu hạn.<br>- Bước 4: Không có 2 keypoints nào quá gần nhau trong bán kính NMS vi phạm cực đại địa phương.<br>- Bước 5: Danh sách sắp xếp giảm dần theo response.<br>- Dữ liệu chuyển giao từ Stage 1 sang Stage 2 liền mạch, bảo toàn `imageId`. |
| **2. Các tham số hoạt động oke** | - Tham số `threshold`: khảo sát tính đơn điệu tại các ngưỡng 10, 20, 50, 80.<br>- Tham số `consecutive_pixels`: FAST-9 ($N=9$) vs FAST-12 ($N=12$).<br>- Tham số `use_nms`: Bật vs Tắt NMS.<br>- Tham số `nms_radius`: Bán kính 1 ($3 \times 3$), bán kính 2 ($5 \times 5$).<br>- Tham số `max_keypoints`: Giới hạn Top-K ($K = 100, 500, 1000, -1$).<br>- Trường hợp biên: Ảnh phẳng hoàn toàn (đồng nhất), ảnh rỗng. | - Tính đơn điệu: Ngưỡng tăng thì số lượng keypoint giảm hoặc giữ nguyên.<br>- FAST-12 khắt khe hơn nên số điểm $\le$ FAST-9.<br>- Tắt NMS số lượng điểm $\ge$ bật NMS (nhiều điểm cụm).<br>- Số keypoint trả về luôn $\le \text{max\_keypoints}$ (khi $K > 0$).<br>- Ảnh phẳng đồng nhất trả về đúng 0 keypoint, không crash. |
| **3. Các hàm đo thời gian** | - Đo thời gian chi tiết từng bước con:<br>  + `getCandidateFilterTime()` (Bước 1)<br>  + `getCircleTestTime()` (Bước 2)<br>  + `getScoreCalculationTime()` (Bước 3)<br>  + `getNmsTime()` (Bước 4)<br>  + `getTopKSelectionTime()` (Bước 5)<br>- `getAlgorithmTime()`: tổng thời gian 5 bước thuật toán.<br>- `getStageTotalTime()`: tổng thời gian Stage 2.<br>- `resetTiming()` và kiểm tra cộng dồn qua nhiều lượt. | - Các bước được thực thi đều đo được thời gian $> 0.0\text{ ms}$.<br>- Đảm bảo đẳng thức: $T_{\text{stage}} \ge T_{\text{algo}} \approx \sum_{i=1}^5 T_i$.<br>- `resetTiming()` đưa tất cả bộ đếm về $0.0\text{ ms}$.<br>- Thời gian cộng dồn tăng đều khi xử lý liên tiếp nhiều ảnh. |
| **4. Sử dụng CLI trên Stage 2** | - Chạy CLI mặc định: `demo_stage2.exe`.<br>- Chạy CLI truyền ảnh tùy chọn: `demo_stage2.exe <image_path>`.<br>- Kiểm tra file kết quả xuất ra: `output/stage2/demo/fast_keypoints.csv` và `fast_keypoints_vis.jpg`.<br>- Chạy với ảnh không tồn tại. | - CLI tự nhận ảnh mặc định nếu không truyền tham số.<br>- Xuất đầy đủ file CSV (chứa cột `x, y, response, size, angle`) và ảnh vẽ keypoint đỏ.<br>- File CSV và ảnh visualization có kích thước $> 0$ bytes.<br>- File không tồn tại: báo lỗi `[ERROR] Khong the doc anh...`, trả exit code 1. |


## 4. MA TRẬN TEST CASES DỰ KIẾN (TEST MATRIX)

Dưới đây là danh sách đầy đủ **31 Test Cases** cần được các bạn trong nhóm hiện thực thành từng file `.md` riêng biệt trong thư mục `tests/test-cases/`:

### 4.1. Danh mục Test Case cho STAGE 1 (Preprocessing)

| Mã TC | Tên kiểm thử | Hạng mục | Độ ưu tiên | File cần tạo |
| :--- | :--- | :--- | :---: | :--- |
| **TC-Stage1-01** | Kiểm tra chuyển đổi ảnh xám độc lập (`V0_grayscale`) theo chuẩn ITU-R BT.601 | Bước đầy đủ | P1 | `tests/test-cases/TC-Stage1-01.md` |
| **TC-Stage1-02** | Kiểm tra làm mờ Gaussian độc lập trên ảnh xám (`V0_blur`) | Bước đầy đủ | P1 | `tests/test-cases/TC-Stage1-02.md` |
| **TC-Stage1-03** | Kiểm tra quy trình chuẩn Grayscale -> Blur (`V0_grayscaleThenBlur`) | Bước đầy đủ | P1 | `tests/test-cases/TC-Stage1-03.md` |
| **TC-Stage1-04** | Kiểm tra quy trình đối chứng Blur màu -> Grayscale (`V0_blurThenGrayscale`) & So sánh hiệu năng | Bước đầy đủ | P2 | `tests/test-cases/TC-Stage1-04.md` |
| **TC-Stage1-05** | Kiểm tra tính toàn vẹn Data Container (`Stage1Input`, `Stage1Output`: clone, clear, getType, save) | Bước đầy đủ | P1 | `tests/test-cases/TC-Stage1-05.md` |
| **TC-Stage1-06** | Kiểm tra thực thi đa hình qua Service Interface (`V0PreprocessingController::execute`) | Bước đầy đủ | P2 | `tests/test-cases/TC-Stage1-06.md` |
| **TC-Stage1-07** | Kiểm tra xử lý kích thước ảnh biên và đặc biệt ($1\times 1$, dải $1\times N$, $N\times 1$, lẻ $23\times 17$) | Tham số | P2 | `tests/test-cases/TC-Stage1-07.md` |
| **TC-Stage1-08** | Kiểm tra cơ chế phản chiếu biên `Reflect101` khi lọc Gaussian $5\times 5$ | Tham số | P1 | `tests/test-cases/TC-Stage1-08.md` |
| **TC-Stage1-09** | Kiểm tra xử lý trường hợp ảnh đầu vào rỗng (Empty Image) và ảnh phẳng đồng nhất | Tham số | P2 | `tests/test-cases/TC-Stage1-09.md` |
| **TC-Stage1-10** | Kiểm tra khả năng xử lý ảnh độ phân giải lớn 4K ($3840 \times 2160$) | Tham số | P2 | `tests/test-cases/TC-Stage1-10.md` |
| **TC-Stage1-11** | Kiểm tra các hàm đo thời gian độc lập (`getGrayscaleTime`, `getBlurTime`, `getTotalTime`) | Đo thời gian | P1 | `tests/test-cases/TC-Stage1-11.md` |
| **TC-Stage1-12** | Kiểm tra tính năng reset thời gian (`resetTiming`) và cộng dồn thời gian lũy tiến | Đo thời gian | P1 | `tests/test-cases/TC-Stage1-12.md` |
| **TC-Stage1-13** | Kiểm tra CLI `demo_stage1` chế độ chạy 1 ảnh (`--single <image_path>`) | CLI | P1 | `tests/test-cases/TC-Stage1-13.md` |
| **TC-Stage1-14** | Kiểm tra CLI `demo_stage1` chế độ chạy batch thư mục (`--batch`) và toàn bộ dataset (`--all`) | CLI | P1 | `tests/test-cases/TC-Stage1-14.md` |


### 4.2. Danh mục Test Case cho STAGE 2 (Keypoint Detection - FAST)

| Mã TC | Tên kiểm thử | Hạng mục | Độ ưu tiên | File cần tạo |
| :--- | :--- | :--- | :---: | :--- |
| **TC-Stage2-01** | Kiểm tra Bước 1: Lọc ứng viên nhanh qua 4 điểm cực 1, 5, 9, 13 (`filter_candidates`) | Bước đầy đủ | P1 | `tests/test-cases/TC-Stage2-01.md` |
| **TC-Stage2-02** | Kiểm tra Bước 2: Kiểm tra toàn bộ đường tròn 16 điểm Bresenham (`test_circle`) | Bước đầy đủ | P1 | `tests/test-cases/TC-Stage2-02.md` |
| **TC-Stage2-03** | Kiểm tra Bước 3: Tính điểm số góc FAST response score (`compute_scores`) | Bước đầy đủ | P1 | `tests/test-cases/TC-Stage2-03.md` |
| **TC-Stage2-04** | Kiểm tra Bước 4: Khử cực đại địa phương NMS $3\times 3$ (`non_max_suppression`) | Bước đầy đủ | P1 | `tests/test-cases/TC-Stage2-04.md` |
| **TC-Stage2-05** | Kiểm tra Bước 5: Sắp xếp và chọn lọc Top-K keypoints có response cao nhất (`select_top_k`) | Bước đầy đủ | P1 | `tests/test-cases/TC-Stage2-05.md` |
| **TC-Stage2-06** | Kiểm tra luồng tích hợp toàn bộ Stage 2 (`V0_keypoint_detection_FAST`) | Bước đầy đủ | P1 | `tests/test-cases/TC-Stage2-06.md` |
| **TC-Stage2-07** | Kiểm tra luồng liên kết Pipeline: Handoff dữ liệu từ Stage 1 sang Stage 2 | Bước đầy đủ | P1 | `tests/test-cases/TC-Stage2-07.md` |
| **TC-Stage2-08** | Kiểm tra tính toàn vẹn Data Container và thực thi đa hình Service (`Stage2Input`, `Stage2Output`) | Bước đầy đủ | P2 | `tests/test-cases/TC-Stage2-08.md` |
| **TC-Stage2-09** | Kiểm tra tham số ngưỡng sáng `threshold` (tính đơn điệu: tăng threshold làm giảm số keypoint) | Tham số | P1 | `tests/test-cases/TC-Stage2-09.md` |
| **TC-Stage2-10** | Kiểm tra tham số số pixel liên tiếp `consecutive_pixels` (so sánh FAST-9 vs FAST-12) | Tham số | P1 | `tests/test-cases/TC-Stage2-10.md` |
| **TC-Stage2-11** | Kiểm tra tham số bật/tắt NMS (`use_nms`) và bán kính lân cận (`nms_radius`) | Tham số | P1 | `tests/test-cases/TC-Stage2-11.md` |
| **TC-Stage2-12** | Kiểm tra tham số giới hạn số lượng điểm đặc trưng `max_keypoints` (Top-K) | Tham số | P1 | `tests/test-cases/TC-Stage2-12.md` |
| **TC-Stage2-13** | Kiểm tra xử lý trường hợp biên: ảnh phẳng đồng nhất (không có góc) và ảnh rỗng | Tham số | P2 | `tests/test-cases/TC-Stage2-13.md` |
| **TC-Stage2-14** | Kiểm tra các hàm đo thời gian chi tiết 5 bước thuật toán FAST (`FASTTiming` getters) | Đo thời gian | P1 | `tests/test-cases/TC-Stage2-14.md` |
| **TC-Stage2-15** | Kiểm tra tính năng `resetTiming` và cộng dồn thời gian lũy tiến của Stage 2 | Đo thời gian | P1 | `tests/test-cases/TC-Stage2-15.md` |
| **TC-Stage2-16** | Kiểm tra lưu và xuất dữ liệu keypoints ra file CSV và ảnh visualization | CLI / Output | P1 | `tests/test-cases/TC-Stage2-16.md` |
| **TC-Stage2-17** | Kiểm tra CLI `demo_stage2` chạy mặc định, chạy với ảnh tùy chọn và xử lý lỗi | CLI | P1 | `tests/test-cases/TC-Stage2-17.md` |


## 5. MẪU QUY CHUẨN ĐỊNH DẠNG FILE TEST CASE (.MD)

> **LƯU Ý QUAN TRỌNG  VIẾT TEST CASE:**  
> Mọi file Test Case khi tạo trong thư mục `tests/test-cases/` phải tuân thủ nghiêm ngặt định dạng mẫu dưới đây, đặt tên file theo chuẩn: `TC-<Stage>-<ID>.md` (ví dụ: `TC-Stage1-01.md`, `TC-Stage2-05.md`).

```markdown
# Test Case: [Mã TC] - [Tên kiểm thử]

- **Mã kiểm thử:** TC-StageX-YY
- **Stage:** Stage 1 (Preprocessing) / Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** [Các bước hoạt động / Tham số / Đo thời gian / CLI]
- **Người thực hiện:** [Họ và tên thành viên được phân công]
- **Ngày kiểm thử:** [YYYY-MM-DD]
- **Trạng thái:** [ ] Chưa thực hiện | [ ] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
[Mô tả chi tiết mục đích kiểm thử của test case này. Nêu rõ phương thức, hàm, hoặc chức năng nào đang được đánh giá. Nêu rõ điều kiện tiên quyết (Prerequisites), dữ liệu đầu vào cần chuẩn bị.]

---

## 2. Các bước thực hiện (Execution Steps)
1. [Bước 1: Chuẩn bị dữ liệu / khởi tạo đối tượng controller / cấu hình tham số...]
2. [Bước 2: Lệnh gọi hàm hoặc dòng lệnh CLI cần thực thi...]
3. [Bước 3: Thu thập kết quả đầu ra, đọc dữ liệu, hoặc kiểm tra file sinh ra...]
4. [Bước 4: Truy vấn các chỉ số phụ trợ (nếu có, ví dụ getter timing)...]

---

## 3. Kết quả mong đợi (Expect)
- [Điều kiện 1: Kết quả trả về của hàm hoặc mã thoát exit code của CLI...]
- [Điều kiện 2: Tính đúng đắn của dữ liệu: kích thước ảnh, tọa độ góc, điểm số response...]
- [Điều kiện 3: Giá trị thời gian đo được (dương, hữu hạn, khớp công thức)...]
- [Điều kiện 4: File kết quả được ghi nhận đầy đủ trên ổ đĩa...]

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** [Điền PASS hoặc FAIL sau khi bạn chạy test]
- **Log đầu ra / Quan sát:**
  ```text
  [Copy log terminal, thông báo stdout/stderr, hoặc giá trị assert thực tế vào đây]
  ```
- **File kết quả sinh ra (nếu có):** [Đường dẫn file đã kiểm tra, ví dụ: output/.../vis.jpg]
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** [Nếu có lỗi hoặc điều bất thường, ghi chú chi tiết tại đây]
```


## 7. QUY TRÌNH THỰC HIỆN VÀ NGHIỆM THU (WORKFLOW & ACCEPTANCE)

Các thành viên thực hiện theo 4 bước chuẩn hóa sau:

```mermaid
flowchart LR
    A["1. Đọc Test Plan & Nhận Task"] --> B["2. Tạo file TC-StageX-YY.md trong tests/test-cases/"]
    B --> C["3. Thực thi kiểm thử (Code/CLI/Test Suite)"]
    C --> D["4. Cập nhật mục Result & Trình Review"]
```

### Bước 1: Tiếp nhận và hiểu rõ yêu cầu
- Đọc kỹ tài liệu này (`tests/TEST_PLAN_STAGE1_STAGE2.md`) để nắm rõ hành vi mong đợi của từng hàm trong `src/include/V0-preprocessing.hpp` và `src/include/V0-FAST.hpp`.

### Bước 2: Tạo file Test Case
- Tạo file `.md` trong thư mục `tests/test-cases/` với tên đúng quy chuẩn: `TC-<Stage>-<ID>.md`.
- Copy template mẫu ở Mục 5 và điền đầy đủ:
  - **Mô tả:** Nêu rõ mục đích, hàm kiểm thử.
  - **Các bước thực hiện:** Viết từng bước rõ ràng để người khác có thể tái hiện được.
  - **Expect:** Ghi rõ tiêu chuẩn định lượng (giá trị mức xám, số keypoint $\le K$, thời gian $> 0$, file tồn tại).
  - **Result:** Để sẵn form chờ điền.

### Bước 3: Thực thi kiểm tra (Execution)
- Bạn có thể kiểm tra thông qua:
  1. **Lệnh CLI trực tiếp:** Chạy `./build/demo_stage1.exe` hoặc `./build/demo_stage2.exe`.
  2. **Viết test nhỏ / unit assertion:** Kiểm tra các hàm logic nội bộ hoặc các trường hợp biên.
  3. **Kiểm tra trực quan (Visual Inspection):** Mở ảnh xám, ảnh mờ tại `output/stage1/` hoặc ảnh keypoint tại `output/stage2/` để đánh giá chất lượng.

### Bước 4: Nghiệm thu và cập nhật kết quả
- Điền trạng thái `[PASS]` hoặc `[FAIL]` vào mục 4 của từng file `.md`.
- Ghi lại log terminal hoặc giá trị thực tế đo được vào khối ````text ... ````.
- Bật Issue trên repo nếu có bug, gán tên người phụ trách stage đó vào để ngta sửa kèm bằng chứng hoặc gì đó cho ngta dễ hình dung lỗi 


## 6. Người phụ trách từng stage
- Hùng: Stage 1
- Ngọc: Stage 2,4
- Thành: Stage 3,5
- Trung: Stage 6