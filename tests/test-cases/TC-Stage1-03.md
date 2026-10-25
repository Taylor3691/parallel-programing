# Test Case: TC-Stage1-03 - Kiểm tra quy trình chuẩn Grayscale -> Blur (`V0_grayscaleThenBlur`)

- **Mã kiểm thử:** TC-Stage1-03
- **Stage:** Stage 1 (Preprocessing)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra hàm điều phối quy trình chuẩn `V0PreprocessingController::V0_grayscaleThenBlur(const Stage1Input&)` (chuyển ảnh màu sang ảnh xám trước rồi áp dụng lọc Gaussian $5 \times 5$). Đảm bảo kết quả đầu ra trùng khớp 100% từng pixel so với việc gọi rời rạc hai bước `V0_grayscale` và `V0_blur`.

---

## 2. Các bước thực hiện (Execution Steps)
1. Nạp ảnh thực từ dataset `data/processed/small/standard/site_03_pair_01_left_1280x720.jpg` vào `Stage1Input`.
2. Thực thi rời rạc: `stepGray = controller.V0_grayscale(input)` và `stepBlur = controller.V0_blur(stepGray)`.
3. Thực thi tích hợp: `combined = controller.V0_grayscaleThenBlur(input)`.
4. So sánh kích thước, `imageId` và toàn bộ $1280 \times 720 = 921,600$ pixel giữa `stepBlur` và `combined`.

---

## 3. Kết quả mong đợi (Expect)
- Kích thước ảnh đầu ra là $1280 \times 720$, `channels == 1`, bảo toàn `imageId`.
- Toàn bộ $921,600$ pixel của `combined` trùng khớp tuyệt đối ($100\%$) với `stepBlur`.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage1-03: test_v0_grayscale_then_blur... [PASS]
  [4] Chay ham quy trinh chuan V0_grayscaleThenBlur (Gray -> Blur)...
      + Thoi gian Grayscale: 4.938 ms
      + Thoi gian Blur:      49.473 ms
      + Tong thoi gian chay: 54.411 ms
  ```
- **File kết quả sinh ra (nếu có):** `output/stage1/demo_single/single_demo_blur.jpg`
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Quy trình kết hợp hoạt động đồng nhất tuyệt đối với các bước thành phần.
