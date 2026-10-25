# Test Case: TC-Stage1-11 - Kiểm tra các hàm đo thời gian độc lập (`getGrayscaleTime`, `getBlurTime`, `getTotalTime`)

- **Mã kiểm thử:** TC-Stage1-11
- **Stage:** Stage 1 (Preprocessing)
- **Hạng mục kiểm tra:** Đo thời gian
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra hệ thống đo đạc thời gian bằng `std::chrono::high_resolution_clock` trong `V0PreprocessingController`, bao gồm các phương thức truy vấn `getGrayscaleTime()`, `getBlurTime()`, `getTotalTime()`, `getExecutionTime()` và `getTiming()`.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo `V0PreprocessingController`, gọi `resetTiming()`.
2. Chạy `V0_grayscaleThenBlur` trên ảnh thực `site_03_pair_01_left_1280x720.jpg`.
3. Truy vấn `tGray = getGrayscaleTime()`, `tBlur = getBlurTime()`, `tTotal = getTotalTime()`, `tExec = getExecutionTime()`.
4. Kiểm tra tính dương, hữu hạn (`std::isfinite`) và đẳng thức $T_{\text{total}} = T_{\text{gray}} + T_{\text{blur}} = T_{\text{exec}}$.

---

## 3. Kết quả mong đợi (Expect)
- Cả `tGray`, `tBlur`, `tTotal`, `tExec` đều $> 0.0\text{ ms}$ và hữu hạn.
- Đẳng thức $|T_{\text{total}} - (T_{\text{gray}} + T_{\text{blur}})| < 10^{-9}$ và $|T_{\text{exec}} - T_{\text{total}}| < 10^{-9}$ luôn thỏa mãn.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage1-11: test_stage1_timing_getters... [PASS]
    + getGrayscaleTime(): 4.938 ms (> 0, finite)
    + getBlurTime():      49.473 ms (> 0, finite)
    + getTotalTime():     54.411 ms (== Grayscale + Blur)
    + getExecutionTime(): 54.411 ms (== getTotalTime())
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
