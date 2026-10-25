# Test Case: TC-Stage1-04 - Kiểm tra quy trình đối chứng Blur màu -> Grayscale (`V0_blurThenGrayscale`) & So sánh hiệu năng

- **Mã kiểm thử:** TC-Stage1-04
- **Stage:** Stage 1 (Preprocessing)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P2
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra quy trình đối chứng `V0PreprocessingController::V0_blurThenGrayscale(const Stage1Input&)` (làm mờ Gaussian trên cả 3 kênh màu R, G, B trước rồi mới chuyển sang ảnh xám). So sánh độ tương đồng kết quả pixel (do tính chất tuyến tính của phép tích chập và tổ hợp luminance) cũng như tốc độ thực thi so với quy trình chuẩn `V0_grayscaleThenBlur`.

---

## 2. Các bước thực hiện (Execution Steps)
1. Nạp ảnh `data/processed/small/standard/site_03_pair_01_left_1280x720.jpg` ($1280 \times 720$).
2. Gọi `resetTiming()` và chạy `V0_grayscaleThenBlur(input)`, ghi nhận `timeStandard`.
3. Gọi `resetTiming()` và chạy `V0_blurThenGrayscale(input)`, ghi nhận `timeReverse`.
4. Kiểm tra độ lệch mức xám cực đại $\max |I_{\text{std}}(x,y) - I_{\text{rev}}(x,y)| \le 2$ (sai số làm tròn số nguyên trung gian) và tỉ lệ tăng tốc $\text{Speedup} = T_{\text{rev}} / T_{\text{std}}$.

---

## 3. Kết quả mong đợi (Expect)
- Hai ảnh đầu ra có cùng kích thước $1280 \times 720$, sai lệch mức xám tối đa không quá $1-2$ mức xám do làm tròn `uint8_t`.
- Quy trình chuẩn `V0_grayscaleThenBlur` chỉ tính tích chập 1 kênh nên nhanh hơn đáng kể so với `V0_blurThenGrayscale` (tích chập 3 kênh).

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage1-04: test_v0_blur_then_grayscale_and_speedup... [PASS]
  [4] Chay ham quy trinh chuan V0_grayscaleThenBlur (Gray -> Blur)...
      + Thoi gian Grayscale: 4.938 ms
      + Thoi gian Blur:      49.473 ms
      + Tong thoi gian chay: 54.411 ms
  [5] Chay ham quy trinh doi chieu V0_blurThenGrayscale (Blur 3 kenh mau -> Gray)...
      + Thoi gian Blur 3 kenh mau: 91.487 ms
      + Thoi gian Grayscale:       5.152 ms
      + Tong thoi gian chay:       96.639 ms
  [NHAN XET TOC DO]:
    - Quy trinh V0_grayscaleThenBlur nhanh hon V0_blurThenGrayscale 1.78 lan (khi bien dich voi -O3 do V0_blur_apply_gaussian_color dung chung vong lap tinh chi so bien V0_blur_reflect101 cho ca 3 kenh R,G,B; neu tinh rieng tung kenh thi nhanh hon ~2.7x).
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file riêng.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Kết quả chứng minh rõ lợi thế hiệu năng của việc chuyển xám trước khi lọc Gaussian.
