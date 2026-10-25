# Test Case: TC-Stage1-12 - Kiểm tra tính năng reset thời gian (`resetTiming`) và cộng dồn thời gian lũy tiến

- **Mã kiểm thử:** TC-Stage1-12
- **Stage:** Stage 1 (Preprocessing)
- **Hạng mục kiểm tra:** Đo thời gian
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra cơ chế đặt lại bộ đếm thời gian (`resetTiming()`) và cơ chế cộng dồn lũy tiến (`+= elapsed_ms`) của `PreprocessingTiming` khi xử lý liên tiếp nhiều ảnh mà không gọi `resetTiming()`.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo `V0PreprocessingController`, gọi `resetTiming()` và kiểm tra các bộ đếm đều bằng `0.0`.
2. Thực thi `V0_grayscaleThenBlur` liên tiếp 3 lần trên ảnh mẫu $320 \times 240$ mà không reset, ghi nhận bộ ba thời gian $(g_1, b_1, tot_1)$, $(g_2, b_2, tot_2)$, $(g_3, b_3, tot_3)$.
3. Kiểm tra tính tăng nghiêm ngặt: $0 < g_1 < g_2 < g_3$, $0 < b_1 < b_2 < b_3$, $0 < tot_1 < tot_2 < tot_3$.
4. Gọi lại `resetTiming()` và xác nhận toàn bộ các bộ đếm trở về `0.0`.

---

## 3. Kết quả mong đợi (Expect)
- Sau `resetTiming()`, `getGrayscaleTime() == 0.0`, `getBlurTime() == 0.0`, `getTotalTime() == 0.0`.
- Qua mỗi lượt chạy liên tiếp, thời gian cộng dồn tăng đơn điệu nghiêm ngặt theo đúng thời gian thực thi của lượt mới.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage1-12: test_stage1_reset_and_cumulative_timing... [PASS]
    + Initial after resetTiming(): gray=0.000 ms, blur=0.000 ms, total=0.000 ms
    + Cumulative Run 1 -> Run 2 -> Run 3: strictly increasing (tot1 < tot2 < tot3)
    + Final after resetTiming(): gray=0.000 ms, blur=0.000 ms, total=0.000 ms
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
