# Test Case: TC-Stage2-15 - Kiểm tra tính năng `resetTiming` và cộng dồn thời gian lũy tiến của Stage 2

- **Mã kiểm thử:** TC-Stage2-15
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Đo thời gian
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra phương thức `V0FASTController::resetTiming()` và tính năng tự động cộng dồn thời gian qua nhiều lượt chạy liên tiếp trên tất cả các trường của `FASTTiming`.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo `V0FASTController`, gọi `resetTiming()` và kiểm tra cả 7 getter thời gian đều bằng `0.0`.
2. Thực thi `V0_keypoint_detection_FAST` liên tiếp 3 lượt trên ảnh `1280x720` mà không gọi `resetTiming()`.
3. Đối chiếu thời gian sau mỗi lượt: $0 < T^{(1)} < T^{(2)} < T^{(3)}$.
4. Gọi `resetTiming()` lần nữa và xác nhận cả 7 trường trong `FASTTiming` đều về `0.0`.

---

## 3. Kết quả mong đợi (Expect)
- Sau `resetTiming()`, mọi bộ đếm thời gian đều bằng `0.0 ms`.
- Qua 3 lượt chạy liên tiếp không reset, thời gian từng bước và tổng thời gian tăng đơn điệu nghiêm ngặt.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-15: test_stage2_timing_reset_and_accumulation... [PASS]
    + Initial after resetTiming(): all 7 timing metrics == 0.000 ms
    + Cumulative runs 1 -> 2 -> 3: strictly increasing (algo1 < algo2 < algo3, stage1 < stage2 < stage3)
    + Final after resetTiming(): all 7 timing metrics == 0.000 ms
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
