# Test Case: TC-Stage4-14 - Kiểm tra tính năng resetTiming và cộng dồn thời gian lũy tiến trên nhiều cặp ảnh

- **Mã kiểm thử:** TC-Stage4-14
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** Đo thời gian
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra cơ chế cộng dồn thời gian tích lũy qua nhiều lần gọi V0_match liên tiếp (phục vụ benchmark nhiều ảnh), và hàm resetTiming() đưa toàn bộ biến thời gian về 0.0 ms.

---

## 2. Các bước thực hiện (Execution Steps)
1. Gọi resetTiming() và kiểm tra getTotalTime() == 0.0 ms.
2. Thực thi matching lần 1, ghi nhận T1 = getTotalTime().
3. Thực thi matching lần 2, ghi nhận T2 = getTotalTime().
4. Kiểm tra T2 >= T1.
5. Gọi resetTiming() và kiểm tra getTotalTime() == 0.0 ms.

---

## 3. Kết quả mong đợi (Expect)
- Ban đầu và sau reset, thời gian đo bằng 0.0 ms.
- Thời gian tích lũy tăng đều sau mỗi lần chạy.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage4-14: test_stage4_timing_reset_and_cumulative... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
