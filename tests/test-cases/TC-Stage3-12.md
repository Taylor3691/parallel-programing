# Test Case: TC-Stage3-12 - Kiểm tra tính năng resetTiming và cộng dồn thời gian lũy tiến qua nhiều ảnh

- **Mã kiểm thử:** TC-Stage3-12
- **Stage:** Stage 3 (BRIEF Description)
- **Hạng mục kiểm tra:** Đo thời gian
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra cơ chế cộng dồn thời gian lũy tiến khi gọi controller liên tiếp trên nhiều ảnh (phục vụ benchmark), và hàm resetTiming() đưa toàn bộ các bộ đếm thời gian về chính xác 0.0 ms.

---

## 2. Các bước thực hiện (Execution Steps)
1. Gọi resetTiming() và kiểm tra getStageTotalTime() == 0.0 ms.
2. Thực thi lần 1 trên ảnh A, ghi nhận T1 = getStageTotalTime().
3. Thực thi lần 2 trên ảnh B (không gọi reset), ghi nhận T2 = getStageTotalTime().
4. Kiểm tra T2 >= T1 (tính cộng dồn lũy tiến).
5. Gọi resetTiming() và kiểm tra getStageTotalTime() quay về 0.0 ms.

---

## 3. Kết quả mong đợi (Expect)
- Ban đầu và sau khi reset, thời gian bằng 0.0 ms.
- Thời gian cộng dồn lũy tiến chính xác sau mỗi lần thực thi.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage3-12: test_stage3_timing_reset_and_cumulative... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
