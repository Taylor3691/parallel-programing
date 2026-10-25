# Test Case: TC-Stage4-13 - Kiểm tra các hàm đo thời gian chi tiết của Stage 4 (Stage4Timing getters)

- **Mã kiểm thử:** TC-Stage4-13
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** Đo thời gian
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra các hàm getter đo thời gian thành phần của Stage 4: getValidationTime(), getHammingTime(), getSearchTime(), getFilteringTime(), và getTotalTime(). Đảm bảo thời gian tính khoảng cách Hamming (getHammingTime) được đo chính xác.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo controller, gọi resetTiming().
2. Chạy matching trên cặp ảnh có 10 descriptors mỗi bên.
3. Truy vấn getValidationTime(), getHammingTime(), getSearchTime(), getFilteringTime(), getTotalTime().

---

## 3. Kết quả mong đợi (Expect)
- Mọi hàm đo thời gian đều trả về giá trị thực dương hữu hạn (>= 0.0 ms).
- getTotalTime() >= getHammingTime() + getSearchTime() + getFilteringTime().
- getHammingTime() chiếm tỷ trọng thời gian lớn nhất.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage4-13: test_stage4_timing_breakdown... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
