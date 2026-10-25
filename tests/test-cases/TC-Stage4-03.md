# Test Case: TC-Stage4-03 - Kiểm tra bộ lọc khoảng cách tối đa max_hamming_distance

- **Mã kiểm thử:** TC-Stage4-03
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra hàm V0__matching_pass_distance_threshold loại bỏ các cặp điểm có khoảng cách Hamming vượt quá ngưỡng max_hamming_distance (mặc định 64 hoặc 256).

---

## 2. Các bước thực hiện (Execution Steps)
1. Thiết lập MatchingConfig với max_hamming_distance = 64.
2. Kiểm tra với dist = 0, dist = 64, dist = 65, dist = 128.

---

## 3. Kết quả mong đợi (Expect)
- dist = 0 và dist = 64 trả về true (thỏa mãn).
- dist = 65 và dist = 128 trả về false (bị loại bỏ).

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage4-03: test_max_hamming_distance_threshold... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
