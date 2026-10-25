# Test Case: TC-Stage4-04 - Kiểm tra kiểm định tỉ lệ khoảng cách của Lowe (Lowe's Ratio Test)

- **Mã kiểm thử:** TC-Stage4-04
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra hàm V0__matching_pass_ratio_test thực hiện kiểm định tỉ lệ khoảng cách của David Lowe: d_best <= ratio_threshold * d_second_best (mặc định ratio = 0.75). Loại bỏ các cặp điểm mơ hồ khi khoảng cách tới 2 láng giềng quá gần nhau.

---

## 2. Các bước thực hiện (Execution Steps)
1. Thiết lập MatchingConfig với ratio_threshold = 0.75f.
2. Trường hợp 1: best = 30, second = 50 (tỉ lệ 0.60 <= 0.75) -> kiểm tra kết quả.
3. Trường hợp 2: best = 40, second = 50 (tỉ lệ 0.80 > 0.75) -> kiểm tra kết quả.
4. Trường hợp 3: best = 30, second = 30 (tỉ lệ 1.00 > 0.75) -> kiểm tra kết quả.

---

## 3. Kết quả mong đợi (Expect)
- Trường hợp 1 (0.60) trả về true (pass).
- Trường hợp 2 (0.80) trả về false (fail ratio).
- Trường hợp 3 (1.00) trả về false (loại bỏ cặp mơ hồ).

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage4-04: test_lowe_ratio_test... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
