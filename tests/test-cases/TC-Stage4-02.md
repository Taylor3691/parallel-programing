# Test Case: TC-Stage4-02 - Kiểm tra thuật toán tìm kiếm láng giềng gần nhất tốt nhất và tốt thứ hai

- **Mã kiểm thử:** TC-Stage4-02
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra hàm V0__matching_update_best_candidates cập nhật chính xác 2 ứng viên có khoảng cách Hamming nhỏ nhất (best và second_best) khi duyệt tuần tự danh sách ứng viên ảnh B.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo best_dist = second_best_dist = 999999.
2. Thêm ứng viên 0 với dist = 50 -> kiểm tra best = 0 (dist 50).
3. Thêm ứng viên 1 với dist = 30 -> kiểm tra new best = 1 (dist 30), second_best = 0 (dist 50).
4. Thêm ứng viên 2 với dist = 40 -> kiểm tra best = 1 (dist 30), second_best = 2 (dist 40).

---

## 3. Kết quả mong đợi (Expect)
- Ứng viên nhỏ nhất luôn là best candidate.
- Ứng viên nhỏ thứ nhì luôn là second_best candidate.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage4-02: test_update_best_candidates... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
