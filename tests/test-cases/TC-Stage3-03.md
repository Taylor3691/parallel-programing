# Test Case: TC-Stage3-03 - Kiểm tra so sánh cường độ sáng pixel và hàm gán/đọc bit (getBit, setBit)

- **Mã kiểm thử:** TC-Stage3-03
- **Stage:** Stage 3 (BRIEF Description)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra quy tắc so sánh nhị phân chuẩn BRIEF: tau(p, q) = 1 nếu I(p) < I(q), ngược lại tau(p, q) = 0 nếu I(p) >= I(q). Kiểm tra tính toàn vẹn của phương thức getBit() và setBit() trên cấu trúc BriefDescriptor 256-bit đóng gói trong 8 từ uint32_t.

---

## 2. Các bước thực hiện (Execution Steps)
1. Tạo ảnh nhỏ với hai điểm p và q có cường độ xác định: I(p) = 40, I(q) = 80 (I(p) < I(q)) -> kiểm tra trả về 1.
2. Đổi cường độ I(p) = 100, I(q) = 50 (I(p) > I(q)) -> kiểm tra trả về 0.
3. Đổi cường độ I(p) = 70, I(q) = 70 (I(p) == I(q)) -> kiểm tra trả về 0.
4. Khởi tạo BriefDescriptor rỗng, gọi setBit(idx, true) tại các vị trí bit 0, 31, 32, 63, 255 và kiểm tra getBit().

---

## 3. Kết quả mong đợi (Expect)
- I(p) < I(q) trả về bit 1; I(p) >= I(q) trả về bit 0.
- setBit / getBit hoạt động chính xác trên toàn bộ phạm vi 256 bits (8 từ uint32_t).

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage3-03: test_binary_comparison_rule... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
