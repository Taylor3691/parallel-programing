# Test Case: TC-Stage4-01 - Kiểm tra hàm tính khoảng cách Hamming (V0__matching_hamming_distance) giữa hai descriptor

- **Mã kiểm thử:** TC-Stage4-01
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra hàm V0__matching_hamming_distance tính chính xác số bit khác nhau giữa hai BriefDescriptor 256-bit sử dụng phép XOR và __builtin_popcount trên 8 từ uint32_t.

---

## 2. Các bước thực hiện (Execution Steps)
1. Trường hợp 1: Hai descriptor giống hệt nhau (a == b) -> khoảng cách Hamming.
2. Trường hợp 2: Hai descriptor nghịch đảo bit toàn bộ (a toàn 0, c toàn 1) -> khoảng cách Hamming.
3. Trường hợp 3: Descriptor d có đúng 5 bits bật trong từ thứ nhất -> khoảng cách Hamming.

---

## 3. Kết quả mong đợi (Expect)
- Khoảng cách giữa 2 vector giống nhau = 0.
- Khoảng cách giữa 2 vector nghịch đảo toàn bộ = 256.
- Khoảng cách với vector có 5 bits = 5.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage4-01: test_hamming_distance... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
