# Test Case: TC-Stage3-14 - Kiểm tra thực thi toàn diện qua bộ test tự động test_stage3.exe

- **Mã kiểm thử:** TC-Stage3-14
- **Stage:** Stage 3 (BRIEF Description)
- **Hạng mục kiểm tra:** CLI / Test Suite
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra thực thi toàn bộ test suite Stage 3 qua executable test_stage3 biên dịch từ tests/stage3/test_stage3.cpp. Đảm bảo toàn bộ 14 test cases đều vượt qua (100% PASS) với exit code = 0.

---

## 2. Các bước thực hiện (Execution Steps)
1. Biên dịch target test_stage3 bằng CMake.
2. Chạy ./build/test_stage3 từ dòng lệnh.
3. Kiểm tra stdout log và mã thoát (exit code) của chương trình.

---

## 3. Kết quả mong đợi (Expect)
- Mã thoát exit code = 0.
- Terminal in ra 'Summary: 14/14 tests passed.'.
- Không có assert failure nào xảy ra.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage3-14: test_photometric_invariance... [PASS]
Summary: 14/14 tests passed.
```
- **File kết quả sinh ra (nếu có):** build/test_stage3
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
