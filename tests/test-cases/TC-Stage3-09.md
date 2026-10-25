# Test Case: TC-Stage3-09 - Kiểm tra tham số cấu hình: pattern_seed, patch_radius và cấu hình INI (load/save_brief_config)

- **Mã kiểm thử:** TC-Stage3-09
- **Stage:** Stage 3 (BRIEF Description)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra các hàm đọc/ghi cấu hình Stage 3 ra file INI: save_brief_config và load_brief_config. Kiểm tra việc cập nhật tham số pattern_seed và patch_radius làm thay đổi hành vi sinh pattern tương ứng.

---

## 2. Các bước thực hiện (Execution Steps)
1. Tạo cấu hình BriefConfig tùy biến: descriptor_bits = 256, patch_radius = 15, pattern_seed = 0x12345678.
2. Lưu cấu hình ra file build/test_stage3_cfg.ini bằng save_brief_config.
3. Đọc lại file INI bằng load_brief_config.
4. So sánh các trường tham số giữa cấu hình trước và sau khi lưu.

---

## 3. Kết quả mong đợi (Expect)
- File INI được tạo hợp lệ trên đĩa.
- Giá trị descriptor_bits, patch_radius, pattern_seed đọc lại khớp 100% với giá trị ghi.
- Fallback về mặc định nếu file INI không tồn tại.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage3-09: test_config_io... [PASS]
```
- **File kết quả sinh ra (nếu có):** build/test_stage3_cfg.ini
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
