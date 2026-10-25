# Test Case: TC-Stage1-05 - Kiểm tra tính toàn vẹn Data Container (`Stage1Input`, `Stage1Output`: clone, clear, getType, save)

- **Mã kiểm thử:** TC-Stage1-05
- **Stage:** Stage 1 (Preprocessing)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra các phương thức quản lý vòng đời và đóng gói dữ liệu của hai lớp container `Stage1Input` (kế thừa `Input`) và `Stage1Output` (kế thừa `Output`), bao gồm: `getType()`, `printInfo()`, `clone()` (sao chép sâu vùng nhớ độc lập), `clear()` và `save()`.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo `Stage1Input` với ảnh màu $16 \times 12$ và `Stage1Output` với ảnh xám $16 \times 12$.
2. Kiểm tra chuỗi trả về của `getType()` và `printInfo()`.
3. Gọi `clone()` để tạo bản sao động, thay đổi dữ liệu ảnh trên bản sao và xác nhận bản gốc hoàn toàn không bị ảnh hưởng (deep copy).
4. Gọi `clear()` trên bản sao và xác nhận `empty() == true`, `getImageId() == ""`.
5. Gọi `save()` xuất ảnh ra `output/stage1/test_suite/tc05_input.png` và `tc05_output.png`, kiểm tra file tồn tại và kích thước $> 0$ bytes.

---

## 3. Kết quả mong đợi (Expect)
- `getType()` trả về đúng `"Stage1Input"` và `"Stage1Output"`.
- `clone()` tạo vùng nhớ độc lập hoàn toàn với đối tượng gốc.
- `clear()` giải phóng dữ liệu pixel và xóa `imageId`.
- `save()` ghi thành công file ảnh hợp lệ xuống đĩa.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage1-05: test_stage1_data_containers... [PASS]
    + Stage1Input::getType() = "Stage1Input", clone() deep copy verified, clear() verified
    + Stage1Output::getType() = "Stage1Output", clone() deep copy verified, clear() verified
    + Saved files verified (> 0 bytes)
  ```
- **File kết quả sinh ra (nếu có):** `output/stage1/test_suite/tc05_input.png`, `output/stage1/test_suite/tc05_output.png`
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
