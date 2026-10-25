# Test Case: TC-Stage1-06 - Kiểm tra thực thi đa hình qua Service Interface (`V0PreprocessingController::execute`)

- **Mã kiểm thử:** TC-Stage1-06
- **Stage:** Stage 1 (Preprocessing)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P2
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra tính đa hình hướng đối tượng của `V0PreprocessingController` thông qua con trỏ lớp cơ sở `Service*`. Đảm bảo `execute(const Input*)` vận hành đúng quy trình chuẩn khi truyền `Stage1Input*`, và trả về `nullptr` an toàn khi truyền `nullptr` hoặc con trỏ `Input*` không tương thích.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo `V0PreprocessingController controller` và gán vào con trỏ `Service* service = &controller`.
2. Kiểm tra `service->getName() == "V0PreprocessingController"`.
3. Gọi `service->execute(nullptr)` và `service->execute(&dummyInput)` (với lớp `DummyInput` kế thừa `Input`).
4. Gọi `service->execute(&stage1Input)` với ảnh màu hợp lệ $24 \times 18$, ép kiểu `dynamic_cast<Stage1Output*>` và kiểm tra kết quả cũng như `service->getExecutionTime()`.

---

## 3. Kết quả mong đợi (Expect)
- Truyền `nullptr` hoặc kiểu `Input` lạ trả về `nullptr`, không phát sinh lỗi segmentation fault.
- Truyền `Stage1Input*` hợp lệ trả về con trỏ `Stage1Output*` khác `nullptr`, chứa ảnh đã chuyển xám và làm mờ đúng kích thước $24 \times 18$.
- `service->getExecutionTime()` khớp với `controller.getTotalTime()`.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage1-06: test_stage1_service_polymorphism... [PASS]
    + execute(nullptr) -> nullptr [OK]
    + execute(DummyInput*) -> nullptr [OK]
    + execute(Stage1Input*) -> Stage1Output* (24x18, id="poly_stage1") [OK]
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
