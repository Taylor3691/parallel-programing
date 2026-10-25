# Test Case: TC-Stage2-08 - Kiểm tra tính toàn vẹn Data Container và thực thi đa hình Service (`Stage2Input`, `Stage2Output`)

- **Mã kiểm thử:** TC-Stage2-08
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P2
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra các phương thức vòng đời của `Stage2Input`, `Stage2Output` (`getType()`, `printInfo()`, `clone()`, `clear()`) và cơ chế thực thi đa hình qua giao diện `Service::execute(const Input*)` của `V0FASTController`.

---

## 2. Các bước thực hiện (Execution Steps)
1. Kiểm tra `getType()`, `printInfo()`, `clone()` (sao chép sâu độc lập) và `clear()` trên `Stage2Input` và `Stage2Output`.
2. Khởi tạo `V0FASTController controller` và truy cập qua con trỏ đa hình `Service* service = &controller`.
3. Gọi `service->execute(nullptr)` và `service->execute(&stage1Input)` (truyền sai kiểu input).
4. Gọi `service->execute(&stage2Input)` với dữ liệu hợp lệ, kiểm tra con trỏ trả về `Stage2Output*` và `service->getExecutionTime()`.

---

## 3. Kết quả mong đợi (Expect)
- `clone()` tạo bản sao độc lập; `clear()` xóa sạch danh sách keypoints, ảnh nguồn và `imageId`.
- `service->execute(nullptr)` và `service->execute(&stage1Input)` đều trả về `nullptr` an toàn.
- `service->execute(&stage2Input)` trả về `Stage2Output*` hợp lệ chứa `993` keypoints, `getExecutionTime() == getStageTotalTime() > 0.0`.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-08: test_stage2_containers_and_service... [PASS]
    + Stage2Input & Stage2Output clone(), clear(), getType(), printInfo() verified [OK]
    + V0FASTController::execute(nullptr) -> nullptr, execute(Stage1Input*) -> nullptr [OK]
    + V0FASTController::execute(Stage2Input*) -> Stage2Output* (993 keypoints) [OK]
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
