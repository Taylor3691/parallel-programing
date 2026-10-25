# Test Case: TC-Stage1-01 - Kiểm tra chuyển đổi ảnh xám độc lập (`V0_grayscale`) theo chuẩn ITU-R BT.601

- **Mã kiểm thử:** TC-Stage1-01
- **Stage:** Stage 1 (Preprocessing)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra tính chính xác của phương thức `V0PreprocessingController::V0_grayscale(const Stage1Input&)` khi chuyển đổi ảnh màu 3 kênh RGB (`ColorImage`) sang ảnh đa mức xám 1 kênh (`GrayImage`) theo công thức chuẩn ITU-R BT.601:
$$Y = \text{clamp}(\text{round}(0.299R + 0.587G + 0.114B), 0, 255)$$
Đảm bảo hàm giữ nguyên định danh `imageId`, bảo toàn kích thước $(W, H)$, số kênh đầu ra bằng $1$, và không làm biến đổi dữ liệu ảnh màu đầu vào.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo `ColorImage` kích thước $6 \times 1$ chứa 6 mẫu màu chuẩn: Đen `(0,0,0)`, Trắng `(255,255,255)`, Đỏ thuần `(255,0,0)`, Lục thuần `(0,255,0)`, Lam thuần `(0,0,255)` và màu hỗn hợp `(90,130,170)`.
2. Đóng gói vào `Stage1Input(rgb, "tc_stage1_01_rgb")` và gọi `controller.V0_grayscale(input)`.
3. Đối chiếu giá trị từng pixel trên `output.getGrayImage()` với mảng kỳ vọng `{0, 255, 76, 150, 29, 123}`.
4. Kiểm tra `output.getImageId()` và tính bất biến của `input.getImage()`.

---

## 3. Kết quả mong đợi (Expect)
- Ảnh đầu ra có kích thước $6 \times 1$, số kênh `channels == 1`, `imageId == "tc_stage1_01_rgb"`.
- Giá trị mức xám tại 6 vị trí lần lượt khớp tuyệt đối với `{0, 255, 76, 150, 29, 123}`.
- Ảnh `ColorImage` đầu vào giữ nguyên giá trị RGB ban đầu.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage1-01: test_v0_grayscale_bt601... [PASS]
    + Input RGB (6x1): (0,0,0), (255,255,255), (255,0,0), (0,255,0), (0,0,255), (90,130,170)
    + Output Gray (6x1): [0, 255, 76, 150, 29, 123] (khop 100% chuan ITU-R BT.601)
  ```
- **File kết quả sinh ra (nếu có):** `output/stage1/demo_single/single_demo_gray.jpg`
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Công thức chuyển đổi độ sáng hoạt động chính xác tuyệt đối.
