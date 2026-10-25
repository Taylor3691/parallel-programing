# Test Case: TC-Stage2-07 - Kiểm tra luồng liên kết Pipeline: Handoff dữ liệu từ Stage 1 sang Stage 2

- **Mã kiểm thử:** TC-Stage2-07
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra tính liên thông dữ liệu (data handoff) từ đầu ra `Stage1Output` của `V0PreprocessingController` sang đầu vào `Stage2Input` của `V0FASTController` thông qua constructor chuyển tiếp `Stage2Input(const Stage1Output&)`.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo `Stage1Input s1Input(imgPath, "handoff_site_03")` từ ảnh màu $1280 \times 720$.
2. Chạy `Stage1Output s1Output = s1Controller.V0_grayscaleThenBlur(s1Input)`.
3. Khởi tạo trực tiếp `Stage2Input s2Input(s1Output)` và chạy `Stage2Output s2Output = s2Controller.V0_keypoint_detection_FAST(s2Input)`.
4. Kiểm tra sự bảo toàn của `imageId` (`"handoff_site_03"`), kích thước ảnh xám nguồn (`1280x720`) và danh sách keypoints phát hiện được.

---

## 3. Kết quả mong đợi (Expect)
- `s2Input` nhận trực tiếp `GrayImage` đã làm mờ và `imageId` từ `s1Output` mà không cần đọc/ghi file trung gian trên đĩa.
- `s2Output.getImageId() == "handoff_site_03"`, `s2Output.getSourceImage()` có kích thước $1280 \times 720$, phát hiện được `993` keypoints (với cấu hình mặc định).

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-07: test_stage1_to_stage2_handoff... [PASS]
    + Stage1Output [id: handoff_site_03, GrayImage 1280x720] -> Stage2Input -> Stage2Output [id: handoff_site_03, keypoints: 993]
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Luồng chuyển giao dữ liệu trong bộ nhớ giữa Stage 1 và Stage 2 hoạt động liền mạch.
