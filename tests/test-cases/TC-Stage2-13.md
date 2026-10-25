# Test Case: TC-Stage2-13 - Kiểm tra xử lý trường hợp biên: ảnh phẳng đồng nhất (không có góc) và ảnh rỗng

- **Mã kiểm thử:** TC-Stage2-13
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P2
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra tính an toàn của `V0FASTController::V0_keypoint_detection_FAST` trên các trường hợp biên suy biến: ảnh đầu vào rỗng (`GrayImage()`), ảnh có kích thước nhỏ hơn đường kính vòng tròn Bresenham ($5 \times 5 < 7 \times 7$), và các ảnh phẳng đồng nhất hoàn toàn (mức xám `0`, `128`, `255`).

---

## 2. Các bước thực hiện (Execution Steps)
1. Truyền `Stage2Input(GrayImage(), "empty_s2")` vào `V0_keypoint_detection_FAST`.
2. Truyền `Stage2Input(GrayImage(5, 5, 128), "small_5x5")` vào `V0_keypoint_detection_FAST`.
3. Lần lượt truyền 3 ảnh đồng nhất kích thước $128 \times 96$ với mức xám `0` (đen), `128` (xám), `255` (trắng) vào `V0_keypoint_detection_FAST`.
4. Kiểm tra số lượng keypoints trả về ở tất cả các trường hợp trên.

---

## 3. Kết quả mong đợi (Expect)
- Không xảy ra lỗi truy cập bộ nhớ (segmentation fault) hay ngoại lệ.
- Tất cả các trường hợp ảnh rỗng, ảnh $< 7 \times 7$ và ảnh đồng nhất đều trả về đúng `0` keypoint (`getKeypointCount() == 0`).

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-13: test_stage2_uniform_and_empty_edge_cases... [PASS]
    + Empty GrayImage (0x0) -> 0 keypoints [OK]
    + Small GrayImage (5x5 < 7x7) -> 0 keypoints [OK]
    + Uniform GrayImages (val = 0, 128, 255, size 128x96) -> 0 keypoints [OK]
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
