# Test Case: TC-Stage2-11 - Kiểm tra tham số bật/tắt NMS (`use_nms`) và bán kính lân cận (`nms_radius`)

- **Mã kiểm thử:** TC-Stage2-11
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Khảo sát tác động của cờ `use_nms` (`true` vs `false`) và kích thước bán kính khử cực đại địa phương `nms_radius` $\in \{1, 2, 3\}$ (tương ứng cửa sổ $3\times 3$, $5\times 5$, $7\times 7$) lên mật độ và số lượng keypoints đầu ra.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị `Stage2Input` từ ảnh `site_03_pair_01_left_1280x720.jpg`, cố định `threshold = 20`, `consecutive_pixels = 9`, `max_keypoints = -1`.
2. Chạy với `use_nms = false`, ghi nhận `countNoNms`.
3. Bật `use_nms = true` và lần lượt chạy với `nms_radius = 1`, `nms_radius = 2`, `nms_radius = 3`, ghi nhận `countR1`, `countR2`, `countR3`.
4. Kiểm tra quan hệ thứ tự: $\text{countNoNms} > \text{countR1} \ge \text{countR2} \ge \text{countR3}$.

---

## 3. Kết quả mong đợi (Expect)
- Khi tắt NMS (`use_nms = false`), xuất hiện nhiều điểm góc co cụm quanh cùng một cấu trúc vật lý nên số lượng điểm lớn hơn nhiều so với khi bật NMS.
- Khi tăng `nms_radius` từ $1 \to 2 \to 3$, vùng triệt tiêu rộng hơn nên số lượng keypoints giảm đơn điệu.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-11: test_parameter_nms_toggle_and_radius... [PASS]
    + Verified monotonic reduction: count(use_nms=false) > count(r=1, 3x3) >= count(r=2, 5x5) >= count(r=3, 7x7) [993]
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
