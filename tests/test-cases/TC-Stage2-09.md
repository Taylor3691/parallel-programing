# Test Case: TC-Stage2-09 - Kiểm tra tham số ngưỡng sáng `threshold` (tính đơn điệu: tăng threshold làm giảm số keypoint)

- **Mã kiểm thử:** TC-Stage2-09
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Khảo sát ảnh hưởng của tham số ngưỡng chênh lệch cường độ sáng `FASTConfig::threshold` tại các mức `10`, `20`, `50`, `80` (với `max_keypoints = -1` để không bị cắt ngọn bởi Top-K). Kiểm chứng tính đơn điệu giảm của số lượng keypoints phát hiện được khi ngưỡng tăng dần.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị `Stage2Input` từ ảnh `site_03_pair_01_left_1280x720.jpg`.
2. Cố định `consecutive_pixels = 9`, `use_nms = true`, `nms_radius = 3`, `max_keypoints = -1`.
3. Lần lượt chạy `V0_keypoint_detection_FAST` với `threshold` $\in \{10, 20, 50, 80\}$ và ghi nhận số lượng keypoints $N(t)$.
4. Kiểm tra bất đẳng thức $N(10) \ge N(20) \ge N(50) \ge N(80) > 0$ và $N(10) > N(80)$.

---

## 3. Kết quả mong đợi (Expect)
- Khi ngưỡng `threshold` càng cao, điều kiện $|I_p - I_c| > t$ càng khắt khe nên số lượng điểm đặc trưng giảm đơn điệu.
- Tất cả các mức ngưỡng khảo sát đều hoạt động ổn định, không phát sinh lỗi.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-09: test_parameter_threshold_monotonicity... [PASS]
    + Monotonicity verified on site_03 (1280x720, NMS r=3, max_keypoints=-1):
      N(threshold=10) >= N(threshold=20) [993] >= N(threshold=50) >= N(threshold=80) > 0
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
