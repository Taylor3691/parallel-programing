# Test Case: TC-Stage2-12 - Kiểm tra tham số giới hạn số lượng điểm đặc trưng `max_keypoints` (Top-K)

- **Mã kiểm thử:** TC-Stage2-12
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra tham số `FASTConfig::max_keypoints` tại các mức giới hạn $K \in \{100, 500, 1000, -1\}$ nhằm đảm bảo số lượng keypoints trả về luôn bị chặn trên bởi $K$ (khi $K > 0$) và danh sách được sắp xếp giảm dần theo `response`.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị `Stage2Input` từ ảnh `site_03_pair_01_left_1280x720.jpg` với `threshold = 20`, `consecutive_pixels = 9`, `use_nms = true`, `nms_radius = 1`.
2. Chạy với `max_keypoints = -1` để lấy tổng số lượng keypoints sau NMS (`totalAfterNms > 1000`).
3. Lần lượt chạy với `max_keypoints` $\in \{100, 500, 1000\}$, kiểm tra `outK.getKeypointCount() == K` và thứ tự giảm dần của `response`.

---

## 3. Kết quả mong đợi (Expect)
- Khi $K = -1$: giữ lại toàn bộ `totalAfterNms` ($> 1000$) keypoints.
- Khi $K \in \{100, 500, 1000\}$: số lượng keypoints trả về đúng bằng $100$, $500$, $1000$ ($\le K$) và được sắp xếp giảm dần theo điểm `response`.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-12: test_parameter_max_keypoints_limit... [PASS]
    + max_keypoints = -1   -> All keypoints retained (> 1000)
    + max_keypoints = 100  -> Returned 100 keypoints (sorted descending)
    + max_keypoints = 500  -> Returned 500 keypoints (sorted descending)
    + max_keypoints = 1000 -> Returned 1000 keypoints (sorted descending)
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
