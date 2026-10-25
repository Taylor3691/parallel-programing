# Test Case: TC-Stage2-06 - Kiểm tra luồng tích hợp toàn bộ Stage 2 (`V0_keypoint_detection_FAST`)

- **Mã kiểm thử:** TC-Stage2-06
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra phương thức tích hợp `V0FASTController::V0_keypoint_detection_FAST` kết nối trọn vẹn 5 bước của thuật toán FAST trên ảnh thực tế đã tiền xử lý. Đánh giá tính hợp lệ của tọa độ, điểm số phản hồi, thứ tự sắp xếp và tính tất định (determinism) qua nhiều lần thực thi.

---

## 2. Các bước thực hiện (Execution Steps)
1. Tiền xử lý ảnh `data/processed/small/standard/site_03_pair_01_left_1280x720.jpg` qua Stage 1 và nạp vào `Stage2Input`.
2. Cấu hình `FASTConfig`: `threshold = 20`, `consecutive_pixels = 9`, `use_nms = true`, `nms_radius = 3`, `max_keypoints = 500`.
3. Gọi `controller.V0_keypoint_detection_FAST(s2Input)` hai lần liên tiếp thu được `out1` và `out2`.
4. Kiểm tra biên tọa độ $[3, W-4] \times [3, H-4]$, tính hữu hạn của `response`, thứ tự giảm dần và so sánh từng phần tử giữa `out1` và `out2`.

---

## 3. Kết quả mong đợi (Expect)
- Trả về đúng `500` keypoints hợp lệ, tất cả nằm trong biên an toàn $[3, 1276] \times [3, 716]$, `response > 0.0f` và được sắp xếp giảm dần.
- Hai lần chạy độc lập cho kết quả giống hệt nhau 100% (tọa độ `x, y` và `response`).

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-06: test_stage2_full_integration... [PASS]
    + Detected 500/500 Top-K keypoints on 1280x720 image
    + All coordinates within [3, 1276]x[3, 716], responses finite & sorted descending
    + Determinism across 2 runs: 100% identical
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
