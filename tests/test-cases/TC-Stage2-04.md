# Test Case: TC-Stage2-04 - Kiểm tra Bước 4: Khử cực đại địa phương NMS $3\times 3$ (`non_max_suppression`)

- **Mã kiểm thử:** TC-Stage2-04
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra phương thức `V0FASTController::V0_keypoint_detection_FAST_non_max_suppression` thực hiện triệt tiêu các điểm góc lân cận yếu hơn trong cửa sổ $[-r, r] \times [-r, r]$ (với $r = 1$ tương ứng cửa sổ $3 \times 3$), bao gồm cả quy tắc phá vỡ thế cân bằng (tie-breaking) khi hai điểm lân cận có cùng điểm số `response`.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị danh sách 5 keypoints đầu vào trên ảnh $20 \times 20$:
   - Cụm 1 quanh `(5, 5)`: `(4, 5)` score `120`, `(5, 5)` score `300`, `(6, 6)` score `210`.
   - Cụm 2 quanh `(14, 14)` có điểm số bằng nhau: `(14, 14)` score `250` và `(15, 14)` score `250`.
2. Gọi `V0_keypoint_detection_FAST_non_max_suppression(img, rawKps, 1)`.
3. Kiểm tra danh sách keypoints còn lại sau NMS và khoảng cách Chebyshev giữa mọi cặp điểm.

---

## 3. Kết quả mong đợi (Expect)
- Cụm 1 chỉ giữ lại đỉnh cực đại `(5, 5)` với `response = 300.0f`.
- Cụm 2 xử lý tie-breaking giữ lại đúng 1 điểm `(14, 14)` với `response = 250.0f`.
- Không tồn tại bất kỳ 2 keypoints nào trong kết quả có khoảng cách $\max(|x_1 - x_2|, |y_1 - y_2|) \le 1$.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-04: test_step4_non_max_suppression... [PASS]
    + Input: 5 clustered keypoints -> Output after 3x3 NMS: 2 local maxima [(5,5): 300.0, (14,14): 250.0]
    + Tie-breaking and minimum Chebyshev distance (> 1) verified [OK]
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
