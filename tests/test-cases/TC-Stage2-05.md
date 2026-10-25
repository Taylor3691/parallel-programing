# Test Case: TC-Stage2-05 - Kiểm tra Bước 5: Sắp xếp và chọn lọc Top-K keypoints có response cao nhất (`select_top_k`)

- **Mã kiểm thử:** TC-Stage2-05
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra phương thức `V0FASTController::V0_keypoint_detection_FAST_select_top_k` sử dụng `std::partial_sort` để chọn ra đúng $K$ điểm đặc trưng có `response` lớn nhất và sắp xếp theo thứ tự giảm dần nghiêm ngặt.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo danh sách 10 keypoints có điểm `response` không có thứ tự: `{45, 310, 120, 520, 80, 290, 410, 15, 195, 380}`.
2. Gọi `V0_keypoint_detection_FAST_select_top_k(inputKps, 4)`.
3. Kiểm tra kích thước mảng kết quả, giá trị của 4 phần tử đầu ra và thứ tự sắp xếp.
4. Gọi `select_top_k(inputKps, -1)` (không giới hạn) để kiểm tra bảo toàn toàn bộ 10 phần tử.

---

## 3. Kết quả mong đợi (Expect)
- Khi $K = 4$: trả về đúng 4 keypoints có `response` lần lượt là `{520.0f, 410.0f, 380.0f, 310.0f}`, thỏa mãn `kp[i].response >= kp[i+1].response`.
- Khi $K = -1$: giữ nguyên toàn bộ 10 keypoints.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-05: test_step5_select_top_k... [PASS]
    + Input 10 keypoints -> Top-4 responses: [520.0, 410.0, 380.0, 310.0] (descending order verified)
    + Unlimited K=-1 -> Retained 10/10 keypoints [OK]
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
