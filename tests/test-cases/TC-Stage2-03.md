# Test Case: TC-Stage2-03 - Kiểm tra Bước 3: Tính điểm số góc FAST response score (`compute_scores`)

- **Mã kiểm thử:** TC-Stage2-03
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra phương thức `V0FASTController::V0_keypoint_detection_FAST_compute_scores` tính độ mạnh phản hồi góc (`Keypoint::response`) cho các điểm corner đã qua Bước 2. Điểm số được tính bằng tổng độ lệch vượt ngưỡng lớn nhất trên các cung tròn hợp lệ độ dài $N$:
$$S = \max_{\text{valid arc}} \sum_{k=0}^{N-1} (|I_{p_k} - I_c| - t)$$

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo `V0FASTController` với `threshold = 20`, `consecutive_pixels = 9`.
2. Tạo ảnh $31 \times 31$ nền `100` chứa 2 góc:
   - Góc 1 tại `(8, 15)`: 9 pixel liên tiếp có mức xám `140` ($\Delta = 40 \Rightarrow \Delta - t = 20 \Rightarrow S_1 = 9 \times 20 = 180.0$).
   - Góc 2 tại `(22, 15)`: 9 pixel liên tiếp có mức xám `180` ($\Delta = 80 \Rightarrow \Delta - t = 60 \Rightarrow S_2 = 9 \times 60 = 540.0$).
3. Gọi `compute_scores` và kiểm tra giá trị `response`, `size = 7.0f`, `angle = -1.0f`.

---

## 3. Kết quả mong đợi (Expect)
- Mọi keypoint đều có `response > 0.0f` và hữu hạn (`std::isfinite`).
- Góc 1 đạt `response == 180.0f`, Góc 2 đạt `response == 540.0f` ($S_2 > S_1$).

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-03: test_step3_compute_scores... [PASS]
    + Corner 1 (8,15) [diff=+40, t=20, N=9]: response = 180.00 (expected 180.00)
    + Corner 2 (22,15) [diff=+80, t=20, N=9]: response = 540.00 (expected 540.00)
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
