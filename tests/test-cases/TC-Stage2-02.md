# Test Case: TC-Stage2-02 - Kiểm tra Bước 2: Kiểm tra toàn bộ đường tròn 16 điểm Bresenham (`test_circle`)

- **Mã kiểm thử:** TC-Stage2-02
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra phương thức `V0FASTController::V0_keypoint_detection_FAST_test_circle` duyệt toàn bộ 16 pixel trên đường tròn Bresenham bán kính 3 (nhân đôi mảng `extendedDiffs[32]` để xử lý cung tròn vắt qua điểm nối $16 \to 1$) nhằm xác nhận sự tồn tại của ít nhất `consecutivePixels` ($N=9$ hoặc $N=12$) điểm liên tiếp cùng sáng hơn hoặc cùng tối hơn ngưỡng.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo ảnh xám $31 \times 31$ nền `100`, `threshold = 20` với 3 ứng viên:
   - Điểm 1 `(8, 8)`: có 9 pixel sáng liên tiếp (`140`) vắt qua ranh giới mảng tại chỉ số `{14, 15, 0, 1, 2, 3, 4, 5, 6}`.
   - Điểm 2 `(22, 8)`: thỏa 3 cực sáng nhưng bị ngắt quãng tại chỉ số `{0, 1, 4, 5, 8, 9, 12}` (không đủ 9 điểm liên tiếp).
   - Điểm 3 `(15, 22)`: có 12 pixel tối liên tiếp (`60`) tại chỉ số `2..13`.
2. Gọi `test_circle` với `consecutivePixels = 9` (FAST-9) và `consecutivePixels = 12` (FAST-12).

---

## 3. Kết quả mong đợi (Expect)
- Với `FAST-9` ($N=9$): xác nhận đúng 2 góc là `(8, 8)` (kiểm chứng tính đúng đắn của vòng lặp wrap-around $16 \to 1$) và `(15, 22)`, loại bỏ `(22, 8)`.
- Với `FAST-12` ($N=12$): chỉ xác nhận duy nhất góc `(15, 22)`.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-02: test_step2_test_circle_bresenham... [PASS]
    + FAST-9 confirmed: (8,8) [wrap-around arc 14..6] and (15,22); rejected scattered (22,8) [OK]
    + FAST-12 confirmed: only (15,22) [12 contiguous dark pixels] [OK]
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Kỹ thuật nhân đôi mảng 32 phần tử xử lý hoàn hảo cung tròn nối vòng.
