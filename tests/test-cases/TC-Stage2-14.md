# Test Case: TC-Stage2-14 - Kiểm tra các hàm đo thời gian chi tiết 5 bước thuật toán FAST (`FASTTiming` getters)

- **Mã kiểm thử:** TC-Stage2-14
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Đo thời gian
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra bộ đếm thời gian chi tiết `FASTTiming` và toàn bộ 7 phương thức getter của `V0FASTController`:
- `getCandidateFilterTime()` (Bước 1)
- `getCircleTestTime()` (Bước 2)
- `getScoreCalculationTime()` (Bước 3)
- `getNmsTime()` (Bước 4)
- `getTopKSelectionTime()` (Bước 5)
- `getAlgorithmTime()` (Tổng thuật toán FAST)
- `getStageTotalTime()` (Tổng toàn bộ Stage 2)

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị `Stage2Input` từ ảnh `site_03_pair_01_left_1280x720.jpg` (hoặc `site_01_pair_01_left_1280x720.jpg`).
2. Cấu hình `threshold = 20`, `consecutive_pixels = 9`, `use_nms = true`, `nms_radius = 3`, `max_keypoints = 500` (để tổng số điểm sau NMS `993 > 500`, kích hoạt cả Bước 5).
3. Gọi `resetTiming()` và thực thi `V0_keypoint_detection_FAST`.
4. Kiểm tra toàn bộ 7 giá trị thời gian $> 0.0\text{ ms}$, hữu hạn và kiểm tra quan hệ $T_{\text{stage}} \ge T_{\text{algo}} \approx \sum_{i=1}^5 T_i$.

---

## 3. Kết quả mong đợi (Expect)
- Cả 5 bước thành phần ($T_1 \dots T_5$), $T_{\text{algo}}$ và $T_{\text{stage}}$ đều đo được giá trị dương ($> 0.0\text{ ms}$) và hữu hạn.
- Thỏa mãn bất đẳng thức $T_{\text{stage}} \ge T_{\text{algo}} \ge \sum_{i=1}^5 T_i$.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-14: test_stage2_timing_breakdown... [PASS]
  [5] BANG PHAN TICH THOI GIAN THUC THI (TIMING BREAKDOWN):
  ----------------------------------------------------------------------
    * Buoc 1: Loc ung vien nhanh (4 diem cuc):      5.404 ms
    * Buoc 2: Kiem tra duong tron 16 diem:          1.744 ms
    * Buoc 3: Tinh diem phan hoi (FAST score):      2.138 ms
    * Buoc 4: Khu cuc dai dia phuong (NMS):         2.046 ms
    * Buoc 5: Loc Top-K keypoint (1000):            0.125 ms
    --------------------------------------------------------------------
    => TONG THOI GIAN THUAT TOAN FAST:              11.457 ms
    => TONG THOI GIAN TOAN BO STAGE 2:              11.485 ms
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
