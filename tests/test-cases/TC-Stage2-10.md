# Test Case: TC-Stage2-10 - Kiểm tra tham số số pixel liên tiếp `consecutive_pixels` (so sánh FAST-9 vs FAST-12)

- **Mã kiểm thử:** TC-Stage2-10
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra ảnh hưởng của tham số `FASTConfig::consecutive_pixels` khi chuyển đổi giữa biến thể **FAST-9** ($N = 9$ pixel liên tiếp trên vòng tròn 16 điểm) và **FAST-12** ($N = 12$ pixel liên tiếp). Do mọi cung liên tục độ dài 12 đều chứa cung liên tục độ dài 9, tập hợp góc trước NMS của FAST-12 phải là tập con thực sự của FAST-9 ($N_{\text{FAST-12}} \le N_{\text{FAST-9}}$).

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị `Stage2Input` từ ảnh `site_03_pair_01_left_1280x720.jpg`.
2. Cấu hình `threshold = 20`, `use_nms = false`, `max_keypoints = -1`.
3. Chạy `V0_keypoint_detection_FAST` với `consecutive_pixels = 9` (thu được `out9`) và `consecutive_pixels = 12` (thu được `out12`).
4. Kiểm tra số lượng $0 < N_{\text{FAST-12}} < N_{\text{FAST-9}}$ và xác nhận mọi tọa độ $(x, y)$ trong `out12` đều thuộc tập tọa độ của `out9`.

---

## 3. Kết quả mong đợi (Expect)
- Số lượng góc phát hiện bởi FAST-12 nhỏ hơn hoặc bằng FAST-9.
- 100% các góc của FAST-12 đều nằm trong tập góc của FAST-9.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-10: test_parameter_consecutive_pixels... [PASS]
    + FAST-12 keypoint count < FAST-9 keypoint count [OK]
    + 100% of FAST-12 corners verified as a strict subset of FAST-9 corners [OK]
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
