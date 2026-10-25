# Test Case: TC-Stage2-01 - Kiểm tra Bước 1: Lọc ứng viên nhanh qua 4 điểm cực 1, 5, 9, 13 (`filter_candidates`)

- **Mã kiểm thử:** TC-Stage2-01
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra phương thức `V0FASTController::V0_keypoint_detection_FAST_filter_candidates(const GrayImage&, int)` thực hiện bước lọc sơ bộ (high-speed test) trên 4 điểm cực 1 $(0, -3)$, 5 $(3, 0)$, 9 $(0, 3)$ và 13 $(-3, 0)$ của đường tròn Bresenham bán kính 3. Một pixel tâm $p$ chỉ được giữ lại làm ứng viên nếu có ít nhất 3 trong 4 điểm cực cùng sáng hơn $I_p + t$ hoặc cùng tối hơn $I_p - t$, và tọa độ nằm trong vùng biên an toàn $[3, W-4] \times [3, H-4]$.

---

## 2. Các bước thực hiện (Execution Steps)
1. Kiểm tra với ảnh kích thước nhỏ $6 \times 6$ ($< 7 \times 7$) và ngưỡng `threshold = 20`.
2. Tạo ảnh xám tổng hợp $21 \times 21$ nền `100` với 3 mẫu điểm kiểm thử:
   - Điểm A `(6, 6)`: có 3 điểm cực (1, 5, 9) mang giá trị `150` ($> 100 + 20$).
   - Điểm B `(14, 6)`: chỉ có 2 điểm cực (1, 5) mang giá trị `150`.
   - Điểm C `(10, 14)`: có cả 4 điểm cực (1, 5, 9, 13) mang giá trị `50` ($< 100 - 20$).
3. Gọi `controller.V0_keypoint_detection_FAST_filter_candidates(img, 20)` và kiểm tra danh sách tọa độ trả về.

---

## 3. Kết quả mong đợi (Expect)
- Ảnh $6 \times 6$ trả về danh sách ứng viên rỗng (`size() == 0`).
- Trên ảnh $21 \times 21$: Điểm A `(6, 6)` và Điểm C `(10, 14)` được giữ lại; Điểm B `(14, 6)` bị loại bỏ.
- Mọi ứng viên trả về đều thỏa mãn $3 \le x < W - 3$ và $3 \le y < H - 3$.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-01: test_step1_filter_candidates... [PASS]
    + Tiny image (6x6) -> 0 candidates [OK]
    + Point A (6,6) [3 bright poles] -> Accepted [OK]
    + Point B (14,6) [2 bright poles] -> Rejected [OK]
    + Point C (10,14) [4 dark poles] -> Accepted [OK]
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Bước lọc 4 cực loại bỏ nhanh phần lớn pixel nền phẳng chỉ trong ~4.5 ms trên ảnh HD.
