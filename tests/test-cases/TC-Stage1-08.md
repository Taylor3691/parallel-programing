# Test Case: TC-Stage1-08 - Kiểm tra cơ chế phản chiếu biên `Reflect101` khi lọc Gaussian $5\times 5$

- **Mã kiểm thử:** TC-Stage1-08
- **Stage:** Stage 1 (Preprocessing)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra độ chính xác toán học của cơ chế nội suy biên phản chiếu `BORDER_REFLECT_101` (`dcb|abcdef|ed`) khi cửa sổ tích chập Gaussian $5 \times 5$ (bán kính $R = 2$) trượt qua các pixel sát mép và góc ảnh.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo ảnh xám `GrayImage` kích thước $5 \times 5$ có độ dốc cường độ sáng biến thiên theo cả trục $x$ và trục $y$: $I(x, y) = 20(x + 1) + 30y$.
2. Chạy `controller.V0_blur(Stage1Output(src, "reflect101_5x5"))`.
3. Tính toán độc lập giá trị kỳ vọng tại toàn bộ 25 tọa độ $(x, y)$ (đặc biệt là 4 góc và các cạnh biên $x \in \{0, 1, 3, 4\}, y \in \{0, 1, 3, 4\}$) bằng công thức phản chiếu chỉ số `p < 0 ? -p : 2*len - 2 - p` và so sánh từng pixel.

---

## 3. Kết quả mong đợi (Expect)
- Toàn bộ 25/25 pixel của ảnh đầu ra (bao gồm các pixel biên và góc) khớp tuyệt đối 100% với giá trị tính theo chuẩn `Reflect101`.
- Không làm tối biên (như zero-padding) và không lặp lại pixel mép ngoài cùng (như replicate).

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage1-08: test_stage1_reflect101_border... [PASS]
    + All 25/25 boundary & interior pixels on 5x5 gradient matched exact Reflect101 reference.
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
