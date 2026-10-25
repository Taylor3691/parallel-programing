# Test Case: TC-Stage1-07 - Kiểm tra xử lý kích thước ảnh biên và đặc biệt ($1\times 1$, dải $1\times N$, $N\times 1$, lẻ $23\times 17$)

- **Mã kiểm thử:** TC-Stage1-07
- **Stage:** Stage 1 (Preprocessing)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P2
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra khả năng xử lý an toàn của Stage 1 trên các kích thước ảnh biên đặc biệt nhỏ hơn hoặc lẻ so với kích thước nhân lọc Gaussian $5 \times 5$ (bán kính $R = 2$): ảnh đơn điểm $1 \times 1$, ảnh dải dọc $1 \times 15$, ảnh dải ngang $15 \times 1$, ảnh $2 \times 2$, $3 \times 3$ và kích thước lẻ $23 \times 17$.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo danh sách các kích thước kiểm thử: `(1, 1)`, `(1, 15)`, `(15, 1)`, `(2, 2)`, `(3, 3)`, `(23, 17)`.
2. Với mỗi kích thước, sinh ảnh màu `ColorImage(w, h)` và thực thi `controller.V0_grayscaleThenBlur(input)`.
3. Kiểm tra kích thước ảnh đầu ra $(W, H)$ và kiểm tra giá trị của ảnh $1 \times 1$ màu `(90, 130, 170)` sau khi lọc Gaussian phải giữ nguyên bằng đúng mức xám `123`.

---

## 3. Kết quả mong đợi (Expect)
- Không xảy ra lỗi truy cập vượt biên mảng (out-of-bounds) hay vòng lặp vô tận trong `V0_blur_reflect101` khi $W < 5$ hoặc $H < 5$.
- Mọi ảnh đầu ra có đúng kích thước $(W, H)$ như ảnh đầu vào.
- Ảnh $1 \times 1$ bảo toàn chính xác giá trị luminance `123`.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage1-07: test_stage1_special_dimensions... [PASS]
    + Tested dimensions: 1x1, 1x15, 15x1, 2x2, 3x3, 23x17 -> All shapes preserved, no out-of-bounds access.
    + 1x1 RGB(90,130,170) -> Grayscale & Blurred = 123 [OK]
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Hàm `V0_blur_reflect101` xử lý tốt cả trường hợp `len == 1` và `len == 2`.
