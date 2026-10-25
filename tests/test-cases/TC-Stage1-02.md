# Test Case: TC-Stage1-02 - Kiểm tra làm mờ Gaussian độc lập trên ảnh xám (`V0_blur`)

- **Mã kiểm thử:** TC-Stage1-02
- **Stage:** Stage 1 (Preprocessing)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra phương thức `V0PreprocessingController::V0_blur(const Stage1Output&)` thực hiện phép tích chập (convolution) với nhân Gaussian kích thước $5 \times 5$, độ lệch chuẩn $\sigma = 1.0$ trên ảnh mức xám. Đánh giá đáp ứng xung đơn vị (impulse response), tính đối xứng tâm của kernel và khả năng làm trơn giảm phương sai nhiễu tần số cao.

---

## 2. Các bước thực hiện (Execution Steps)
1. Tạo ảnh xung `GrayImage` kích thước $9 \times 9$ nền đen (`0`), đặt duy nhất pixel tâm `(4, 4) = 255`.
2. Gọi `controller.V0_blur(Stage1Output(impulse, "impulse_9x9"))`.
3. Đối chiếu vùng $5 \times 5$ quanh tâm `(4, 4)` với ma trận trọng số Gaussian chuẩn hóa $W(x,y) = \frac{1}{S}\exp(-\frac{x^2+y^2}{2\sigma^2})$ nhân với $255$, kiểm tra tính đối xứng ngang/dọc/chéo và vùng ngoài lân cận $5 \times 5$ bằng `0`.
4. Tạo ảnh nhiễu tổng hợp $32 \times 32$, thực thi `V0_blur` và kiểm tra phương sai sau khi làm mờ giảm mạnh ($\text{Var}_{\text{out}} < 0.25 \times \text{Var}_{\text{in}}$).

---

## 3. Kết quả mong đợi (Expect)
- Mọi pixel trong cửa sổ $5 \times 5$ quanh tâm xung khớp hoàn toàn với trọng số lý thuyết Gaussian $\sigma = 1.0$.
- Ma trận đầu ra đối xứng tâm hoàn hảo; các pixel cách tâm $> 2$ giữ nguyên giá trị `0`.
- Phương sai ảnh nhiễu sau khi lọc Gaussian giảm hơn $75\%$.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage1-02: test_v0_blur_gaussian_5x5... [PASS]
    + Impulse 9x9 center(4,4)=255 -> Blurred center=41, neighbors(+-1,0)=25, corners(+-2,+-2)=1
    + Symmetry check (horizontal/vertical/diagonal): OK
    + High-frequency noise variance reduced > 75%: OK
  ```
- **File kết quả sinh ra (nếu có):** `output/stage1/demo_single/single_demo_blur.jpg`
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Nhân lọc Gaussian $5 \times 5$ được chuẩn hóa chính xác và bảo toàn năng lượng sáng.
