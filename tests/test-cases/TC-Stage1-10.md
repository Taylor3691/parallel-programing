# Test Case: TC-Stage1-10 - Kiểm tra khả năng xử lý ảnh độ phân giải lớn 4K ($3840 \times 2160$)

- **Mã kiểm thử:** TC-Stage1-10
- **Stage:** Stage 1 (Preprocessing)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P2
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra khả năng cấp phát bộ nhớ, xử lý tuần tự và độ ổn định hiệu năng của Stage 1 trên ảnh độ phân giải cao 4K UHD ($3840 \times 2160 = 8,294,400$ điểm ảnh) thuộc tập dataset chuẩn (`data/processed/large/standard/site_03_pair_01_left_3840x2160.jpg`).

---

## 2. Các bước thực hiện (Execution Steps)
1. Nạp ảnh 4K `data/processed/large/standard/site_03_pair_01_left_3840x2160.jpg` vào `Stage1Input`.
2. Gọi `controller.resetTiming()` và thực thi `controller.V0_grayscaleThenBlur(input4k)`.
3. Kiểm tra kích thước ảnh đầu ra (`3840x2160`), tổng số phần tử (`8,294,400` pixels) và thời gian xử lý.

---

## 3. Kết quả mong đợi (Expect)
- Nạp và xử lý thành công ảnh $3840 \times 2160$ mà không xảy ra tràn bộ nhớ (stack/heap overflow).
- Ảnh đầu ra có đúng kích thước $3840 \times 2160$, tỷ lệ thời gian thực thi tăng tuyến tính (~$9\times$) so với ảnh HD $1280 \times 720$ theo đúng tỷ lệ số điểm ảnh.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage1-10: test_stage1_4k_uhd_image... [PASS]
  7    site_03_pair_01_left_3840x2160.jpg        3840x2160              47.05        440.84        487.89
  ```
- **File kết quả sinh ra (nếu có):** `output/stage1/demo_all/site_03_pair_01_left_3840x2160.jpg`
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thời gian xử lý 4K (~487.89 ms) gấp đúng ~9 lần ảnh 720p (~54.03 ms), phản ánh độ phức tạp thuật toán $O(W \times H)$ hoàn toàn tuyến tính.
