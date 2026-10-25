# Test Case: TC-Stage1-13 - Kiểm tra CLI `demo_stage1` chế độ chạy 1 ảnh (`--single <image_path>`)

- **Mã kiểm thử:** TC-Stage1-13
- **Stage:** Stage 1 (Preprocessing)
- **Hạng mục kiểm tra:** CLI
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra thực thi ứng dụng dòng lệnh `demo_stage1` ở chế độ xử lý đơn lẻ 1 ảnh (`--single <image_path>`) cũng như khả năng bắt lỗi an toàn khi truyền đường dẫn ảnh không tồn tại.

---

## 2. Các bước thực hiện (Execution Steps)
1. Thực thi lệnh CLI hợp lệ:
   ```bash
   ./build/demo_stage1 --single data/processed/small/standard/site_03_pair_01_left_1280x720.jpg
   ```
2. Kiểm tra mã thoát (`exit_code == 0`), bảng thống kê thời gian trên stdout và sự tồn tại của 2 file ảnh kết quả trong `output/stage1/demo_single/`.
3. Thực thi lệnh CLI với đường dẫn không tồn tại:
   ```bash
   ./build/demo_stage1 --single data/non_existent_image.jpg
   ```
4. Kiểm tra thông báo lỗi `[ERROR] Khong tim thay file anh tai...` và chương trình kết thúc an toàn.

---

## 3. Kết quả mong đợi (Expect)
- Khi đường dẫn hợp lệ: in đầy đủ thông tin kích thước $1280 \times 720$, thời gian `V0_grayscale`, `V0_blur`, `V0_grayscaleThenBlur`, `V0_blurThenGrayscale`, tạo thành công 2 file `single_demo_gray.jpg` và `single_demo_blur.jpg` ($> 0$ bytes).
- Khi đường dẫn không tồn tại: in thông báo `[ERROR] Khong tim thay file anh tai: ...`, không crash.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage1-13: test_stage1_cli_single_and_error... [PASS]
  ======================================================================
               PHAN 1: DEMO TIEN XU LY TREN 1 ANH (STAGE 1 - V0)        
  ======================================================================
  [1] Doc anh dau vao: data/processed/small/standard/site_03_pair_01_left_1280x720.jpg
      - Kich thuoc: 1280 x 720
      - So kenh mau: 3
      - Tong so pixel: 921600
  ----------------------------------------------------------------------
  [2] Chay ham V0_grayscale...
      + Hoan thanh! Kich thuoc anh xam: 1280x720
      + Thoi gian chuyen doi xam: 5.385 ms
  [3] Chay ham V0_blur tren anh xam vua tao...
      + Hoan thanh! Kich thuoc anh lam mo: 1280x720
      + Thoi gian lam mo anh xam (Gaussian 5x5): 49.899 ms
  [4] Chay ham quy trinh chuan V0_grayscaleThenBlur (Gray -> Blur)...
      + Thoi gian Grayscale: 4.938 ms
      + Thoi gian Blur:      49.473 ms
      + Tong thoi gian chay: 54.411 ms
  [5] Chay ham quy trinh doi chieu V0_blurThenGrayscale (Blur 3 kenh mau -> Gray)...
      + Thoi gian Blur 3 kenh mau: 91.487 ms
      + Thoi gian Grayscale:       5.152 ms
      + Tong thoi gian chay:       96.639 ms
  [6] Luu anh ket qua:
      + Anh xam: [OK] output/stage1/demo_single/single_demo_gray.jpg
      + Anh lam mo: [OK] output/stage1/demo_single/single_demo_blur.jpg
  --- Test duong dan loi ---
  [ERROR] Khong tim thay file anh tai: data/non_existent_image.jpg (da thu resolve thanh: data/non_existent_image.jpg)
  ```
- **File kết quả sinh ra (nếu có):** `output/stage1/demo_single/single_demo_gray.jpg`, `output/stage1/demo_single/single_demo_blur.jpg`
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
