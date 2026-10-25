# Test Case: TC-Stage1-14 - Kiểm tra CLI `demo_stage1` chế độ chạy batch thư mục (`--batch`) và toàn bộ dataset (`--all`)

- **Mã kiểm thử:** TC-Stage1-14
- **Stage:** Stage 1 (Preprocessing)
- **Hạng mục kiểm tra:** CLI
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra thực thi ứng dụng dòng lệnh `demo_stage1` ở chế độ quét thư mục tùy chọn (`--batch <dir>`) và chế độ xử lý toàn bộ 48 ảnh trong dataset (`--all`), đánh giá bảng thống kê chi tiết từng ảnh, tổng thời gian cộng dồn và tốc độ xử lý trung bình (FPS).

---

## 2. Các bước thực hiện (Execution Steps)
1. Chạy lệnh chế độ `--batch`:
   ```bash
   ./build/demo_stage1 --batch data/processed/small/standard
   ```
2. Chạy lệnh chế độ `--all`:
   ```bash
   ./build/demo_stage1 --all
   ```
3. Kiểm tra bảng thống kê kết quả trên terminal và kiểm tra thư mục đầu ra `output/stage1/demo_all/`.

---

## 3. Kết quả mong đợi (Expect)
- Chế độ `--batch data/processed/small/standard`: xử lý thành công `10 / 10` ảnh $1280 \times 720$, tốc độ trung bình đạt ~18.3 FPS.
- Chế độ `--all`: xử lý thành công toàn bộ `48 / 48` ảnh (16 ảnh 4K $3840\times 2160$, 16 ảnh FullHD $1920\times 1080$, 16 ảnh HD $1280\times 720$), xuất đầy đủ các ảnh đã làm mờ vào `output/stage1/demo_all/`.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage1-14: test_stage1_cli_batch_and_all... [PASS]
  --- 1. Ket qua --batch data/processed/small/standard ---
  * So anh xu ly thanh cong:       10 / 10 anh
  * Tong thoi gian Grayscale:      49.29 ms (0.05 giay)
  * Tong thoi gian Gaussian Blur:  496.95 ms (0.50 giay)
  * Tong thoi gian Stage 1:        546.24 ms (0.55 giay)
  * Thoi gian trung binh moi anh:  54.62 ms/anh
  * Toc do xu ly trung binh (FPS): 18.3 FPS

  --- 2. Ket qua --all (48 anh dataset: 16x4K + 16x1080p + 16x720p) ---
  * So anh xu ly thanh cong:       48 / 48 anh
  * Tong thoi gian Grayscale:      978.23 ms (0.98 giay)
  * Tong thoi gian Gaussian Blur:  9682.55 ms (9.68 giay)
  * Tong thoi gian Stage 1:        10660.79 ms (10.66 giay)
  * Thoi gian trung binh moi anh:  222.10 ms/anh
  * Toc do xu ly trung binh (FPS): 4.5 FPS
  ```
- **File kết quả sinh ra (nếu có):** `output/stage1/demo_all/*.jpg` (48 files)
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
