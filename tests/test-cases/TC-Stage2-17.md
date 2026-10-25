# Test Case: TC-Stage2-17 - Kiểm tra CLI `demo_stage2` chạy mặc định, chạy với ảnh tùy chọn và xử lý lỗi

- **Mã kiểm thử:** TC-Stage2-17
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** CLI
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra thực thi ứng dụng dòng lệnh `demo_stage2` trong 3 kịch bản:
1. Chạy mặc định không truyền đối số (`./build/demo_stage2`).
2. Chạy với đường dẫn ảnh tùy chọn (`./build/demo_stage2 <image_path>`).
3. Chạy với đường dẫn ảnh không tồn tại (`./build/demo_stage2 data/non_existent_stage2.jpg`).

---

## 2. Các bước thực hiện (Execution Steps)
1. Thực thi `./build/demo_stage2` (mặc định nạp `site_03_pair_01_left_1280x720.jpg`), kiểm tra mã thoát `0` và các file xuất tại `output/stage2/demo/`.
2. Thực thi `./build/demo_stage2 data/processed/small/challenging/site_01_pair_01_left_1280x720.jpg`, kiểm tra mã thoát `0` và bảng phân tích thời gian 5 bước.
3. Thực thi `./build/demo_stage2 data/non_existent_stage2.jpg`, kiểm tra thông báo lỗi `[ERROR] Khong the doc anh tai...` và mã thoát khác `0` (`exit code 1`).

---

## 3. Kết quả mong đợi (Expect)
- Chế độ mặc định và ảnh tùy chọn: trả về `exit_code == 0`, in đầy đủ số lượng keypoints, bảng thời gian 5 bước và lưu thành công `output/stage2/demo/fast_keypoints.csv` cùng `fast_keypoints_vis.jpg`.
- Chế độ đường dẫn không tồn tại: in thông báo `[ERROR] Khong the doc anh tai: ...` và trả về `exit_code == 1`.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-17: test_stage2_cli_execution... [PASS]
  --- 1. Chay mac dinh (site_03_pair_01_left_1280x720.jpg) ---
  [4] KET QUA PHAT HIEN KEYPOINT:
      - So luong keypoints phat hien: 993 diem
      - Stage2Output [id: stage2_demo_img, keypoints: 993]
  [6] LUU FILE KET QUA:
      - Anh visualization (ve keypoint do): [OK] output/stage2/demo/fast_keypoints_vis.jpg
      - File toa do keypoints (CSV):         [OK] output/stage2/demo/fast_keypoints.csv

  --- 2. Chay voi anh tuy chon (site_01_pair_01_left_1280x720.jpg) ---
  [4] KET QUA PHAT HIEN KEYPOINT:
      - So luong keypoints phat hien: 1000 diem
  [5] BANG PHAN TICH THOI GIAN THUC THI (TIMING BREAKDOWN):
    * Buoc 1: Loc ung vien nhanh (4 diem cuc):      5.404 ms
    * Buoc 2: Kiem tra duong tron 16 diem:          1.744 ms
    * Buoc 3: Tinh diem phan hoi (FAST score):      2.138 ms
    * Buoc 4: Khu cuc dai dia phuong (NMS):         2.046 ms
    * Buoc 5: Loc Top-K keypoint (1000):            0.125 ms
    => TONG THOI GIAN THUAT TOAN FAST:              11.457 ms
    => TONG THOI GIAN TOAN BO STAGE 2:              11.485 ms

  --- 3. Chay voi anh khong ton tai (exit code = 1) ---
  [ERROR] Khong the doc anh tai: data/non_existent_stage2.jpg
  ```
- **File kết quả sinh ra (nếu có):** `output/stage2/demo/fast_keypoints.csv`, `output/stage2/demo/fast_keypoints_vis.jpg`
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
