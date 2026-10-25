# Test Case: TC-Stage4-16 - Kiểm tra CLI demo_stage4.exe ở chế độ batch toàn bộ 8 cặp ảnh và in bảng tổng kết FPS

- **Mã kiểm thử:** TC-Stage4-16
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** CLI
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra thực thi demo_stage4 ở chế độ batch tự động duyệt qua toàn bộ 8 cặp ảnh dataset (site_01 đến site_08). In bảng so sánh chi tiết số match, thời gian tính Hamming và tổng thời gian Stage 4 của từng cặp ảnh, cùng bảng tổng kết tốc độ FPS trung bình.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chạy ./build/demo_stage4 từ dòng lệnh.
2. Kiểm tra bảng kết quả phần 2 (Batch Test).
3. Kiểm tra số cặp ảnh xử lý thành công (8/8 cặp) và FPS trung bình.

---

## 3. Kết quả mong đợi (Expect)
- Xử lý thành công toàn bộ 8/8 cặp ảnh trong dataset.
- Mỗi cặp ảnh tìm thấy số lượng match hợp lệ (> 40 matches).
- In bảng tổng kết: tổng thời gian Hamming, tổng thời gian Stage 4 và tốc độ xử lý trung bình (~58.9 FPS).

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
BANG TONG KET MATCHING TOAN BO DATASET
  * So cap anh xu ly thanh cong:   8 / 8 cap
  * Tong thoi gian tinh Hamming:   112.06 ms
  * Tong thoi gian Stage 4:        135.88 ms
  * Thoi gian trung binh moi cap:  16.98 ms/cap
  * Toc do xu ly trung binh (FPS): 58.9 FPS
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
