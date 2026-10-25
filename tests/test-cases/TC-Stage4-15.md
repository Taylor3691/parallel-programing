# Test Case: TC-Stage4-15 - Kiểm tra CLI demo_stage4.exe ở chế độ chạy đơn 1 cặp ảnh (single pair)

- **Mã kiểm thử:** TC-Stage4-15
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** CLI
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra thực thi ứng dụng demo_stage4 ở chế độ chạy đơn trên 1 cặp ảnh tiêu chuẩn (site_03). Đảm bảo pipeline chạy trơn tru từ Stage 1 -> 2 -> 3 -> 4, in bảng thống kê chi tiết và xuất ảnh trực quan hóa matches_vis.jpg ra đĩa.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chạy ./build/demo_stage4 từ dòng lệnh.
2. Kiểm tra log terminal phần 1 (single pair site_03).
3. Kiểm tra các file xuất ra: output/stage4/demo_single/matches.csv, matches.json, matches_vis.jpg.

---

## 3. Kết quả mong đợi (Expect)
- In đầy đủ số lượng keypoints, số query, số candidate và số matches hợp lệ.
- In bảng phân tích thời gian từng bước con.
- File ảnh matches_vis.jpg được tạo ra, dung lượng > 0 bytes, vẽ đường nối giữa các keypoint tương ứng.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[5] KET QUA MATCHING:
    - So cap match hop le:    212 cap
    - Ti le ghep cap thanh cong: 22.2 %
=> TONG THOI GIAN STAGE 4 MATCHING: 20.528 ms
[7] LUU FILE KET QUA:
    - File toa do matches (CSV):       [OK] output/stage4/demo_single/matches.csv
    - File thong tin chi tiet (JSON):  [OK] output/stage4/demo_single/matches.json
    - Anh truc quan hoa ghep cap:      [OK] output/stage4/demo_single/matches_vis.jpg
```
- **File kết quả sinh ra (nếu có):** output/stage4/demo_single/matches.csv, output/stage4/demo_single/matches.json, output/stage4/demo_single/matches_vis.jpg
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
