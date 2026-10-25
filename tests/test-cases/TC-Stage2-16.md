# Test Case: TC-Stage2-16 - Kiểm tra lưu và xuất dữ liệu keypoints ra file CSV và ảnh visualization

- **Mã kiểm thử:** TC-Stage2-16
- **Stage:** Stage 2 (Keypoint Detection)
- **Hạng mục kiểm tra:** CLI / Output
- **Độ ưu tiên:** P1
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra hai phương thức xuất kết quả ra đĩa của `Stage2Output`:
- `saveKeypointsToText(const std::string& filePath)`: xuất danh sách tọa độ và thuộc tính keypoints ra định dạng CSV.
- `saveVisualization(const std::string& filePath)`: vẽ dấu cộng (`+`) màu đỏ `(255, 0, 0)` bán kính 2 pixel tại từng vị trí keypoint lên ảnh nguồn và lưu thành file ảnh.

---

## 2. Các bước thực hiện (Execution Steps)
1. Thực thi `V0_keypoint_detection_FAST` trên ảnh `1280x720` với `max_keypoints = 250`.
2. Gọi `output.saveKeypointsToText("output/stage2/test_suite/tc16_keypoints.csv")` và `output.saveVisualization("output/stage2/test_suite/tc16_keypoints_vis.png")`.
3. Mở file CSV kiểm tra 2 dòng metadata `# image_id`, `# total_keypoints`, dòng tiêu đề cột `x,y,response,size,angle,octave` và đếm tổng số dòng dữ liệu.
4. Đọc lại ảnh visualization kiểm tra kích thước $(1280 \times 720)$ và dung lượng file $> 0$ bytes.

---

## 3. Kết quả mong đợi (Expect)
- File CSV tồn tại, kích thước $> 0$ bytes, chứa đúng header và đúng `250` dòng dữ liệu keypoints.
- File ảnh visualization tồn tại, kích thước $> 0$ bytes, đúng độ phân giải $1280 \times 720$ và hiển thị rõ các dấu cộng màu đỏ tại các góc đặc trưng.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage2-16: test_stage2_export_csv_and_visualization... [PASS]
    + CSV header verified: "# image_id: tc16_export_img", "# total_keypoints: 250", "x,y,response,size,angle,octave"
    + CSV data rows verified: 250/250 rows
    + Visualization image verified: 1280x720, red crosshairs rendered [OK]
  ```
- **File kết quả sinh ra (nếu có):** `output/stage2/test_suite/tc16_keypoints.csv`, `output/stage2/test_suite/tc16_keypoints_vis.png`, `output/stage2/demo/fast_keypoints.csv`, `output/stage2/demo/fast_keypoints_vis.jpg`
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
