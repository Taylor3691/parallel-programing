# Test Case: TC-Stage3-13 - Kiểm tra lưu và xuất kết quả descriptors ra file CSV và JSON

- **Mã kiểm thử:** TC-Stage3-13
- **Stage:** Stage 3 (BRIEF Description)
- **Hạng mục kiểm tra:** CLI / Output
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra các phương thức lưu trữ của Stage3Output: saveToCsv(path) và saveToJson(path). Kiểm tra file xuất ra tồn tại trên đĩa, có dung lượng hợp lệ và chứa đúng định dạng tọa độ keypoint cùng chuỗi bit/hex descriptor.

---

## 2. Các bước thực hiện (Execution Steps)
1. Tạo Stage3Output chứa 10 descriptors đã trích xuất.
2. Gọi output.saveToCsv('build/stage3_test.csv').
3. Gọi output.saveToJson('build/stage3_test.json').
4. Kiểm tra sự tồn tại và dung lượng file trên đĩa.

---

## 3. Kết quả mong đợi (Expect)
- File CSV và JSON được tạo thành công.
- Dung lượng file > 0 bytes.
- File CSV chứa header hợp lệ (x, y, descriptor), file JSON chứa cấu trúc keypoints và timing.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage3-13: test_output_export... [PASS]
```
- **File kết quả sinh ra (nếu có):** build/stage3_test.csv, build/stage3_test.json
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
