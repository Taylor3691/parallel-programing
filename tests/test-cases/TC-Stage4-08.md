# Test Case: TC-Stage4-08 - Kiểm tra tính toàn vẹn Data Container và thực thi đa hình Service (Stage4Input, Stage4Output)

- **Mã kiểm thử:** TC-Stage4-08
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P2 - Trung bình
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra Stage4Input và Stage4Output cài đặt đầy đủ giao diện Object (getType, clone, clear, saveToCsv, saveToJson), và V0BruteMatchingController kế thừa Service hỗ trợ execute(const Input*).

---

## 2. Các bước thực hiện (Execution Steps)
1. Kiểm tra getType() trả về 'Stage4Input' và 'Stage4Output'.
2. Gọi clone() và clear() trên các container.
3. Thực thi qua con trỏ const Service* svc = &controller; svc->execute(&input).
4. Lưu kết quả ra build/test_matches.csv và build/test_matches.json.

---

## 3. Kết quả mong đợi (Expect)
- getType(), clone(), clear() hoạt động chuẩn xác.
- execute() trả về Output* ép kiểu thành công về Stage4Output*.
- File CSV và JSON lưu thành công, dung lượng > 0 bytes.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage4-08: test_data_container_and_polymorphism... [PASS]
```
- **File kết quả sinh ra (nếu có):** build/test_matches.csv, build/test_matches.json
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
