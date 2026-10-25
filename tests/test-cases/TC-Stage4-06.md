# Test Case: TC-Stage4-06 - Kiểm tra tính năng sắp xếp kết quả theo khoảng cách tăng dần (sort_by_distance)

- **Mã kiểm thử:** TC-Stage4-06
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P2 - Trung bình
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra cờ sort_by_distance = true: danh sách Stage4Output.matches được sắp xếp theo thứ tự khoảng cách Hamming tăng dần, giúp các stage tiếp theo (như RANSAC) dễ dàng ưu tiên các match chất lượng cao nhất.

---

## 2. Các bước thực hiện (Execution Steps)
1. Tạo danh sách các descriptor sao cho sinh ra các match có khoảng cách ngẫu nhiên (ví dụ 15, 3, 28, 8).
2. Thực thi matching với sort_by_distance = true.
3. Duyệt danh sách matches đầu ra, kiểm tra m[i-1].distance <= m[i].distance với mọi i.

---

## 3. Kết quả mong đợi (Expect)
- Danh sách match được sắp xếp tăng dần đơn điệu theo khoảng cách Hamming.
- Match đầu tiên luôn có khoảng cách nhỏ nhất.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage4-06: test_sort_by_distance... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
