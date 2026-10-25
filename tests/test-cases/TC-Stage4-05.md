# Test Case: TC-Stage4-05 - Kiểm tra cơ chế kiểm tra tương hỗ hai chiều (Cross-Check / Mutual Nearest Neighbor)

- **Mã kiểm thử:** TC-Stage4-05
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra tính năng cross_check = true: một match (i, j) chỉ được giữ lại nếu j là láng giềng gần nhất của i từ A sang B VÀ i cũng là láng giềng gần nhất của j từ B sang A. Giúp loại bỏ hoàn toàn các match một chiều mơ hồ.

---

## 2. Các bước thực hiện (Execution Steps)
1. Tạo tập descriptor sao cho keypoint A0 match tốt nhất với B0, nhưng B0 cũng là láng giềng gần nhất của A1.
2. Chạy matching với cross_check = false.
3. Chạy matching với cross_check = true.
4. So sánh số lượng match giữa hai trường hợp.

---

## 3. Kết quả mong đợi (Expect)
- Số lượng match khi bật cross_check luôn <= số match khi tắt cross_check.
- Mọi match khi bật cross-check đều thỏa mãn tính đối xứng tương hỗ hai chiều.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage4-05: test_cross_check... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
