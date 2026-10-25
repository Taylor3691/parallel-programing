# Test Case: TC-Stage4-09 - Khảo sát tham số ratio_threshold (0.6, 0.75, 0.8, 1.0) ảnh hưởng đến số lượng và chất lượng match

- **Mã kiểm thử:** TC-Stage4-09
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Khảo sát thực nghiệm hành vi lọc của ratio_threshold qua các ngưỡng 0.6, 0.75, 0.8, 1.0. Chứng minh rằng ngưỡng càng chặt chẽ (0.6) thì số match ít hơn nhưng độ tin cậy cao hơn, trong khi ngưỡng 1.0 chấp nhận toàn bộ match.

---

## 2. Các bước thực hiện (Execution Steps)
1. Tạo tập descriptor gồm 10 cặp điểm với các mức độ khác biệt khác nhau.
2. Chạy matching lần lượt với ratio = 0.6, 0.75, 0.8, 1.0.
3. Ghi nhận số lượng match tương ứng: N(0.6), N(0.75), N(0.8), N(1.0).

---

## 3. Kết quả mong đợi (Expect)
- N(0.6) <= N(0.75) <= N(0.8) <= N(1.0) (tính đơn điệu tăng theo ngưỡng).
- Thuật toán lọc chính xác theo lý thuyết của Lowe.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage4-09: test_ratio_threshold_study... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
