# Test Case: TC-Stage4-10 - Khảo sát tham số max_hamming_distance (ngưỡng 32, 64, 128, 256)

- **Mã kiểm thử:** TC-Stage4-10
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Khảo sát tham số max_hamming_distance nhằm đảm bảo chỉ các cặp có khoảng cách nhỏ hơn hoặc bằng ngưỡng mới được giữ lại, loại bỏ các cặp có khoảng cách quá xa dù có thể vượt qua ratio test.

---

## 2. Các bước thực hiện (Execution Steps)
1. Tạo cặp descriptor có khoảng cách Hamming 16, 32, 64, 128.
2. Chạy matching với max_dist = 32 và max_dist = 64.
3. Kiểm tra danh sách kết quả.

---

## 3. Kết quả mong đợi (Expect)
- max_dist = 32 chỉ giữ lại match có khoảng cách <= 32.
- max_dist = 64 chỉ giữ lại match có khoảng cách <= 64.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage4-10: test_max_distance_study... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
