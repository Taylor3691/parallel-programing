# Test Case: TC-Stage3-01 - Kiểm tra tính tất định của bước sinh mẫu kiểm thử nhị phân (generate_pattern) qua seed

- **Mã kiểm thử:** TC-Stage3-01
- **Stage:** Stage 3 (BRIEF Description)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra tính tất định của thuật toán sinh 256 cặp điểm kiểm thử BRIEF trong patch 31x31 (R = 15). Khi sử dụng cùng một pattern_seed (0x42524945), toàn bộ tọa độ tương đối (p_x, p_y) và (q_x, q_y) của 256 cặp kiểm thử phải hoàn toàn đồng nhất 100% qua nhiều lần gọi độc lập.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo 2 cấu hình BriefConfig với cùng pattern_seed = 0x42524945, descriptor_bits = 256, patch_radius = 15.
2. Gọi hàm V0__description_generate_pattern(cfg1) để thu được pattern1.
3. Gọi hàm V0__description_generate_pattern(cfg2) để thu được pattern2.
4. So sánh từng cặp tọa độ (p1, p2) giữa pattern1 và pattern2.

---

## 3. Kết quả mong đợi (Expect)
- pattern1.test_pairs.size() == 256.
- Mọi cặp điểm i từ 0 đến 255: pattern1.test_pairs[i].p1 == pattern2.test_pairs[i].p1 và pattern1.test_pairs[i].p2 == pattern2.test_pairs[i].p2.
- Tính tất định đạt 100%.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage3-01: test_pattern_generation_determinism... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
