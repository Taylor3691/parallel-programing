# Test Case: TC-Stage3-02 - Kiểm tra biến đổi tọa độ mẫu kiểm thử và kiểm tra biên (is_inside_patch)

- **Mã kiểm thử:** TC-Stage3-02
- **Stage:** Stage 3 (BRIEF Description)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra toàn bộ tọa độ các điểm kiểm thử sinh ra đều nằm chặt chẽ trong phạm vi bán kính patch [-R, R] với R = 15 (patch 31x31 pixel). Đồng thời kiểm tra hàm kiểm tra biên V0__is_description_inside_patch trả về đúng giá trị hợp lệ khi keypoint nằm sâu trong ảnh và trả về false khi keypoint nằm sát mép biên.

---

## 2. Các bước thực hiện (Execution Steps)
1. Sinh bộ mẫu pattern với patch_radius = 15.
2. Duyệt qua toàn bộ 256 cặp kiểm thử, kiểm tra |p_x| <= 15, |p_y| <= 15, |q_x| <= 15, |q_y| <= 15.
3. Tạo ảnh kích thước 100x100. Đặt keypoint an toàn tại (50, 50) và keypoint biên tại (10, 10).
4. Gọi V0__is_description_inside_patch cho từng keypoint.

---

## 3. Kết quả mong đợi (Expect)
- Tất cả 256 cặp tọa độ thỏa mãn -15 <= coord <= 15.
- Keypoint tại (50, 50) trả về true.
- Keypoint tại (10, 10) cách mép trái/trên 10 px (< 15 px) trả về false.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage3-02: test_pattern_bounded_offsets... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
