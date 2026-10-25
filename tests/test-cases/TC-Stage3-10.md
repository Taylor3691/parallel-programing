# Test Case: TC-Stage3-10 - Kiểm tra các trường hợp biên: ảnh đồng nhất, ảnh không có keypoint, keypoint ngoài ảnh

- **Mã kiểm thử:** TC-Stage3-10
- **Stage:** Stage 3 (BRIEF Description)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P2 - Trung bình
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra độ bền vững (robustness) của thuật toán Stage 3 trước các trường hợp biên: ảnh đồng nhất (tất cả pixel bằng nhau), danh sách keypoint đầu vào rỗng, và tọa độ keypoint nằm hoàn toàn ngoài ảnh.

---

## 2. Các bước thực hiện (Execution Steps)
1. Trường hợp 1: Ảnh đồng nhất cường độ 128. Tính descriptor cho 1 keypoint.
2. Trường hợp 2: Stage3Input có danh sách keypoint rỗng.
3. Trường hợp 3: Keypoint có tọa độ âm (-10, -10) hoặc vượt quá kích thước ảnh (200, 200).
4. Thực thi Stage 3 trên từng trường hợp.

---

## 3. Kết quả mong đợi (Expect)
- Trường hợp 1: Vì mọi pixel bằng nhau nên I(p) < I(q) luôn false -> toàn bộ 256 bits của descriptor đều bằng 0 (words = {0, ..., 0}).
- Trường hợp 2: Trả về Stage3Output rỗng an toàn, không crash.
- Trường hợp 3: Các điểm ngoài ảnh bị loại bỏ an toàn, không có lỗi segfault.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage3-10: test_edge_cases... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
