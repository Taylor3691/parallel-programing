# Test Case: TC-Stage4-11 - Kiểm tra trường hợp biên: Self-matching (ảnh so khớp với chính nó -> khoảng cách = 0)

- **Mã kiểm thử:** TC-Stage4-11
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra trường hợp biên tự so khớp (self-matching): ảnh A so khớp với chính ảnh A. Mọi keypoint i của ảnh A phải khớp hoàn hảo với chính keypoint i của ảnh A với khoảng cách Hamming bằng chính xác 0.

---

## 2. Các bước thực hiện (Execution Steps)
1. Tạo Stage4Input với descriptors_b giống hệt descriptors_a (5 keypoints).
2. Thực thi matching với ratio_threshold = 1.0, cross_check = true.
3. Kiểm tra danh sách kết quả matches.

---

## 3. Kết quả mong đợi (Expect)
- Số lượng matches == 5.
- Mỗi match có index_a == index_b.
- Khoảng cách Hamming distance == 0 cho toàn bộ 5 cặp.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage4-11: test_self_matching_edge_case... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
