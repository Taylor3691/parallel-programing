# Test Case: TC-Stage4-12 - Kiểm tra trường hợp biên: Tập descriptor rỗng từ 1 hoặc cả 2 ảnh

- **Mã kiểm thử:** TC-Stage4-12
- **Stage:** Stage 4 (Feature Matching)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P2 - Trung bình
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra tính an toàn khi 1 trong 2 ảnh hoặc cả 2 ảnh không có descriptor nào (do không phát hiện được keypoint hoặc bị loại bỏ biên ở Stage 2/3). Đảm bảo thuật toán trả về danh sách match rỗng mà không bị crash hay chia cho 0.

---

## 2. Các bước thực hiện (Execution Steps)
1. Trường hợp 1: Cả tập A và B đều rỗng.
2. Trường hợp 2: Tập A có 1 phần tử, tập B rỗng.
3. Trường hợp 3: Tập A rỗng, tập B có 1 phần tử.
4. Thực thi matching trên từng trường hợp.

---

## 3. Kết quả mong đợi (Expect)
- Cả 3 trường hợp đều trả về Stage4Output với matches.empty() == true.
- Không xảy ra lỗi ngoại lệ, phân đoạn bộ nhớ (segfault) hay chia cho 0.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage4-12: test_empty_descriptor_sets_edge_case... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
