# Test Case: TC-Stage3-08 - Kiểm tra cơ chế loại bỏ góc sát mép biên theo BriefBorderMode::Reject

- **Mã kiểm thử:** TC-Stage3-08
- **Stage:** Stage 3 (BRIEF Description)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra chế độ BriefBorderMode::Reject loại bỏ các keypoint có bán kính patch 15 vượt ra ngoài biên ảnh (x < 15, y < 15, x >= W - 15, y >= H - 15) nhằm ngăn chặn truy cập bộ nhớ ngoài biên ảnh (out-of-bounds read segfault).

---

## 2. Các bước thực hiện (Execution Steps)
1. Tạo ảnh kích thước 50x50.
2. Tạo 4 keypoints tại 4 góc sát biên: (5, 5), (45, 5), (5, 45), (45, 45) và 1 keypoint an toàn ở tâm (25, 25).
3. Thực thi Stage 3 với border_mode = Reject.
4. Kiểm tra số lượng descriptor trả về và số keypoint bị bỏ qua.

---

## 3. Kết quả mong đợi (Expect)
- Chỉ có đúng 1 keypoint ở tâm (25, 25) được trích xuất descriptor.
- 4 keypoint sát biên bị loại bỏ hoàn toàn.
- Không xảy ra lỗi đọc bộ nhớ ngoài biên.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage3-08: test_border_rejection... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
