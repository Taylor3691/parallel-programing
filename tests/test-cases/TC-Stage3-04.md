# Test Case: TC-Stage3-04 - Kiểm tra tính toán descriptor 256-bit độc lập (compute_descriptor)

- **Mã kiểm thử:** TC-Stage3-04
- **Stage:** Stage 3 (BRIEF Description)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Lê Đức Thành
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [x] PASS

---

## 1. Mô tả (Description)
Kiểm tra hàm V0__description_compute_descriptor tính toán vector đặc trưng 256-bit cho một keypoint đơn lẻ trên ảnh xám. Đảm bảo cấu trúc BriefDescriptor được đóng gói chính xác thành 8 phần tử uint32_t (tổng 32 bytes).

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo ảnh tổng hợp GrayImage với gradient cường độ sáng tăng dần từ trái sang phải.
2. Đặt keypoint tại vị trí trung tâm (32, 32).
3. Gọi V0__description_compute_descriptor với cấu hình chuẩn 256-bit.
4. Kiểm tra mảng words chứa đúng 8 phần tử uint32_t, đếm số bit 1 và bit 0.

---

## 3. Kết quả mong đợi (Expect)
- BriefDescriptor::kWordCount == 8.
- Mỗi phần tử uint32_t lưu 32 bits.
- Vector descriptor không rỗng và biểu diễn đặc trưng vùng ảnh chuẩn xác.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
```text
[RUN] TC-Stage3-04: test_compute_descriptor... [PASS]
```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi. Thuật toán hoạt động hoàn toàn chính xác theo đúng đặc tả kỹ thuật và đạt 100% tiêu chuẩn đánh giá.
