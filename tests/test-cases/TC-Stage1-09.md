# Test Case: TC-Stage1-09 - Kiểm tra xử lý trường hợp ảnh đầu vào rỗng (Empty Image) và ảnh phẳng đồng nhất

- **Mã kiểm thử:** TC-Stage1-09
- **Stage:** Stage 1 (Preprocessing)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P2
- **Người thực hiện:** Nguyễn Tấn Hùng
- **Ngày kiểm thử:** 2026-10-26
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Kiểm tra khả năng phòng vệ (defensive programming) khi đưa `ColorImage` rỗng ($0 \times 0$) vào các hàm của `V0PreprocessingController`, cũng như kiểm tra tính bất biến của các ảnh phẳng đồng nhất (toàn đen `0`, xám `128`, toàn trắng `255`) sau khi đi qua bộ lọc Gaussian $5 \times 5$.

---

## 2. Các bước thực hiện (Execution Steps)
1. Khởi tạo `ColorImage` rỗng mặc định và truyền vào `V0_grayscale`, `V0_blur`, `V0_grayscaleThenBlur`.
2. Khởi tạo 3 ảnh màu đồng nhất kích thước $32 \times 24$ với $(R, G, B) \in \{(0,0,0), (128,128,128), (255,255,255)\}$.
3. Chạy `V0_grayscaleThenBlur` cho từng ảnh và kiểm tra giá trị mọi pixel trên ảnh đầu ra.

---

## 3. Kết quả mong đợi (Expect)
- Ảnh đầu vào rỗng trả về `Stage1Output` có `getGrayImage().empty() == true`, không phát sinh lỗi bộ nhớ hay chia cho 0.
- Do tổng trọng số nhân Gaussian chuẩn hóa bằng $1.0$, mọi pixel trên các ảnh đồng nhất `0`, `128`, `255` sau khi làm mờ giữ nguyên tuyệt đối giá trị `0`, `128`, `255`.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Log đầu ra / Quan sát:**
  ```text
  [RUN] TC-Stage1-09: test_stage1_empty_and_uniform_images... [PASS]
    + Empty ColorImage (0x0) -> empty GrayImage output safely [OK]
    + Uniform images (val = 0, 128, 255, size 32x24) -> 100% pixels preserved after Gaussian blur [OK]
  ```
- **File kết quả sinh ra (nếu có):** Không yêu cầu file đầu ra đặc biệt.
- **Nhận xét / Lỗi phát hiện (Defects / Issues):** Không phát hiện lỗi.
