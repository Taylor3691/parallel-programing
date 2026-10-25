# Test Case: TC-Stage6-11 - H suy biến và chiếu qua vô cực

- **Mã kiểm thử:** TC-Stage6-11
- **Stage:** Stage 6 (Warping & Blending)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P2 - Trung bình
- **Người thực hiện:** Codex (chạy tự động; thành viên nhóm xác nhận khi nộp)
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
Từ chối ma trận zero, singular, NaN/Inf và đường chân trời bên trong/ở góc nguồn.

- **Điều kiện tiên quyết:** Repository có source hiện tại, CMake >=3.16, compiler C++17 và Python 3. Stage 6 CLI cần Pillow (`python -m pip install pillow`). Chạy lệnh tại thư mục gốc repository. Test V0 chạy trên CPU.
- **Dữ liệu đầu vào:** Ảnh 4x4; 6 ma trận H không hợp lệ; w=x-1.5 và w=x.
- **Source kiểm thử:** `tests/stage6/test_stage6_master.cpp::singular`. Runner giữ stdout/stderr, exit code và timeout từng process.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị input/config được mô tả ở trên; fixture C++ tự sinh dữ liệu tất định. Các case CLI lấy input từ demo/dataset như đã ghi.
2. Build và chạy riêng case này:

   ```bash
   python tests/run_stage_tests.py --stage 6 --case 11 --update-reports
   ```

3. Runner gọi executable tương ứng, kiểm tra các điều kiện trong source, rồi ghi log/artifacts vào một thư mục lượt chạy mới dưới `output/stage6/testing/`.
4. Đối chiếu mục Expect bên dưới với log và artifacts; xem `output/stage6/testing/colab_cpu/results.json` để có command, working directory, môi trường và SHA-256 source. Thời gian process trong báo cáo không thay thế timing thuật toán.

---

## 3. Kết quả mong đợi (Expect)
- Tất cả ném std::invalid_argument có thông báo, không crash hoặc cấp phát canvas vô hạn.
- Case phải kết thúc trong timeout; nếu assertion/parse/CLI thất bại thì ghi FAIL cùng stdout/stderr, không đổi thành PASS.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Môi trường:** Linux-6.6.122+-x86_64-with-glibc2.39; V0 CPU, Google Colab (runtime CPU), trước bản sửa Stage 6.
- **Phiên bản:** source upload từ commit nền `b129e850b1eab3c6c71b8d66be7e2b3dd85c27a2` (xác định bằng SHA-256) và manifest SHA-256 trong `output/stage6/testing/colab_cpu/results.json`.
- **Thời gian chạy case:** 2.047 ms (gồm process/I/O; khác timing thuật toán).
- **Log đầu ra / Quan sát:**

```text
$ /content/parallel-programing/build/stage56-testing/test_stage6_master 11 /content/parallel-programing/output/stage6/testing/20261025T120543699455Z/TC-Stage6-11
exit_code=0
6 ma trận lỗi đều bị từ chối bằng invalid_argument có thông báo
[PASS] TC 11

```

- **File kết quả sinh ra:**
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-11/log.txt`
- **Nhận xét / Lỗi phát hiện:** Không phát hiện lỗi trong phạm vi case này.
