# Test Case: TC-Stage5-11 - Tham số RANSAC, seed và cấu hình không hợp lệ

- **Mã kiểm thử:** TC-Stage5-11
- **Stage:** Stage 5 (Homography Estimation)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Codex (chạy tự động; thành viên nhóm xác nhận khi nộp)
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [ ] Chưa thực hiện | [ ] PASS | [x] FAIL

---

## 1. Mô tả (Description)
Khảo sát iterations/threshold/seed và validation qua constructor/overload cấu hình.

- **Điều kiện tiên quyết:** Repository có source hiện tại, CMake >=3.16, compiler C++17 và Python 3. Stage 6 CLI cần Pillow (`python -m pip install pillow`). Chạy lệnh tại thư mục gốc repository. Test V0 chạy trên CPU.
- **Dữ liệu đầu vào:** 9 tổ hợp iterations=100/1000/2000 và threshold=1/3/5; gọi hai lần cùng seed. Thêm sai số 0.5/2/4/6 px và config lỗi override iterations=0, threshold=-1, constructor threshold=NaN/+Inf; seed=0 đối chiếu fallback 42.
- **Source kiểm thử:** `tests/stage5/test_stage5_master.cpp::parameters`. Runner giữ stdout/stderr, exit code và timeout từng process.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị input/config được mô tả ở trên; fixture C++ tự sinh dữ liệu tất định. Các case CLI lấy input từ demo/dataset như đã ghi.
2. Build và chạy riêng case này:

   ```bash
   python tests/run_stage_tests.py --stage 5 --case 11 --update-reports
   ```

3. Runner gọi executable tương ứng, kiểm tra các điều kiện trong source, rồi ghi log/artifacts vào một thư mục lượt chạy mới dưới `output/stage5/testing/`.
4. Đối chiếu mục Expect bên dưới với log và artifacts; xem `output/stage5/testing/colab_cpu/results.json` để có command, working directory, môi trường và SHA-256 source. Thời gian process trong báo cáo không thay thế timing thuật toán.

---

## 3. Kết quả mong đợi (Expect)
- Cùng seed trùng H/inliers; seed 0 dùng fallback 42; số iterations đúng; các ngưỡng tạo 1/2/3 inliers; config lỗi bị từ chối an toàn. Ghi FAIL nếu override bỏ qua validation.
- Case phải kết thúc trong timeout; nếu assertion/parse/CLI thất bại thì ghi FAIL cùng stdout/stderr, không đổi thành PASS.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** FAIL
- **Môi trường:** Linux-6.6.122+-x86_64-with-glibc2.39; V0 CPU, Google Colab (runtime CPU), trước bản sửa Stage 6.
- **Phiên bản:** source upload từ commit nền `b129e850b1eab3c6c71b8d66be7e2b3dd85c27a2` (xác định bằng SHA-256) và manifest SHA-256 trong `output/stage5/testing/colab_cpu/results.json`.
- **Thời gian chạy case:** 28.530 ms (gồm process/I/O; khác timing thuật toán).
- **Log đầu ra / Quan sát:**

```text
$ /content/parallel-programing/build/stage56-testing/test_stage5_master 11 /content/parallel-programing/output/stage5/testing/20261025T120529866685Z/TC-Stage5-11
exit_code=1
9 cấu hình hợp lệ và seed tái lập đạt; kiểm tra config lỗi:
[FAIL] Chấp nhận override max_iterations=0
[FAIL] Chấp nhận override threshold=-1
Từ chối đúng: constructor max_iterations=0
[FAIL] Chấp nhận constructor threshold=nan
[FAIL] Chấp nhận constructor threshold=inf
[FAIL] Controller chấp nhận 4 cấu hình lỗi


[FAIL] RuntimeError: Exit code 1, kỳ vọng 0
```

- **File kết quả sinh ra:**
  - `output/stage5/testing/20261025T120529866685Z/TC-Stage5-11/log.txt`
- **Nhận xét / Lỗi phát hiện:** Xem log FAIL; chưa sửa source thuật toán trong task kiểm thử.

- **GitHub Issue:** [#5](https://github.com/Taylor3691/parallel-programing/issues/5) — đã mở kèm bằng chứng và gán người phụ trách.
