# Test Case: TC-Stage5-06 - Sai số reprojection và đếm inliers

- **Mã kiểm thử:** TC-Stage5-06
- **Stage:** Stage 5 (Homography Estimation)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Codex (chạy tự động; thành viên nhóm xác nhận khi nộp)
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
V0__homography_compute_error và V0__homography_count_inliers dùng khoảng cách Euclid và ngưỡng inclusive.

- **Điều kiện tiên quyết:** Repository có source hiện tại, CMake >=3.16, compiler C++17 và Python 3. Stage 6 CLI cần Pillow (`python -m pip install pillow`). Chạy lệnh tại thư mục gốc repository. Test V0 chạy trên CPU.
- **Dữ liệu đầu vào:** H=I; ba cặp có sai số 0,5,10 px; ngưỡng 5 và 4.99 px; vector inlier có dữ liệu cũ.
- **Source kiểm thử:** `tests/stage5/test_stage5_master.cpp::errors`. Runner giữ stdout/stderr, exit code và timeout từng process.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị input/config được mô tả ở trên; fixture C++ tự sinh dữ liệu tất định. Các case CLI lấy input từ demo/dataset như đã ghi.
2. Build và chạy riêng case này:

   ```bash
   python tests/run_stage_tests.py --stage 5 --case 6 --update-reports
   ```

3. Runner gọi executable tương ứng, kiểm tra các điều kiện trong source, rồi ghi log/artifacts vào một thư mục lượt chạy mới dưới `output/stage5/testing/`.
4. Đối chiếu mục Expect bên dưới với log và artifacts; xem `output/stage5/testing/colab_cpu/results.json` để có command, working directory, môi trường và SHA-256 source. Thời gian process trong báo cáo không thay thế timing thuật toán.

---

## 3. Kết quả mong đợi (Expect)
- Ngưỡng 5 -> indices [0,1], mean=2.5; ngưỡng 4.99 -> [0]; vector cũ được xóa.
- Case phải kết thúc trong timeout; nếu assertion/parse/CLI thất bại thì ghi FAIL cùng stdout/stderr, không đổi thành PASS.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Môi trường:** Linux-6.6.122+-x86_64-with-glibc2.39; V0 CPU, Google Colab (runtime CPU), trước bản sửa Stage 6.
- **Phiên bản:** source upload từ commit nền `b129e850b1eab3c6c71b8d66be7e2b3dd85c27a2` (xác định bằng SHA-256) và manifest SHA-256 trong `output/stage5/testing/colab_cpu/results.json`.
- **Thời gian chạy case:** 1.914 ms (gồm process/I/O; khác timing thuật toán).
- **Log đầu ra / Quan sát:**

```text
$ /content/parallel-programing/build/stage56-testing/test_stage5_master 6 /content/parallel-programing/output/stage5/testing/20261025T120529866685Z/TC-Stage5-06
exit_code=0
Sai số [0,5,10]; ngưỡng 5 -> indices [0,1], mean=2.5
[PASS] TC 6

```

- **File kết quả sinh ra:**
  - `output/stage5/testing/20261025T120529866685Z/TC-Stage5-06/log.txt`
- **Nhận xét / Lỗi phát hiện:** Không phát hiện lỗi trong phạm vi case này.
