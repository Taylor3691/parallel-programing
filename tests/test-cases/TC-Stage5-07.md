# Test Case: TC-Stage5-07 - Tinh chỉnh ma trận trên toàn bộ inliers

- **Mã kiểm thử:** TC-Stage5-07
- **Stage:** Stage 5 (Homography Estimation)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Codex (chạy tự động; thành viên nhóm xác nhận khi nộp)
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [ ] Chưa thực hiện | [ ] PASS | [x] FAIL

---

## 1. Mô tả (Description)
Kiểm tra yêu cầu refit sau consensus của V0__homography_RANSAC; hiện API không công bố hàm refine riêng.

- **Điều kiện tiên quyết:** Repository có source hiện tại, CMake >=3.16, compiler C++17 và Python 3. Stage 6 CLI cần Pillow (`python -m pip install pillow`). Chạy lệnh tại thư mục gốc repository. Test V0 chạy trên CPU.
- **Dữ liệu đầu vào:** 40 cặp translation (12,-7), nhiễu xác định ±0.15 px; seed 42, max_iterations=1. Các chỉ số được lấy mẫu đặt ở bốn góc bao vùng để mô hình không suy biến.
- **Source kiểm thử:** `tests/stage5/test_stage5_master.cpp::refinement`. Runner giữ stdout/stderr, exit code và timeout từng process.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị input/config được mô tả ở trên; fixture C++ tự sinh dữ liệu tất định. Các case CLI lấy input từ demo/dataset như đã ghi.
2. Build và chạy riêng case này:

   ```bash
   python tests/run_stage_tests.py --stage 5 --case 7 --update-reports
   ```

3. Runner gọi executable tương ứng, kiểm tra các điều kiện trong source, rồi ghi log/artifacts vào một thư mục lượt chạy mới dưới `output/stage5/testing/`.
4. Đối chiếu mục Expect bên dưới với log và artifacts; xem `output/stage5/testing/colab_cpu/results.json` để có command, working directory, môi trường và SHA-256 source. Thời gian process trong báo cáo không thay thế timing thuật toán.

---

## 3. Kết quả mong đợi (Expect)
- Có đủ 40 inliers, H trả về vẫn giữ các inlier trong ngưỡng và không tăng tổng sai số quá 1e-4 px; H sau refit phải khác mô hình DLT chỉ dùng 4 điểm nhiễu. Việc H trùng hoàn toàn mô hình minimal là bằng chứng bước refit chưa tác động. Case này phát hiện thiếu refit, không chứng minh một refit bất kỳ là tối ưu.
- Case phải kết thúc trong timeout; nếu assertion/parse/CLI thất bại thì ghi FAIL cùng stdout/stderr, không đổi thành PASS.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** FAIL
- **Môi trường:** Linux-6.6.122+-x86_64-with-glibc2.39; V0 CPU, Google Colab (runtime CPU), trước bản sửa Stage 6.
- **Phiên bản:** source upload từ commit nền `b129e850b1eab3c6c71b8d66be7e2b3dd85c27a2` (xác định bằng SHA-256) và manifest SHA-256 trong `output/stage5/testing/colab_cpu/results.json`.
- **Thời gian chạy case:** 2.326 ms (gồm process/I/O; khác timing thuật toán).
- **Log đầu ra / Quan sát:**

```text
$ /content/parallel-programing/build/stage56-testing/test_stage5_master 7 /content/parallel-programing/output/stage5/testing/20261025T120529866685Z/TC-Stage5-07
exit_code=1
Inliers=40/40; max|H_output-H_4pt|=0
Mean reprojection trước=0.166928, sau=0.166928 px
[FAIL] H output trùng hoàn toàn mô hình 4 điểm; chưa tinh chỉnh trên 40 inliers có nhiễu


[FAIL] RuntimeError: Exit code 1, kỳ vọng 0
```

- **File kết quả sinh ra:**
  - `output/stage5/testing/20261025T120529866685Z/TC-Stage5-07/log.txt`
  - `output/stage5/testing/20261025T120529866685Z/TC-Stage5-07/result.json`
- **Nhận xét / Lỗi phát hiện:** Xem log FAIL; chưa sửa source thuật toán trong task kiểm thử.

- **GitHub Issue:** [#4](https://github.com/Taylor3691/parallel-programing/issues/4) — đã mở kèm bằng chứng và gán người phụ trách.
