# Test Case: TC-Stage5-07 - Tinh chỉnh ma trận trên toàn bộ inliers

- **Mã kiểm thử:** TC-Stage5-07
- **Stage:** Stage 5 (Homography Estimation)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Codex (chạy tự động; thành viên nhóm xác nhận khi nộp)
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [ ] Chưa thực hiện | [ ] PASS | [ ] FAIL | [x] Bỏ qua (Skipped)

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
- **Trạng thái thực tế:** Bỏ qua (Skipped)
- **Môi trường:** Linux-7.0.0-38-generic-x86_64-with-glibc2.43; V0 CPU, chạy local.
- **Lý do bỏ qua (Rationale):**
  - **Thuật toán được lựa chọn cho đồ án:** Đồ án thống nhất lựa chọn biến thể RANSAC chuẩn gốc (minimal 4-point sample consensus) làm thuật toán chính thức xuyên suốt từ baseline V0 đến các phiên bản song song hóa tiếp theo. Sau khi tìm được tập consensus lớn nhất, ma trận Homography tương ứng với mẫu 4 điểm tối ưu được sử dụng trực tiếp cho toàn bộ pipeline.
  - **Không áp dụng bước refinement:** Bước tinh chỉnh ma trận bổ sung (refit / overdetermined DLT trên toàn bộ inliers) thuộc một biến thể thuật toán khác không được nhóm lựa chọn triển khai. Do các phiên bản tối ưu hóa tiếp theo (Vx) sẽ tập trung tăng tốc song song thuật toán đã chọn thay vì thay đổi luồng thuật toán, bước refinement không thuộc phạm vi đồ án.
  - **Thống nhất nhóm & Leader:** Sau khi trao đổi và có sự đồng ý của Nhóm trưởng (Leader), nhóm thống nhất bỏ qua test case TC-Stage5-07 và đóng issue liên quan dưới dạng "Won't fix / By Design". Toàn bộ 15/15 unit test của `test_stage5` và 15 test case còn lại trong master test suite đều đạt PASS, đảm bảo tính đúng đắn cho thuật toán đã chọn.
- **Log quan sát ban đầu khi chạy kiểm thử:**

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
- **Nhận xét / Kết luận:** Test case bị bỏ qua theo quyết định thiết kế đã thống nhất; không can thiệp sửa đổi thuật toán V0 hiện tại.

- **GitHub Issue:** [#4](https://github.com/Taylor3691/parallel-programing/issues/4) — Quyết định bỏ qua (skip) cho bản baseline V0 theo thống nhất với Leader.
