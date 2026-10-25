# Test Case: TC-Stage5-16 - Xuất JSON/CSV và suite Stage 5 cũ

- **Mã kiểm thử:** TC-Stage5-16
- **Stage:** Stage 5 (Homography Estimation)
- **Hạng mục kiểm tra:** CLI / Test Suite
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Codex (chạy tự động; thành viên nhóm xác nhận khi nộp)
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
saveToJson/saveToCsv, parse roundtrip bằng Python và chạy executable test_stage5 cũ không sửa source.

- **Điều kiện tiên quyết:** Repository có source hiện tại, CMake >=3.16, compiler C++17 và Python 3. Stage 6 CLI cần Pillow (`python -m pip install pillow`). Chạy lệnh tại thư mục gốc repository. Test V0 chạy trên CPU.
- **Dữ liệu đầu vào:** 40 cặp translation (12,-7); xuất result.json/result.csv; legacy chạy trong working directory riêng có build/.
- **Source kiểm thử:** `tests/stage5/test_stage5_master.cpp::exports`. Runner giữ stdout/stderr, exit code và timeout từng process.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị input/config được mô tả ở trên; fixture C++ tự sinh dữ liệu tất định. Các case CLI lấy input từ demo/dataset như đã ghi.
2. Build và chạy riêng case này:

   ```bash
   python tests/run_stage_tests.py --stage 5 --case 16 --update-reports
   ```

3. Runner gọi executable tương ứng, kiểm tra các điều kiện trong source, rồi ghi log/artifacts vào một thư mục lượt chạy mới dưới `output/stage5/testing/`.
4. Đối chiếu mục Expect bên dưới với log và artifacts; xem `output/stage5/testing/colab_cpu/results.json` để có command, working directory, môi trường và SHA-256 source. Thời gian process trong báo cáo không thay thế timing thuật toán.

---

## 3. Kết quả mong đợi (Expect)
- JSON đúng H 3x3, 40 inliers, error, timing; CSV gồm header ma trận + một hàng rồi cột inlier_index; cả hai khớp truth trong 1e-4; suite cũ exit=0. Đường dẫn cha không tồn tại phải báo false.
- Case phải kết thúc trong timeout; nếu assertion/parse/CLI thất bại thì ghi FAIL cùng stdout/stderr, không đổi thành PASS.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Môi trường:** Linux-6.6.122+-x86_64-with-glibc2.39; V0 CPU, Google Colab (runtime CPU), trước bản sửa Stage 6.
- **Phiên bản:** source upload từ commit nền `b129e850b1eab3c6c71b8d66be7e2b3dd85c27a2` (xác định bằng SHA-256) và manifest SHA-256 trong `output/stage5/testing/colab_cpu/results.json`.
- **Thời gian chạy case:** 17.510 ms (gồm process/I/O; khác timing thuật toán).
- **Log đầu ra / Quan sát:**

```text
$ /content/parallel-programing/build/stage56-testing/test_stage5_master 16 /content/parallel-programing/output/stage5/testing/20261025T120529866685Z/TC-Stage5-16
exit_code=0
Đã xuất ma trận, inliers và timing để kiểm tra roundtrip
[PASS] TC 16


$ /content/parallel-programing/build/stage56-testing/test_stage5
exit_code=0
======================================================
     Running Stage 5 (RANSAC Homography V0) Tests     
======================================================
[RUN] test_homography_identity... [PASS]
[RUN] test_dlt_pure_translation... [PASS]
[RUN] test_dlt_affine_scale_rotation... [PASS]
[RUN] test_dlt_projective_warp... [PASS]
[RUN] test_collinear_point_detection... [PASS]
[RUN] test_ransac_clean_data... [PASS]
[RUN] test_ransac_heavy_outliers... [PASS]
[RUN] test_determinism_across_runs... [PASS]
[RUN] test_polymorphic_service_controller... [PASS]
[RUN] test_object_contracts... [PASS]
[RUN] test_config_io... [PASS]
[RUN] test_output_serialization... [PASS]
[RUN] test_generate_worked_example...
  -> Generated worked example artifacts in output/
 [PASS]
[RUN] test_coordinate_normalization_matrix... [PASS]
[RUN] test_dlt_large_coordinates_4k_stability... [PASS]
======================================================
Summary: 15/15 tests passed.
======================================================


JSON/CSV đã parse và khớp ground truth; suite Stage 5 cũ chạy thành công.
```

- **File kết quả sinh ra:**
  - `output/stage5/testing/20261025T120529866685Z/TC-Stage5-16/legacy/output/stage5_example.json`
  - `output/stage5/testing/20261025T120529866685Z/TC-Stage5-16/legacy/output/stage5_matches.csv`
  - `output/stage5/testing/20261025T120529866685Z/TC-Stage5-16/log.txt`
  - `output/stage5/testing/20261025T120529866685Z/TC-Stage5-16/result.csv`
  - `output/stage5/testing/20261025T120529866685Z/TC-Stage5-16/result.json`
- **Nhận xét / Lỗi phát hiện:** Không phát hiện lỗi trong phạm vi case này.
