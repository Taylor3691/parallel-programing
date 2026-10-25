# Test Case: TC-Stage5-03 - Lấy mẫu 4 điểm phân biệt bằng LCG

- **Mã kiểm thử:** TC-Stage5-03
- **Stage:** Stage 5 (Homography Estimation)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Codex (chạy tự động; thành viên nhóm xác nhận khi nộp)
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
V0__homography_sample_4_points với tiền điều kiện n>=4, chỉ số trong phạm vi và seed tất định.

- **Điều kiện tiên quyết:** Repository có source hiện tại, CMake >=3.16, compiler C++17 và Python 3. Stage 6 CLI cần Pillow (`python -m pip install pillow`). Chạy lệnh tại thư mục gốc repository. Test V0 chạy trên CPU.
- **Dữ liệu đầu vào:** n=4,5,40,101; 200 mẫu mỗi n; hai trạng thái RNG cùng seed 42.
- **Source kiểm thử:** `tests/stage5/test_stage5_master.cpp::sampling`. Runner giữ stdout/stderr, exit code và timeout từng process.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị input/config được mô tả ở trên; fixture C++ tự sinh dữ liệu tất định. Các case CLI lấy input từ demo/dataset như đã ghi.
2. Build và chạy riêng case này:

   ```bash
   python tests/run_stage_tests.py --stage 5 --case 3 --update-reports
   ```

3. Runner gọi executable tương ứng, kiểm tra các điều kiện trong source, rồi ghi log/artifacts vào một thư mục lượt chạy mới dưới `output/stage5/testing/`.
4. Đối chiếu mục Expect bên dưới với log và artifacts; xem `output/stage5/testing/colab_cpu/results.json` để có command, working directory, môi trường và SHA-256 source. Thời gian process trong báo cáo không thay thế timing thuật toán.

---

## 3. Kết quả mong đợi (Expect)
- Mỗi mẫu gồm 4 chỉ số khác nhau trong [0,n); hai chuỗi giống nhau; RNG tiến triển với n>4. Không gọi helper với n<4 vì API yêu cầu tối thiểu 4 điểm.
- Case phải kết thúc trong timeout; nếu assertion/parse/CLI thất bại thì ghi FAIL cùng stdout/stderr, không đổi thành PASS.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Môi trường:** Linux-6.6.122+-x86_64-with-glibc2.39; V0 CPU, Google Colab (runtime CPU), trước bản sửa Stage 6.
- **Phiên bản:** source upload từ commit nền `b129e850b1eab3c6c71b8d66be7e2b3dd85c27a2` (xác định bằng SHA-256) và manifest SHA-256 trong `output/stage5/testing/colab_cpu/results.json`.
- **Thời gian chạy case:** 2.290 ms (gồm process/I/O; khác timing thuật toán).
- **Log đầu ra / Quan sát:**

```text
$ /content/parallel-programing/build/stage56-testing/test_stage5_master 3 /content/parallel-programing/output/stage5/testing/20261025T120529866685Z/TC-Stage5-03
exit_code=0
800 mẫu hợp lệ; cùng seed cho cùng chuỗi
[PASS] TC 3

```

- **File kết quả sinh ra:**
  - `output/stage5/testing/20261025T120529866685Z/TC-Stage5-03/log.txt`
- **Nhận xét / Lỗi phát hiện:** Không phát hiện lỗi trong phạm vi case này.
