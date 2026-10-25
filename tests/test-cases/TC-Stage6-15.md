# Test Case: TC-Stage6-15 - CLI pipeline ảnh thực Stage 1 đến Stage 6

- **Mã kiểm thử:** TC-Stage6-15
- **Stage:** Stage 6 (Warping & Blending)
- **Hạng mục kiểm tra:** CLI
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Codex (chạy tự động; thành viên nhóm xác nhận khi nộp)
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
demo_stage6 <A> <B> <out>, dùng ảnh thật, kiểm tra metadata và artifacts chứ không chỉ exit code.

- **Điều kiện tiên quyết:** Repository có source hiện tại, CMake >=3.16, compiler C++17 và Python 3. Stage 6 CLI cần Pillow (`python -m pip install pillow`). Chạy lệnh tại thư mục gốc repository. Test V0 chạy trên CPU.
- **Dữ liệu đầu vào:** data/processed/small/standard/site_03_pair_01_{left,right}_1280x720.jpg; thêm đường dẫn ảnh A không tồn tại.
- **Source kiểm thử:** `tests/run_stage_tests.py::run_stage (nhánh Stage 6, case 15)`. Runner giữ stdout/stderr, exit code và timeout từng process.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị input/config được mô tả ở trên; fixture C++ tự sinh dữ liệu tất định. Các case CLI lấy input từ demo/dataset như đã ghi.
2. Build và chạy riêng case này:

   ```bash
   python tests/run_stage_tests.py --stage 6 --case 15 --update-reports
   ```

3. Runner gọi executable tương ứng, kiểm tra các điều kiện trong source, rồi ghi log/artifacts vào một thư mục lượt chạy mới dưới `output/stage6/testing/`.
4. Đối chiếu mục Expect bên dưới với log và artifacts; xem `output/stage6/testing/colab_cpu/results.json` để có command, working directory, môi trường và SHA-256 source. Thời gian process trong báo cáo không thay thế timing thuật toán.

---

## 3. Kết quả mong đợi (Expect)
- Đủ 8 file: panorama,warped_a,warped_b,mask_a,mask_b PNG; stage5.json; stage6.json; pipeline_timing.csv. RGB/mask hợp lệ; vùng only-A/B giữ màu, gap đen; >=4 inliers; CSV gồm stage1..6,total; stdout có matches/inliers/error; ảnh thiếu exit=1. Chất lượng seam trên ảnh thật được xem thêm trong notebook, không suy ra từ exit code.
- Case phải kết thúc trong timeout; nếu assertion/parse/CLI thất bại thì ghi FAIL cùng stdout/stderr, không đổi thành PASS.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Môi trường:** Linux-6.6.122+-x86_64-with-glibc2.39; V0 CPU, Google Colab (runtime CPU), trước bản sửa Stage 6.
- **Phiên bản:** source upload từ commit nền `b129e850b1eab3c6c71b8d66be7e2b3dd85c27a2` (xác định bằng SHA-256) và manifest SHA-256 trong `output/stage6/testing/colab_cpu/results.json`.
- **Thời gian chạy case:** 3152.238 ms (gồm process/I/O; khác timing thuật toán).
- **Log đầu ra / Quan sát:**

```text
$ /content/parallel-programing/build/stage56-testing/demo_stage6 /content/parallel-programing/data/processed/small/standard/site_03_pair_01_left_1280x720.jpg /content/parallel-programing/data/processed/small/standard/site_03_pair_01_right_1280x720.jpg /content/parallel-programing/output/stage6/testing/20261025T120543699455Z/TC-Stage6-15
exit_code=0
Matches: 207, inliers: 176, error: 1.34047 px
[Stage6Output] V0 bilinear + feather: 2267x1153, total: 309.365 ms


$ /content/parallel-programing/build/stage56-testing/demo_stage6 /content/parallel-programing/output/stage6/testing/20261025T120543699455Z/TC-Stage6-15/missing_a.png /content/parallel-programing/data/processed/small/standard/site_03_pair_01_right_1280x720.jpg /content/parallel-programing/output/stage6/testing/20261025T120543699455Z/TC-Stage6-15/invalid-input
exit_code=1
Loi: Khong doc duoc hai anh input


Đủ 8 artifacts; PNG/mask/JSON/CSV hợp lệ; đường dẫn ảnh không tồn tại trả exit=1.
```

- **File kết quả sinh ra:**
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-15/log.txt`
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-15/mask_a.png`
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-15/mask_b.png`
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-15/panorama.png`
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-15/pipeline_timing.csv`
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-15/stage5.json`
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-15/stage6.json`
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-15/warped_a.png`
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-15/warped_b.png`
- **Nhận xét / Lỗi phát hiện:** Không phát hiện lỗi trong phạm vi case này.
