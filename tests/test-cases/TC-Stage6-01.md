# Test Case: TC-Stage6-01 - Canvas, gốc tọa độ và ma trận tịnh tiến

- **Mã kiểm thử:** TC-Stage6-01
- **Stage:** Stage 6 (Warping & Blending)
- **Hạng mục kiểm tra:** Các bước hoạt động
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Codex (chạy tự động; thành viên nhóm xác nhận khi nộp)
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [ ] Chưa thực hiện | [x] PASS | [ ] FAIL

---

## 1. Mô tả (Description)
V0__warping_blending_warp: floor minima, ceil maxima, +1 theo tâm pixel.

- **Điều kiện tiên quyết:** Repository có source hiện tại, CMake >=3.16, compiler C++17 và Python 3. Stage 6 CLI cần Pillow (`python -m pip install pillow`). Chạy lệnh tại thư mục gốc repository. Test V0 chạy trên CPU.
- **Dữ liệu đầu vào:** Hai ảnh RGB 4x3; H translation (-2.25,-1.5).
- **Source kiểm thử:** `tests/stage6/test_stage6_master.cpp::canvas`. Runner giữ stdout/stderr, exit code và timeout từng process.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị input/config được mô tả ở trên; fixture C++ tự sinh dữ liệu tất định. Các case CLI lấy input từ demo/dataset như đã ghi.
2. Build và chạy riêng case này:

   ```bash
   python tests/run_stage_tests.py --stage 6 --case 1 --update-reports
   ```

3. Runner gọi executable tương ứng, kiểm tra các điều kiện trong source, rồi ghi log/artifacts vào một thư mục lượt chạy mới dưới `output/stage6/testing/`.
4. Đối chiếu mục Expect bên dưới với log và artifacts; xem `output/stage6/testing/colab_cpu/results.json` để có command, working directory, môi trường và SHA-256 source. Thời gian process trong báo cáo không thay thế timing thuật toán.

---

## 3. Kết quả mong đợi (Expect)
- origin=(-3,-2), T translation (3,2), canvas=7x5; chưa có panorama khi chỉ gọi warp.
- Case phải kết thúc trong timeout; nếu assertion/parse/CLI thất bại thì ghi FAIL cùng stdout/stderr, không đổi thành PASS.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** PASS
- **Môi trường:** Linux-6.6.122+-x86_64-with-glibc2.39; V0 CPU, Google Colab (runtime CPU), trước bản sửa Stage 6.
- **Phiên bản:** source upload từ commit nền `b129e850b1eab3c6c71b8d66be7e2b3dd85c27a2` (xác định bằng SHA-256) và manifest SHA-256 trong `output/stage6/testing/colab_cpu/results.json`.
- **Thời gian chạy case:** 2.932 ms (gồm process/I/O; khác timing thuật toán).
- **Log đầu ra / Quan sát:**

```text
$ /content/parallel-programing/build/stage56-testing/test_stage6_master 1 /content/parallel-programing/output/stage6/testing/20261025T120543699455Z/TC-Stage6-01
exit_code=0
H=(-2.25,-1.5), origin=(-3,-2), canvas=7x5, T=(3,2)
[PASS] TC 1

```

- **File kết quả sinh ra:**
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-01/log.txt`
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-01/mask_a.png`
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-01/mask_b.png`
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-01/stage6.json`
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-01/warped_a.png`
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-01/warped_b.png`
- **Nhận xét / Lỗi phát hiện:** Không phát hiện lỗi trong phạm vi case này.
