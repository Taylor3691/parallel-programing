# Test Case: TC-Stage6-10 - Tịnh tiến, co giãn và quay góc nhỏ

- **Mã kiểm thử:** TC-Stage6-10
- **Stage:** Stage 6 (Warping & Blending)
- **Hạng mục kiểm tra:** Tham số
- **Độ ưu tiên:** P1 - Cao
- **Người thực hiện:** Codex (chạy tự động; thành viên nhóm xác nhận khi nộp)
- **Ngày kiểm thử:** 2026-10-25
- **Trạng thái:** [ ] Chưa thực hiện | [ ] PASS | [x] FAIL

---

## 1. Mô tả (Description)
Canvas và mask với hình học biết trước; bất biến khi nhân H với hằng số.

- **Điều kiện tiên quyết:** Repository có source hiện tại, CMake >=3.16, compiler C++17 và Python 3. Stage 6 CLI cần Pillow (`python -m pip install pillow`). Chạy lệnh tại thư mục gốc repository. Test V0 chạy trên CPU.
- **Dữ liệu đầu vào:** Ảnh màu hằng 5x4; translation (2,1),(-2,-1),(10,0); scale=2; rotation=0.12 rad và -1e-20*H.
- **Source kiểm thử:** `tests/stage6/test_stage6_master.cpp::geometry`. Runner giữ stdout/stderr, exit code và timeout từng process.

---

## 2. Các bước thực hiện (Execution Steps)
1. Chuẩn bị input/config được mô tả ở trên; fixture C++ tự sinh dữ liệu tất định. Các case CLI lấy input từ demo/dataset như đã ghi.
2. Build và chạy riêng case này:

   ```bash
   python tests/run_stage_tests.py --stage 6 --case 10 --update-reports
   ```

3. Runner gọi executable tương ứng, kiểm tra các điều kiện trong source, rồi ghi log/artifacts vào một thư mục lượt chạy mới dưới `output/stage6/testing/`.
4. Đối chiếu mục Expect bên dưới với log và artifacts; xem `output/stage6/testing/colab_cpu/results.json` để có command, working directory, môi trường và SHA-256 source. Thời gian process trong báo cáo không thay thế timing thuật toán.

---

## 3. Kết quả mong đợi (Expect)
- Translation cho canvas (5+|tx|) x (4+|ty|); scale canvas=9x7 không có lỗ; quay origin=(-1,0), canvas=6x5 và mask khớp inverse lượng giác; cH cùng ảnh/mask.
- Case phải kết thúc trong timeout; nếu assertion/parse/CLI thất bại thì ghi FAIL cùng stdout/stderr, không đổi thành PASS.

---

## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** FAIL
- **Môi trường:** Linux-6.6.122+-x86_64-with-glibc2.39; V0 CPU, Google Colab (runtime CPU), trước bản sửa Stage 6.
- **Phiên bản:** source upload từ commit nền `b129e850b1eab3c6c71b8d66be7e2b3dd85c27a2` (xác định bằng SHA-256) và manifest SHA-256 trong `output/stage6/testing/colab_cpu/results.json`.
- **Thời gian chạy case:** 2.023 ms (gồm process/I/O; khác timing thuật toán).
- **Log đầu ra / Quan sát:**

```text
$ /content/parallel-programing/build/stage56-testing/test_stage6_master 10 /content/parallel-programing/output/stage6/testing/20261025T120543699455Z/TC-Stage6-10
exit_code=1
T=(2,1): canvas=7x5, kỳ vọng=7x5
T=(-2,-1): canvas=7x5, kỳ vọng=7x5
T=(10,0): canvas=15x5, kỳ vọng=15x4
Scale=2, quay 0.12 rad và cH đạt; canvas tịnh tiến đã ghi ở trên
[FAIL] Canvas tịnh tiến có hàng/cột thừa do làm tròn


[FAIL] RuntimeError: Exit code 1, kỳ vọng 0
```

- **File kết quả sinh ra:**
  - `output/stage6/testing/20261025T120543699455Z/TC-Stage6-10/log.txt`
- **Nhận xét / Lỗi phát hiện:** Xem log FAIL; chưa sửa source thuật toán trong task kiểm thử.

- **GitHub Issue:** [#6](https://github.com/Taylor3691/parallel-programing/issues/6) — đã mở kèm bằng chứng và gán người phụ trách.
