# Stage 3 — Feature Description (BRIEF-256)

- **Thư mục:** `src/3-description/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `descriptor_bits = 256` (8 từ `uint32_t`), `patch_radius = 15` (patch $31\times 31$), `use_keypoint_angle = false`, `pattern_seed = 0x42524945u` (Irwin-Hall $n = 4$), `border_mode = BriefBorderMode::Reject`.
- **Tiêu chí nghiệm thu (V1+ vs V0):** Trên cùng tập keypoints đầu vào, descriptor khớp **100% bit-for-bit** và đúng tuyệt đối `skipped_border_keypoints`.

## Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-10-24` | Lê Đức Thành, Hoàng Ngọc | `baseline` | Duyệt tuần tự từng keypoint, cấp phát vector mẫu tạm 256 phần tử và so sánh từng bit trên CPU | Cài đặt tuần tự C++17 (`V0-BRIEF-algorithm.cpp`) làm reference | `24.63 ms` / `30.34 ms` / `40.91 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `2026-11-30` | Lê Đức Thành (23120165) | `feat/v1-stage3` | ~10.000 keypoints (A+B) mô tả độc lập nhau; đo trên **NVIDIA GeForce GTX 1650 (`sm_75`, 3.6 GB)** trên `datasets/processed` *(cùng máy V0: `32.62 / 42.55 / 46.54 ms`)* | Basic CUDA: 1D Grid (`block = 256`), 1 thread/keypoint (`v1_brief_describe_kernel`), pattern ở global memory, đóng gói 8 từ `uint32_t` trong thanh ghi | Kernel: `0.41` / `0.69` / `2.16 ms` · Xfer: `0.74` / `1.44` / `3.44 ms` · Total: `1.15` / `2.13` / `5.59 ms` | Kernel: `79.41×` / `61.24×` / `21.58×` · Total: `28.29×` / `19.93×` / `8.32×` | `—` | **100% bit-exact** (15/15 cặp chuẩn + border/NaN/angle) | Done |
| **V2** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V1: lặp lại đọc `d_pattern` 256 cặp từ global memory)* | Chuyển 256 cặp `DeviceBriefPair` vào `__constant__` memory (broadcast 1 chu kỳ) + Device-Resident | `TBD` | `TBD` | `TBD` | `TBD` | Planned |
| **V3** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V2)* | Xuất descriptor theo layout **SoA coalesced** trực tiếp cho Stage 4 + chạy song song Ảnh A & B trên 2 CUDA Streams | `TBD` | `TBD` | `TBD` | `TBD` | Planned |

## Quy ước cập nhật
- Mốc thời gian V0 là trung bình 5 cặp `standard` trong `output/v0/` (đã loại trừ Disk I/O).
- Khi đo phiên bản GPU, ghi rõ **GPU Device**, tách bạch `kernel_ms` và `transfer_ms`, và lưu bằng chứng `nsys`/`ncu`.
- Nếu một ý tưởng tối ưu cho kết quả **chậm hơn** bản trước, vẫn ghi nhận đầy đủ vào bảng và giải thích nguyên nhân.
