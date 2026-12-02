# Stage 3 — Feature Description (BRIEF-256)

- **Thư mục:** `src/3-description/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `descriptor_bits = 256` (8 từ `uint32_t`), `patch_radius = 15` (patch $31\times 31$), `use_keypoint_angle = false`, `pattern_seed = 0x42524945u` (Irwin-Hall $n = 4$), `border_mode = BriefBorderMode::Reject`.
- **Tiêu chí nghiệm thu (V1+ vs V0):** Trên cùng tập keypoints đầu vào, descriptor khớp **100% bit-for-bit** và đúng tuyệt đối `skipped_border_keypoints`.

## Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-11-30` | Lê Đức Thành, Hoàng Ngọc | `baseline` | Duyệt tuần tự từng keypoint, cấp phát vector mẫu tạm 256 phần tử và so sánh từng bit trên CPU | Cài đặt tuần tự C++17 (`V0-BRIEF-algorithm.cpp`) làm reference; đo lại cùng máy & `datasets/processed` | `32.62 ms` / `42.55 ms` / `46.54 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `2026-11-30` | Lê Đức Thành (23120165) | `feat/v1-stage3` | ~10.000 keypoints (A+B) mô tả độc lập nhau; PCIe H2D+D2H chiếm >55% tổng thời gian V1 và `large` chịu thêm áp lực L2 từ truy cập lặp `d_pattern`. Đo rời (`test_v1_stage3`) trên **GTX 1650 (`sm_75`)** | Basic CUDA: 1D Grid (`block = 256`), 1 thread/keypoint (`v1_brief_describe_kernel`), pattern ở global memory, đóng gói 8 từ `uint32_t` trong thanh ghi | Kernel: `0.41` / `0.69` / `2.16 ms` · Xfer: `0.74` / `1.44` / `3.44 ms` · Total: `1.15` / `2.13` / `5.59 ms` | Kernel: `79.41×` / `61.24×` / `21.58×` · Total: `28.29×` / `19.93×` / `8.32×` | `—` | **100% bit-exact** (15/15 cặp chuẩn + border/NaN/angle) | Done |
| **V1 (Full Pipeline)** | `2026-12-02` | Nhóm 03 | `c0bc3b1` | Đo đồng bộ toàn pipeline `./stitch` trên **Google Colab Tesla T4 (`sm_75`)** & **RTX 4050 (`sm_89`)** (`datasets/processed`, 5 cặp `standard`). `nsys` trên T4 (4K): `v1_brief_describe_kernel` chỉ chiếm `0.5%` GPU kernel time (`0.25 ms/ảnh`), nhưng H2D+D2H chiếm tới **`90.2%`** tổng thời gian Stage 3 (`3.79 / 4.20 ms` ở `large`) do phải nạp lại ảnh xám từ Host | Tích hợp vào `V1PipelineRunner` (`--version 1`), giữ nguyên 100% tham số V0 (xem bảng đối chiếu đa GPU bên dưới) | **T4:** Kernel `0.38 / 0.40 / 0.41 ms` · Xfer `0.72 / 1.25 / 3.79 ms` · Total `1.09 / 1.65 / 4.20 ms` *(RTX 4050: Total `0.85 / 1.09 / 2.21 ms`)* | **T4:** Kernel `128.03× / 141.16× / 180.02×` · Total `43.96× / 33.91× / 17.62×` *(RTX 4050: Total `28.05× / 26.11× / 16.37×`)* | `—` | Khớp End-to-End 15/15 cặp `standard` | Done |
| **V2** | `TBD` | `TBD` | `TBD` | *(Bằng chứng V1 `nsys`: PCIe transfer chiếm ~90% Stage 3 trên T4 & lặp lại đọc `d_pattern` 256 cặp từ global memory)* | Chuyển 256 cặp `DeviceBriefPair` vào `__constant__` memory (broadcast 1 chu kỳ) + Device-Resident | `TBD` | `TBD` | `TBD` | `TBD` | Planned |
| **V3** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V2)* | Xuất descriptor theo layout **SoA coalesced** trực tiếp cho Stage 4 + chạy song song Ảnh A & B trên 2 CUDA Streams | `TBD` | `TBD` | `TBD` | `TBD` | Planned |

## Tổng hợp Các Lần Đo V0 vs V1 (`datasets/processed`, TB 5 cặp `standard`, 1 warm-up + 5 timed runs)

| Thiết bị GPU / Chế độ đo | V0 CPU (`S / M / L`) | V1 Compute (`S / M / L`) | Chi tiết Sub-step V1 (`S / M / L`) | V1 Transfer (`S / M / L`) | V1 Compute+Xfer (`S / M / L`) | Speedup Compute | Speedup Comp+Xfer |
|---|---|---|---|---|---|---|---|
| **Google Colab Tesla T4 (`sm_75`, 14.6 GB)** · `./stitch` full pipeline | `48.10 / 55.93 / 74.09 ms` | `0.38 / 0.40 / 0.41 ms` | Pattern: `0.03 / 0.03 / 0.03` · Desc: `0.35 / 0.37 / 0.38 ms` | `0.72 / 1.25 / 3.79 ms` | `1.09 / 1.65 / 4.20 ms` | `128.03× / 141.16× / 180.02×` | `43.96× / 33.91× / 17.62×` |
| **RTX 4050 Laptop GPU (`sm_89`, 6.0 GB)** · `./stitch` full pipeline | `23.75 / 28.58 / 36.12 ms` | `0.27 / 0.30 / 0.28 ms` | Pattern: `0.01 / 0.02 / 0.01` · Desc: `0.25 / 0.28 / 0.27 ms` | `0.58 / 0.79 / 1.93 ms` | `0.85 / 1.09 / 2.21 ms` | `88.24× / 94.64× / 129.80×` | `28.05× / 26.11× / 16.37×` |
| **GTX 1650 (`sm_75`, Local)** · `test_v1_stage3` rời | `32.62 / 42.55 / 46.54 ms` | `0.41 / 0.69 / 2.16 ms` | *(256-bit BRIEF trên 2 ảnh)* | `0.74 / 1.44 / 3.44 ms` | `1.15 / 2.13 / 5.59 ms` | `79.41× / 61.24× / 21.58×` | `28.29× / 19.93× / 8.32×` |

## Quy ước cập nhật
- Mốc thời gian V0 & V1 được đo trên cùng máy (CPU + NVIDIA GeForce GTX 1650 `sm_75`) với trung bình 5 cặp `standard` trong `datasets/processed/` (1 warmup + 5 timed runs, đã loại trừ Disk I/O). *(Số liệu midterm cũ trên `data/` trước khi tái tạo dataset là `24.63 / 30.34 / 40.91 ms`.)*
- Khi đo phiên bản GPU, ghi rõ **GPU Device**, tách bạch `kernel_ms` và `transfer_ms`, và lưu bằng chứng `nsys`/`ncu`.
- Nếu một ý tưởng tối ưu cho kết quả **chậm hơn** bản trước, vẫn ghi nhận đầy đủ vào bảng và giải thích nguyên nhân.
