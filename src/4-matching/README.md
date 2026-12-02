# Stage 4 — Feature Matching (Brute-Force Hamming & Lowe's Ratio Test)

- **Thư mục:** `src/4-matching/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `ratio_threshold = 0.75f`, `max_hamming_distance = 256`, `cross_check = false`, `sort_by_distance = true`.
- **Tiêu chí nghiệm thu (V1+ vs V0):** Trên cùng tập descriptors đầu vào, khớp **100%** số lượng match, cặp `(index_a, index_b)`, `distance` và `ratio`.

## Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-10-24` | Hoàng Ngọc | `baseline` | 2 vòng lặp lồng nhau $O(N_A \times N_B)$ (~25 triệu cặp so sánh Hamming 256-bit) | Cài đặt tuần tự C++17 (`V0-bruteforce.cpp`, `V0-hamming-distance.cpp`) làm reference | `192.77 ms` / `230.49 ms` / `323.66 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `2026-11-30` | Hoàng Minh Trung (23122014) | `feat/v1-stage4` | 25 triệu phép so sánh độc lập giữa từng query $i \in A$ và toàn bộ tập $B$; đo rời (`test_v1_stage4`) trên **Tesla T4 (`sm_75`, Colab)** trên `datasets/processed` *(V0 cùng phiên Colab: `473.20 / 464.93 / 591.94 ms`)* | Basic CUDA: 1D Grid (`block = 256`), 1 thread/query A (`v1_matching_bruteforce_kernel`, gộp Hamming + tìm best/second-best + ratio test), đọc `d_descB` từ global memory + **`__popc(a ^ b)`**; `v1_matching_crosscheck_kernel` khi `cross_check`; nén kết quả + `std::sort` trên Host (giữ đúng thứ tự tie như V0) | Compute (kernel + nén/sort Host): `1.21` / `1.34` / `1.58 ms` · Xfer: `0.13` / `0.15` / `0.17 ms` · Total: `1.34` / `1.49` / `1.75 ms` | Compute: `390.47×` / `347.63×` / `375.29×` · Total: `352.47×` / `313.07×` / `338.32×` | `—` | **100% exact** (5 cặp × 3 độ phân giải, `cross_check` false/true + synthetic + biên) | Done |
| **V1 (Full Pipeline)** | `2026-12-02` | Nhóm 03 | `c0bc3b1` | Đo đồng bộ toàn pipeline `./stitch` trên **Google Colab Tesla T4 (`sm_75`)** & **RTX 4050 (`sm_89`)** (`datasets/processed`, 5 cặp `standard`). `nsys` trên T4 (4K): `v1_matching_bruteforce_kernel` chỉ chiếm `1.0%` GPU kernel time (`1.05 ms/run`), đạt speedup cao nhất toàn pipeline nhờ `__popc` | Tích hợp vào `V1PipelineRunner` (`--version 1`), giữ nguyên 100% tham số V0 (xem bảng đối chiếu đa GPU bên dưới) | **T4:** Compute `0.72 / 0.86 / 0.90 ms` · Xfer `0.11 / 0.13 / 0.15 ms` · Total `0.83 / 0.98 / 1.05 ms` *(RTX 4050: Total `0.69 / 0.75 / 0.75 ms`)* | **T4:** Compute `544.65× / 511.57× / 656.14×` · Total `470.42× / 445.27× / 561.61×` *(RTX 4050: Total `250.05× / 272.95× / 417.05×`)* | `—` | Số matches khớp ~100% V0 trên 15/15 cặp `standard` | Done |
| **V2** | `TBD` | `TBD` | `TBD` | *(Bằng chứng V1 `nsys`: giữ descriptor trực tiếp trên VRAM giúp loại bỏ hoàn toàn H2D/D2H & host repacking giữa Stage 3→4→5)* | Device-Resident VRAM (nhận trực tiếp descriptor từ Stage 3, không copy về Host) | `TBD` | `TBD` | `TBD` | `TBD` | Planned |
| **V3** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V2: global memory bandwidth / uncoalesced AoS)* | **Shared-Memory Tiling** nạp từng block descriptor B dùng chung + **Coalesced SoA layout** + loop unrolling 8 words | `TBD` | `TBD` | `TBD` | `TBD` | Planned |

## Tổng hợp Các Lần Đo V0 vs V1 (`datasets/processed`, TB 5 cặp `standard`, 1 warm-up + 5 timed runs)

| Thiết bị GPU / Chế độ đo | V0 CPU (`S / M / L`) | V1 Compute (`S / M / L`) | Chi tiết Sub-step V1 (`S / M / L`) | V1 Transfer (`S / M / L`) | V1 Compute+Xfer (`S / M / L`) | Speedup Compute | Speedup Comp+Xfer |
|---|---|---|---|---|---|---|---|
| **Google Colab Tesla T4 (`sm_75`, 14.6 GB)** · `./stitch` full pipeline | `389.52 / 437.91 / 588.13 ms` | `0.72 / 0.86 / 0.90 ms` | Hamming+NN: `0.64 / 0.77 / 0.79` · Filter/Sort: `0.07 / 0.08 / 0.11 ms` | `0.11 / 0.13 / 0.15 ms` | `0.83 / 0.98 / 1.05 ms` | `544.65× / 511.57× / 656.14×` | `470.42× / 445.27× / 561.61×` |
| **RTX 4050 Laptop GPU (`sm_89`, 6.0 GB)** · `./stitch` full pipeline | `172.46 / 205.52 / 313.21 ms` | `0.57 / 0.64 / 0.61 ms` | Hamming+NN: `0.52 / 0.58 / 0.56` · Filter/Sort: `0.04 / 0.06 / 0.06 ms` | `0.12 / 0.12 / 0.14 ms` | `0.69 / 0.75 / 0.75 ms` | `303.33× / 322.45× / 511.47×` | `250.05× / 272.95× / 417.05×` |
| **Google Colab Tesla T4 (`sm_75`)** · `test_v1_stage4` rời | `473.20 / 464.93 / 591.94 ms` | `1.21 / 1.34 / 1.58 ms` | *(Kernel + nén/sort Host)* | `0.13 / 0.15 / 0.17 ms` | `1.34 / 1.49 / 1.75 ms` | `390.47× / 347.63× / 375.29×` | `352.47× / 313.07× / 338.32×` |

## Quy ước cập nhật
- Mốc thời gian V0 là trung bình 5 cặp `standard` trong `output/v0/` (đã loại trừ Disk I/O).
- Khi đo phiên bản GPU, ghi rõ **GPU Device**, tách bạch `kernel_ms` và `transfer_ms`, và lưu bằng chứng `nsys`/`ncu`.
- Nếu một ý tưởng tối ưu cho kết quả **chậm hơn** bản trước, vẫn ghi nhận đầy đủ vào bảng và giải thích nguyên nhân.
