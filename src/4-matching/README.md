# Stage 4 — Feature Matching (Brute-Force Hamming & Lowe's Ratio Test)

- **Thư mục:** `src/4-matching/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `ratio_threshold = 0.75f`, `max_hamming_distance = 256`, `cross_check = false`, `sort_by_distance = true`.
- **Tiêu chí nghiệm thu (V1+ vs V0):** Trên cùng tập descriptors đầu vào, khớp **100%** số lượng match, cặp `(index_a, index_b)`, `distance` và `ratio`.

## Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-10-24` | Hoàng Ngọc | `baseline` | 2 vòng lặp lồng nhau $O(N_A \times N_B)$ (~25 triệu cặp so sánh Hamming 256-bit) | Cài đặt tuần tự C++17 (`V0-bruteforce.cpp`, `V0-hamming-distance.cpp`) làm reference | `192.77 ms` / `230.49 ms` / `323.66 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `TBD` | `TBD` | `TBD` | 25 triệu phép so sánh độc lập giữa từng query $i \in A$ và toàn bộ tập $B$ | Basic CUDA: 1D Grid, 1 thread/query A (`v1_matching_bruteforce_kernel`), đọc `d_descB` từ global memory + dùng **`__popc(a ^ b)`** | `TBD` | `TBD` | `TBD` | `TBD` (`100%` exact) | Planned |
| **V2** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V1: H2D/D2H & global memory traffic)* | Device-Resident VRAM (nhận trực tiếp descriptor từ Stage 3, không copy về Host) | `TBD` | `TBD` | `TBD` | `TBD` | Planned |
| **V3** | `TBD` | `TBD` | `TBD` | *(Điền kết quả `nsys`/`ncu` từ V2: global memory bandwidth / uncoalesced AoS)* | **Shared-Memory Tiling** nạp từng block descriptor B dùng chung + **Coalesced SoA layout** + loop unrolling 8 words | `TBD` | `TBD` | `TBD` | `TBD` | Planned |

## Quy ước cập nhật
- Mốc thời gian V0 là trung bình 5 cặp `standard` trong `output/v0/` (đã loại trừ Disk I/O).
- Khi đo phiên bản GPU, ghi rõ **GPU Device**, tách bạch `kernel_ms` và `transfer_ms`, và lưu bằng chứng `nsys`/`ncu`.
- Nếu một ý tưởng tối ưu cho kết quả **chậm hơn** bản trước, vẫn ghi nhận đầy đủ vào bảng và giải thích nguyên nhân.
