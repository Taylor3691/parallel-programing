# Stage 4 — Feature Matching (Brute-Force Hamming & Lowe's Ratio Test)

- **Thư mục:** `src/4-matching/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `ratio_threshold = 0.75f`, `max_hamming_distance = 256`, `cross_check = false`, `sort_by_distance = true`.
- **Tiêu chí nghiệm thu (V1+ vs V0):** Trên cùng tập descriptors đầu vào, khớp **100%** số lượng match, cặp `(index_a, index_b)`, `distance` và `ratio`.

## 1. Công việc chính của Stage
- **Vai trò trong pipeline:** Đối sánh hai tập vector mô tả đặc trưng từ Ảnh A và Ảnh B (sau điểm hội tụ Stream Join của 2 nhánh A/B) để tìm ra các cặp điểm tương ứng có độ tin cậy cao cho Stage 5 (ước lượng Homography).
- **Đầu vào:** Hai tập `BinaryDescriptor` $D_A$ ($N_A$ phần tử) và $D_B$ ($N_B$ phần tử), tối đa ~`5000 × 5000` cặp.
- **Đầu ra:** Danh sách `FeatureMatch` (`index_a`, `index_b`, `distance`, `ratio`) đã lọc và sắp xếp tăng dần theo `distance`.

## 2. Thuật toán lựa chọn & Các bước thực hiện
- **Thuật toán:** **Brute-Force Hamming Distance** kết hợp **Lowe's Ratio Test** (`ratio_threshold = 0.75f`).
  - *Lý do chọn:* Độ phức tạp all-pairs $O(N_A \cdot N_B)$ cho phép tìm hàng xóm gần nhất chính xác tuyệt đối, không bị xấp xỉ sai lệch như FLANN/LSH, đồng thời dễ song song hóa toàn phần bằng 1 thread/query hoặc Shared-Memory Tiling trên GPU kết hợp lệnh phần cứng `__popc` / `__popcll`.
- **Các bước thực hiện:**
  1. **Tính khoảng cách Hamming 256-bit:** Với mỗi descriptor $a_i \in D_A$ và $b_j \in D_B$, tính $d(a_i, b_j) = \sum_{w=0}^{7} \text{popcount}(a_i[w] \oplus b_j[w])$.
  2. **Tìm 1-NN và 2-NN:** Quét toàn bộ $b_j \in D_B$ để tìm khoảng cách nhỏ nhất (`best_dist`, `best_idx`) và nhỏ nhì (`second_dist`) với quy tắc phá hòa `<` nghiêm ngặt (giữ index nhỏ hơn khi bằng nhau).
  3. **Lọc theo ngưỡng & Ratio Test:** Giữ lại ứng viên khi `best_dist <= max_hamming_distance` (`256`) và thỏa Lowe's Ratio Test: `best_dist < ratio_threshold * second_dist` (nếu `cross_check = true`, kiểm tra đối xứng ngược từ $B \to A$).
  4. **Nén & Sắp xếp:** Thu gọn danh sách match hợp lệ và sắp xếp tăng dần theo `distance` (cùng `index_a` tăng dần khi hòa).

## 3. Bảng Tham Số Cố Định (V0–V3)

| Tên tham số | Tên biến trong code | Giá trị | Ý nghĩa | Lý do chọn giá trị này |
|---|---|---|---|---|
| Ngưỡng tỉ lệ Lowe's Ratio Test | `MatchingConfig::ratio_threshold` | `0.75f` | Yêu cầu `best_dist < 0.75 * second_dist` để giữ match | Giá trị kinh điển của David Lowe giúp loại mạnh các cặp khớp mơ hồ ở vùng lặp họa tiết (sân bãi, hàng rào) |
| Khoảng cách Hamming tối đa | `MatchingConfig::max_hamming_distance` | `256` | Ngưỡng trần số bit khác nhau (`best_dist <= max_dist`) | Cho phép mọi độ dài vector 256-bit đi qua bộ lọc Ratio Test mà không cắt cứng sớm các cặp hợp lệ ở góc xoay/chói |
| Kiểm tra đối xứng hai chiều | `MatchingConfig::cross_check` | `false` | Tắt kiểm tra 2 chiều ($A\to B$ và $B\to A$) mặc định | Lowe's Ratio Test (`0.75`) đã đủ lọc ngoại lai chính xác; tắt cross-check giúp tiết kiệm gấp đôi thời gian tính all-pairs |
| Sắp xếp theo khoảng cách | `MatchingConfig::sort_by_distance` | `true` | Sắp xếp danh sách match tăng dần theo `distance` | Giữ thứ tự đầu ra tất định 100% giữa CPU V0 và GPU V1–V3 để đối chiếu và lấy mẫu ở Stage 5 |

## 4. Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-10-24` | Hoàng Ngọc | `baseline` | 2 vòng lặp lồng nhau $O(N_A \times N_B)$ (~25 triệu cặp so sánh Hamming 256-bit) | Cài đặt tuần tự C++17 (`V0-bruteforce.cpp`, `V0-hamming-distance.cpp`) làm reference | `192.77 ms` / `230.49 ms` / `323.66 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `2026-11-30` | Hoàng Minh Trung (23122014) | `feat/v1-stage4` | 25 triệu phép so sánh độc lập giữa từng query $i \in A$ và toàn bộ tập $B$; đo rời (`test_v1_stage4`) trên **Tesla T4 (`sm_75`, Colab)** trên `datasets/processed` *(V0 cùng phiên Colab: `473.20 / 464.93 / 591.94 ms`)* | Basic CUDA: 1D Grid (`block = 256`), 1 thread/query A (`v1_matching_bruteforce_kernel`, gộp Hamming + tìm best/second-best + ratio test), đọc `d_descB` từ global memory + **`__popc(a ^ b)`**; `v1_matching_crosscheck_kernel` khi `cross_check`; nén kết quả + `std::sort` trên Host (giữ đúng thứ tự tie như V0) | Compute (kernel + nén/sort Host): `1.21` / `1.34` / `1.58 ms` · Xfer: `0.13` / `0.15` / `0.17 ms` · Total: `1.34` / `1.49` / `1.75 ms` | Compute: `390.47×` / `347.63×` / `375.29×` · Total: `352.47×` / `313.07×` / `338.32×` | `—` | **100% exact** (5 cặp × 3 độ phân giải, `cross_check` false/true + synthetic + biên) | Done |
| **V1 (Full Pipeline)** | `2026-12-02` | Nhóm 03 | `c0bc3b1` | Đo đồng bộ toàn pipeline `./stitch` trên **Google Colab Tesla T4 (`sm_75`)** & **RTX 4050 (`sm_89`)** (`datasets/processed`, 5 cặp `standard`). `nsys` trên T4 (4K): `v1_matching_bruteforce_kernel` chỉ chiếm `1.0%` GPU kernel time (`1.05 ms/run`), đạt speedup cao nhất toàn pipeline nhờ `__popc` | Tích hợp vào `V1PipelineRunner` (`--version 1`), giữ nguyên 100% tham số V0 (xem bảng đối chiếu đa GPU bên dưới) | **T4:** Compute `0.72 / 0.86 / 0.90 ms` · Xfer `0.11 / 0.13 / 0.15 ms` · Total `0.83 / 0.98 / 1.05 ms` *(RTX 4050: Total `0.69 / 0.75 / 0.75 ms`)* | **T4:** Compute `544.65× / 511.57× / 656.14×` · Total `470.42× / 445.27× / 561.61×` *(RTX 4050: Total `250.05× / 272.95× / 417.05×`)* | `—` | Số matches khớp ~100% V0 trên 15/15 cặp `standard` | Done |
| **V2** | `2026-12-02` | Hoàng Ngọc (23120146) | `2df78b5` / `3cee4f3` | *(V1 `nsys`: copy descriptors qua lại Host↔Device & repack trên Host)* | **Không thay đổi kernel so khớp so với V1**; chạy **Device-Resident** ngay sau Stream Join nhận trực tiếp `d_descriptors` A/B từ VRAM Stage 3, lọc & nén matches ngay trên GPU | **T4:** Compute `0.55` / `0.72` / `0.79 ms` (Hamming `0.49/0.64/0.70`, Filter `0.057/0.075/0.088`) · Xfer `0.013` / `0.014` / `0.016 ms` (`8.32× / 9.02× / 9.19×↓` vs V1) · Total `0.56` / `0.73` / `0.80 ms` | **T4:** Total `695.57× / 599.88× / 735.16×` *(vs V0 T4)* | vs V1 (Total T4): `1.48× / 1.34× / 1.31×` | **100% bit-exact** vs V1 (`23/23` cặp hợp lệ) | Done |
| **V3** | `2026-12-04` / `2026-12-05` | Hoàng Minh Trung (23122014), Hoàng Ngọc (23120146) | `925f405` / `19fca88` (#23) | **`ncu` trên T4 (4K):** `v2_matching_bruteforce_kernel` phát `4.37M` global load request (`4.41M` sector) — mỗi thread tự đọc lại toàn bộ `d_b` 8 word 32-bit/descriptor, `18.3M` lệnh | `V3-matching.cu` tích hợp vào `V3PipelineRunner` (`--version 3`): **Shared-Memory Tiling** `__shared__ uint4 s_descB[256][2]` (8 KB/block), 256 thread nạp chung 1 tile B bằng 2 lệnh `uint4` (128-bit); query giữ trong thanh ghi `uint64_t qa[4]`, Hamming bằng 4× `__popcll`; không `return` sớm trước barrier | Đo rời (`test_v3_stage4`, Tesla T4, 1 warm-up + 5 runs, 5 cặp `standard`, `N_A×N_B` TB `3322×3133 / 4114×3450 / 4953×4066`): Hamming `0.741 / 0.814 / 0.959 ms` · Filter `0.043 / 0.052 / 0.062 ms` · D2H `0.014 / 0.015 / 0.016 ms` *(V2 cùng phiên: Hamming `1.120 / 1.232 / 1.458 ms`)*; `ncu`: global load request giảm `~770×` (`4.37M → 5.7K`), sector `~24×`, lệnh `-17%`, `0` bank conflict | Chờ đo full V3 vs V0 trên T4 (#26) | vs V2: Hamming `1.51× / 1.51× / 1.52×` · GPU (Ham+Filt+D2H) `1.48× / 1.47× / 1.48×` | **100% bit-exact** vs V1 & V2 (8 kích thước tổng hợp, ties/duplicates, rỗng, 24 cặp thật `standard`+`challenging`, `test_v3_pipeline`) | Done |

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
