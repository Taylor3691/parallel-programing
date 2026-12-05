# Stage 3 — Feature Description (BRIEF-256)

- **Thư mục:** `src/3-description/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** `descriptor_bits = 256` (8 từ `uint32_t`), `patch_radius = 15` (patch $31\times 31$), `use_keypoint_angle = false`, `pattern_seed = 0x42524945u` (Irwin-Hall $n = 4$), `border_mode = BriefBorderMode::Reject`.
- **Tiêu chí nghiệm thu (V1+ vs V0):** Trên cùng tập keypoints đầu vào, descriptor khớp **100% bit-for-bit** và đúng tuyệt đối `skipped_border_keypoints`.

## 1. Công việc chính của Stage
- **Vai trò trong pipeline:** Trích xuất vector mô tả nhị phân 256-bit (BRIEF-256) cho mỗi keypoint hợp lệ của Ảnh A và Ảnh B, đồng thời loại bỏ các keypoint quá sát biên không đủ patch $31\times 31$ để truyền cho Stage 4 (Matching).
- **Đầu vào:** Ảnh xám đã làm mượt `blur` (`uint8_t`, `W × H`) và danh sách `KeyPoint` từ Stage 2.
- **Đầu ra:** Danh sách `BinaryDescriptor` (mỗi phần tử 256 bit = `8 × uint32_t`), danh sách keypoint hợp lệ tương ứng và bộ đếm `skipped_border_keypoints`.

## 2. Thuật toán lựa chọn & Các bước thực hiện
- **Thuật toán:** **BRIEF-256 (Binary Robust Independent Elementary Features)**.
  - *Lý do chọn:* Descriptor nhị phân chỉ tốn 32 byte/keypoint, không cần tính histogram gradient như SIFT/SURF, và ở Stage 4 chỉ cần phép toán `XOR + popcount` phần cứng (`__popc` / `__popcll`) cực nhanh trên GPU.
- **Các bước thực hiện:**
  1. **Sinh mẫu cặp điểm (Sampling Pattern):** Tạo cố định 256 cặp độ lệch $(dx_1, dy_1, dx_2, dy_2)$ trong vùng bán kính `patch_radius = 15` (patch $31\times 31$) bằng bộ sinh số ngẫu nhiên theo phân bố Irwin-Hall ($n = 4$) với `pattern_seed = 0x42524945u`.
  2. **Kiểm tra & loại biên (`BriefBorderMode::Reject`):** Với mỗi keypoint $(x, y)$, nếu $x < 15$ hoặc $x \ge W - 15$ hoặc $y < 15$ hoặc $y \ge H - 15$ thì đánh dấu loại và tăng `skipped_border_keypoints`.
  3. **So sánh cường độ xám 256 cặp:** Tại keypoint hợp lệ, với mỗi cặp $k \in [0, 255]$, so sánh $I(x + dx_1, y + dy_1) < I(x + dx_2, y + dy_2)$; nếu đúng thì bật bit thứ `k % 32` trong từ `uint32_t` thứ `k / 32`.
  4. **Đóng gói & Nén giữ thứ tự:** Ghi 8 từ `uint32_t` cho mỗi descriptor và nén danh sách kết quả giữ nguyên thứ tự gốc của các keypoint hợp lệ (dùng Kogge-Stone prefix-sum trên GPU ở V3).

## 3. Bảng Tham Số Cố Định (V0–V3)

| Tên tham số | Tên biến trong code | Giá trị | Ý nghĩa | Lý do chọn giá trị này |
|---|---|---|---|---|
| Độ dài vector mô tả | `BriefConfig::descriptor_bits` (`BriefDescriptor::kWordCount = 8`) | `256` bit (`8 × uint32_t`) | Số phép so sánh nhị phân tạo nên 1 descriptor | Đủ khả năng phân biệt cao trong không gian nhị phân, vừa tròn 32 byte (2×`uint4`) để tối ưu băng thông GPU |
| Bán kính vùng lân cận (Patch) | `BriefConfig::patch_radius` | `15` (patch `31×31`) | Nửa kích thước vùng lấy mẫu xung quanh keypoint | Vùng $31\times 31$ đủ rộng để nắm bắt ngữ cảnh cục bộ quanh góc mà không quá nhạy với biến dạng phối cảnh |
| Xoay theo hướng keypoint | `BriefConfig::use_keypoint_angle` | `false` | Không xoay mẫu cặp điểm theo góc định hướng | Các cặp ảnh panorama chỉ xoay/lia ngang nhỏ; tắt hướng giữ tính đơn giản, nhanh và bit-exact giữa V0–V3 |
| Seed sinh mẫu cặp điểm | `BriefConfig::pattern_seed` | `0x42524945u` (`"BRIE"`) | Giá trị khởi tạo cố định cho bộ sinh 256 cặp tọa độ mẫu | Đảm bảo tập mẫu cặp điểm giống hệt nhau tuyệt đối giữa CPU V0 và các phiên bản GPU V1–V3 |
| Chế độ xử lý keypoint sát biên | `BriefConfig::border_mode` | `BriefBorderMode::Reject` | Loại bỏ keypoint nếu patch $31\times 31$ chạm ra ngoài ảnh | Tránh ngoại suy pixel biên làm sai lệch vector mô tả, bảo đảm mọi bit đều đo trên dữ liệu ảnh thật |

## 4. Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-11-30` | Lê Đức Thành, Hoàng Ngọc | `baseline` | Duyệt tuần tự từng keypoint, cấp phát vector mẫu tạm 256 phần tử và so sánh từng bit trên CPU | Cài đặt tuần tự C++17 (`V0-BRIEF-algorithm.cpp`) làm reference; đo lại cùng máy & `datasets/processed` | `32.62 ms` / `42.55 ms` / `46.54 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `2026-11-30` | Lê Đức Thành (23120165) | `feat/v1-stage3` | ~10.000 keypoints (A+B) mô tả độc lập nhau; PCIe H2D+D2H chiếm >55% tổng thời gian V1 và `large` chịu thêm áp lực L2 từ truy cập lặp `d_pattern`. Đo rời (`test_v1_stage3`) trên **GTX 1650 (`sm_75`)** | Basic CUDA: 1D Grid (`block = 256`), 1 thread/keypoint (`v1_brief_describe_kernel`), pattern ở global memory, đóng gói 8 từ `uint32_t` trong thanh ghi | Kernel: `0.41` / `0.69` / `2.16 ms` · Xfer: `0.74` / `1.44` / `3.44 ms` · Total: `1.15` / `2.13` / `5.59 ms` | Kernel: `79.41×` / `61.24×` / `21.58×` · Total: `28.29×` / `19.93×` / `8.32×` | `—` | **100% bit-exact** (15/15 cặp chuẩn + border/NaN/angle) | Done |
| **V1 (Full Pipeline)** | `2026-12-02` | Nhóm 03 | `c0bc3b1` | Đo đồng bộ toàn pipeline `./stitch` trên **Google Colab Tesla T4 (`sm_75`)** & **RTX 4050 (`sm_89`)** (`datasets/processed`, 5 cặp `standard`). `nsys` trên T4 (4K): `v1_brief_describe_kernel` chỉ chiếm `0.5%` GPU kernel time (`0.25 ms/ảnh`), nhưng H2D+D2H chiếm tới **`90.2%`** tổng thời gian Stage 3 (`3.79 / 4.20 ms` ở `large`) do phải nạp lại ảnh xám từ Host | Tích hợp vào `V1PipelineRunner` (`--version 1`), giữ nguyên 100% tham số V0 (xem bảng đối chiếu đa GPU bên dưới) | **T4:** Kernel `0.38 / 0.40 / 0.41 ms` · Xfer `0.72 / 1.25 / 3.79 ms` · Total `1.09 / 1.65 / 4.20 ms` *(RTX 4050: Total `0.85 / 1.09 / 2.21 ms`)* | **T4:** Kernel `128.03× / 141.16× / 180.02×` · Total `43.96× / 33.91× / 17.62×` *(RTX 4050: Total `28.05× / 26.11× / 16.37×`)* | `—` | Khớp End-to-End 15/15 cặp `standard` | Done |
| **V2** | `2026-12-02` | Hoàng Ngọc (23120146) | `2df78b5` / `3cee4f3` | *(V1 `nsys`: H2D+D2H chiếm ~90.2% Stage 3 trên T4 do nạp lại ảnh xám & trả descriptors về Host)* | **Không thay đổi kernel mô tả so với V1**; nâng cấp lên **Device-Resident VRAM** + **2 CUDA Streams**, bảng `d_brief_pattern` tải 1 lần duy nhất vào `GpuPipelineWorkspace` (`s3_pattern_ms = 0.000 ms`), nén descriptor trực tiếp trên GPU, chỉ D2H 4 byte `valid_count` | **T4:** Compute `0.35` / `0.47` / `0.49 ms` · Xfer `0.014` / `0.017` / `0.019 ms` (`50.25× / 72.24× / 200.98×↓` vs V1) · Total `0.37` / `0.48` / `0.50 ms` | **T4:** Total `130.00× / 116.52× / 148.18×` *(vs V0 T4)* | vs V1 (Total T4): `2.95× / 3.44× / 8.40×` | **100% bit-exact** vs V1 (`23/23` cặp hợp lệ) | Done |
| **V3** | `2026-12-03` / `2026-12-05` | Lê Đức Thành (23120165), Hoàng Ngọc (23120146) | `153fee2` (#21) / `19fca88` (#23) | Đo 2-stream device-resident (`test_v3_stage3`) trên **Tesla T4 (`sm_75`, 4 MB L2)** & **GTX 1650 (`sm_75`, 1 MB L2)**: tăng tốc nhẹ `1.05×–1.08×` trên T4 (`0.99×–1.01×` trên GTX 1650) vì trên Turing, L1/Tex hợp nhất đã cache sẵn `d_pattern` 4 KB và phần lớn thời gian vẫn nằm ở 512 lần đọc `d_gray` phân tán + compaction | `V3-BRIEF.cu` tích hợp vào `V3PipelineRunner` (`--version 3`): nạp pattern vào `__constant__ c_v3_brief_pattern[256]`, đọc ảnh qua `__ldg()`, ghi 128-bit vectorized `uint4` (`DeviceDescriptor alignas(16)`), compaction Kogge-Stone | **T4:** V2 `0.296 / 0.434 / 0.578 ms` → **V3 `0.274 / 0.410 / 0.548 ms`** *(GTX 1650: V2 `0.605 / 1.697 / 3.288` → V3 `0.599 / 1.722 / 3.337 ms`)* | **T4:** `175.55× / 136.41× / 135.20×` *(vs V0 T4)* | **T4:** `1.08× / 1.06× / 1.05×` *(GTX 1650: `1.01× / 0.99× / 0.99×`)* | **100% bit-exact** (15/15 cặp chuẩn + border/NaN/0 kps vs V0 & V1; `test_v3_pipeline`) | Done |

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
