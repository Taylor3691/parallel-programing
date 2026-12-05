# Stage 1 — Preprocessing (Grayscale & Gaussian Blur 5×5)

- **Thư mục:** `src/1-preprocessing/`
- **Tham số cố định (giữ nguyên giữa V0–V3):** ITU-R BT.601 (`0.299*R + 0.587*G + 0.114*B`), Gaussian kernel $5\times 5$ ($\sigma = 1.0$), biên `BORDER_REFLECT_101`.
- **Tiêu chí nghiệm thu (V1+ vs V0):** `max_pixel_diff <= 1` trên cả ảnh xám và ảnh blur.

## 1. Công việc chính của Stage
- **Vai trò trong pipeline:** Tiền xử lý ảnh đầu vào cho cả hai nhánh Ảnh A (trái) và Ảnh B (phải), chuyển ảnh màu RGB sang ảnh xám 1 kênh và khử nhiễu cảm biến trước khi dò góc (Stage 2) và trích xuất mô tả (Stage 3).
- **Đầu vào:** Ảnh màu `ColorImage` (RGB 3 kênh, `uint8_t`, kích thước `W × H`).
- **Đầu ra:** Ảnh xám `gray` (`uint8_t`, `W × H`) và ảnh xám đã làm mượt `blur` (`uint8_t`, `W × H`).

## 2. Thuật toán lựa chọn & Các bước thực hiện
- **Thuật toán:** Chuyển đổi độ sáng **ITU-R BT.601** kết hợp lọc **Gaussian Blur $5\times 5$ ($\sigma = 1.0$)** với xử lý biên **`BORDER_REFLECT_101`**.
  - *Lý do chọn:* Khử nhiễu tần số cao mà vẫn giữ ổn định độ dốc cạnh/góc cho FAST-9; phép lọc tách được (*separable* 1D ngang + dọc) nên dễ tối ưu bằng Shared Memory Tile có halo trên GPU.
- **Các bước thực hiện:**
  1. **Chuyển sang ảnh xám (BT.601):** Tại mỗi pixel $(x, y)$, tính $Y = \text{round}(0.299 R + 0.587 G + 0.114 B)$ và ép ngưỡng về $[0, 255]$.
  2. **Khởi tạo kernel Gaussian $5\times 5$ ($\sigma = 1.0$):** Tính trọng số $G(u,v) = \exp(-(u^2+v^2)/(2\sigma^2))$ với $u,v \in [-2,2]$ (hoặc vector 1D 5 phần tử ở V3) và chuẩn hóa tổng bằng `1.0`.
  3. **Xử lý biên (`BORDER_REFLECT_101`):** Khi tọa độ lân cận vượt ngoài $[0, W-1]$ hoặc $[0, H-1]$, phản xạ đối xứng qua pixel biên (ví dụ `-1 -> 1`, `W -> W-2`).
  4. **Tích chập 2D / tách 1D ngang-dọc:** Nhân cộng các lân cận trong cửa sổ $5\times 5$ (hoặc 5-tap ngang $\rightarrow$ trung gian Q8.8 $\rightarrow$ 5-tap dọc ở V3), làm tròn và ép ngưỡng về `uint8_t` $[0, 255]$.

## 3. Bảng Tham Số Cố Định (V0–V3)

| Tên tham số | Tên biến trong code | Giá trị | Ý nghĩa | Lý do chọn giá trị này |
|---|---|---|---|---|
| Hệ số chuyển ảnh xám BT.601 | `0.299, 0.587, 0.114` (`V0_grayscale_calculate_luminance` / `v3_prep_rgb_to_gray_f`) | `0.299R + 0.587G + 0.114B` | Trọng số quy đổi 3 kênh RGB sang độ sáng ảnh xám | Chuẩn quốc tế ITU-R BT.601 phản ánh đúng độ nhạy mắt người với kênh xanh lá |
| Kích thước kernel Gaussian | `ksize` (`kV3PrepKernelSize`) | `5` (`5×5`) | Kích thước cửa sổ tích chập làm mượt ảnh | Đủ lớn để khử nhiễu cảm biến trước FAST-9 mà không làm mờ mất chi tiết góc sắc nét |
| Bán kính kernel Gaussian | `radius` (`kV3PrepRadius`) | `2` | Số pixel mở rộng mỗi phía từ tâm (`(ksize - 1) / 2`) | Tương ứng trực tiếp với kernel $5\times 5$, giữ vùng halo Shared Memory nhỏ gọn (`+4` phần tử/chiều) |
| Độ lệch chuẩn Gaussian | `sigma` (`kV3PrepSigma`) | `1.0` | Độ trải rộng của phân bố trọng số Gaussian | Chuẩn mặc định cho lọc $5\times 5$ ($\approx 2\sigma$ phủ trọn bán kính 2), cân bằng giữa khử nhiễu và giữ cạnh |
| Chế độ xử lý biên | `V0_blur_reflect101` / `v3_prep_reflect101` | `BORDER_REFLECT_101` | Phản chiếu đối xứng qua pixel biên khi vượt giới hạn ảnh | Tránh tạo viền đen giả (zero-padding) dễ sinh keypoint giả dọc mép ảnh ở Stage 2 |

## 4. Bảng Lịch Sử Thay Đổi & Cải Tiến

| Phiên bản | Ngày | Người thực hiện | Commit / PR | Bottleneck phát hiện (`nsys`/`ncu`) | Thay đổi & Ý tưởng cải tiến | Thời gian TB (`small` / `medium` / `large`) | Speedup vs V0 | Speedup vs bản trước | Kiểm chứng vs V0 | Trạng thái |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | `2026-10-24` | Nguyễn Tấn Hùng, Hoàng Ngọc | `baseline` | Vòng lặp CPU tuần tự trên từng pixel + 4 vòng lặp tích chập 2D 5×5 (`25` đọc/pixel) | Cài đặt tuần tự C++17 (`V0-grayscale.cpp`, `V0-bluring.cpp`) làm reference | `117.83 ms` / `262.91 ms` / `1033.60 ms` | `1.00×` | `—` | Reference | Done |
| **V1** | `2026-12-01` | Nguyễn Tấn Hùng (23122007) | `feat/v1-stage1` | PCIe H2D+D2H transfer chiếm ~90–92% tổng thời gian V1 (`4.28 ms` / `4.68 ms` ở `large`), và `v1_gaussian_blur_2d_kernel` đọc lặp 25 lần/pixel từ global memory. Đo rời (`test_v1_stage1`) trên **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, Molab)** trên `datasets/processed` *(V0 cùng máy: `101.48 / 228.77 / 918.72 ms`)* | Basic CUDA (`V1-preprocessing.cu`, không fallback V0): `v1_grayscale_kernel` (1D `block=256`, `double` BT.601) + `v1_gaussian_blur_2d_kernel` (2D `16×16`, `float` 5×5 global memory, `BORDER_REFLECT_101`); giữ `d_gray` trên VRAM giữa 2 kernel | Kernel: `0.073` / `0.126` / `0.398 ms` · Xfer: `0.702` / `1.588` / `4.282 ms` · Total: `0.775` / `1.714` / `4.680 ms` | Kernel: `1390.27×` / `1820.53×` / `2307.69×` · Total: `130.99×` / `133.50×` / `196.29×` | `—` | `max_gray_diff = 1`, `max_blur_diff = 1` (15/15 cặp chuẩn + biên `0×0`..`17×13` + determinism) | Done |
| **V1 (Full Pipeline)** | `2026-12-02` | Nhóm 03 | `c0bc3b1` | Đo đồng bộ toàn pipeline `./stitch` trên **Google Colab Tesla T4 (`sm_75`)** & **RTX 4050 (`sm_89`)** (`datasets/processed`, 5 cặp `standard`). `nsys` trên T4 (4K): `v1_gaussian_blur_2d_kernel` (`2.9%`, `1.58 ms/ảnh`) + `v1_grayscale_kernel` (`2.4%`, `1.28 ms/ảnh`) = `5.3%` GPU kernel time; PCIe transfer chiếm `80.1%` tổng thời gian Stage 1 trên T4 (`14.61 / 18.23 ms`) | Tích hợp vào `V1PipelineRunner` (`--version 1`), giữ nguyên 100% tham số V0 (xem bảng đối chiếu đa GPU bên dưới) | **T4:** Kernel `0.48 / 1.08 / 3.62 ms` · Xfer `1.82 / 3.80 / 14.61 ms` · Total `2.31 / 4.88 / 18.23 ms` *(RTX 4050: Total `1.79 / 3.31 / 11.58 ms`)* | **T4:** Kernel `442.88× / 432.55× / 551.95×` · Total `92.87× / 95.95× / 109.66×` *(RTX 4050: Total `62.86× / 94.17× / 91.86×`)* | `—` | Đạt chuẩn End-to-End trên 15/15 cặp `standard` (`MACE V1 vs GT`: `2.03 / 2.88 / 2.66 px`) | Done |
| **V2** | `2026-12-02` | Hoàng Ngọc (23120146) | `2df78b5` / `3cee4f3` | *(V1 `nsys`: PCIe H2D+D2H chiếm ~80% Stage 1 trên T4 & `cudaMalloc`/`cudaFree` lặp lại)* | **Không thay đổi kernel tính toán so với V1**; nâng cấp lên **Device-Resident VRAM (`GpuPipelineWorkspace`)** + **Pinned Host Memory (`PinnedBuffer`)** + chạy song song Ảnh A & B trên **2 CUDA Streams (`streamA`/`streamB`)**, loại bỏ hoàn toàn D2H trung gian (`d_rgb` giữ lại cho Stage 6, `d_blur` cho Stage 2 & 3) | **T4:** Compute `0.58` / `1.22` / `3.29 ms` (Gray `0.34/0.64/1.45`, Blur `0.24/0.58/1.84`) · Xfer H2D `0.48` / `1.05` / `4.13 ms` (`3.71× / 3.52× / 3.39×↓` vs V1) · Total `1.06` / `2.27` / `7.42 ms` | **T4:** Total `202.1× / 206.4× / 269.4×` *(vs V0 T4)* | vs V1 (Total T4): `2.18× / 2.15× / 2.46×` | **100% bit-exact** vs V1 (`23/23` cặp hợp lệ, `max_px_diff = 0`) | Done |
| **V3** | `2026-12-02` / `2026-12-05` | Nguyễn Tấn Hùng (23122007), Hoàng Ngọc (23120146) | `33a7081` (#20) / `19fca88` (#23) | *(V1/V2: `v1_gaussian_blur_2d_kernel` đọc lặp 25 lần/pixel từ global memory, chưa tận dụng tính tách được và shared memory)* | `V3-preprocessing.cu` tích hợp vào `V3PipelineRunner` (`--version 3`): **Fused Grayscale + 5-tap Horizontal Blur** (block `32×8`, SMEM halo `s_row[8][36]`, `__ldg()`, ghi trung gian **Q8.8 `uint16_t`** tái sử dụng `br.d_scores`) + **5-tap Vertical Blur** (SMEM halo, 0 bank conflict) + **`__constant__ float c_v3_gauss1d[5]`** trên 2 streams | Chờ đo đầy đủ trên Colab T4 qua `V3_T4_experiment.ipynb` (#26) | `TBD (#26)` | `TBD (#26)` | `max_abs_diff <= 1` (`±1/255` mức xám) đạt chuẩn `test_v3_stage1` & `test_v3_pipeline` | Done |

## Tổng hợp Các Lần Đo V0 vs V1 (`datasets/processed`, TB 5 cặp `standard`, 1 warm-up + 5 timed runs)

| Thiết bị GPU / Chế độ đo | V0 CPU (`S / M / L`) | V1 Compute (`S / M / L`) | Chi tiết Sub-step V1 (`S / M / L`) | V1 Transfer (`S / M / L`) | V1 Compute+Xfer (`S / M / L`) | Speedup Compute | Speedup Comp+Xfer |
|---|---|---|---|---|---|---|---|
| **Google Colab Tesla T4 (`sm_75`, 14.6 GB)** · `./stitch` full pipeline | `214.25 / 468.47 / 1998.84 ms` | `0.48 / 1.08 / 3.62 ms` | Gray: `0.23 / 0.49 / 1.61 ms` · Blur: `0.26 / 0.59 / 2.01 ms` | `1.82 / 3.80 / 14.61 ms` | `2.31 / 4.88 / 18.23 ms` | `442.88× / 432.55× / 551.95×` | `92.87× / 95.95× / 109.66×` |
| **RTX 4050 Laptop GPU (`sm_89`, 6.0 GB)** · `./stitch` full pipeline | `112.40 / 311.47 / 1063.27 ms` | `0.57 / 1.22 / 3.81 ms` | Gray: `0.30 / 0.63 / 1.94 ms` · Blur: `0.27 / 0.59 / 1.88 ms` | `1.22 / 2.09 / 7.76 ms` | `1.79 / 3.31 / 11.58 ms` | `197.89× / 256.07× / 278.82×` | `62.86× / 94.17× / 91.86×` |
| **RTX PRO 6000 Blackwell (`sm_120`, Molab)** · `test_v1_stage1` rời | `101.48 / 228.77 / 918.72 ms` | `0.073 / 0.126 / 0.398 ms` | *(Gray + Blur trên 2 ảnh)* | `0.702 / 1.588 / 4.282 ms` | `0.775 / 1.714 / 4.680 ms` | `1390.27× / 1820.53× / 2307.69×` | `130.99× / 133.50× / 196.29×` |

## Kiểm thử & Benchmark V1 trên máy có CUDA (`nvcc`)
Windows (PowerShell):
```powershell
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --config Release --target test_v1_stage1 -j
.\build-cuda\Release\test_v1_stage1.exe
```

Linux / Google Colab:
```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target test_v1_stage1 -j
./build-cuda/test_v1_stage1
```

## Quy ước cập nhật
- Mốc thời gian V0 là trung bình 5 cặp `standard` trong `output/v0/` (đã loại trừ Disk I/O).
- Khi đo phiên bản GPU, ghi rõ **GPU Device** (ví dụ `NVIDIA GeForce RTX 4050 Laptop GPU` hoặc `Tesla T4`), tách bạch `kernel_ms` và `transfer_ms`, và lưu ảnh/log `nsys` hoặc `ncu` đi kèm.
- Nếu một ý tưởng tối ưu cho kết quả **chậm hơn** bản trước, vẫn ghi nhận đầy đủ vào bảng và giải thích nguyên nhân.
