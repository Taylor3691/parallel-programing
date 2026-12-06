# Dataset panorama (Synthetic Ground Truth) — CSC14120

Bộ dữ liệu gồm ảnh Ground Truth gốc do nhóm tự thu thập kết hợp cặp ảnh `(Left, Right)` được tách tổng hợp có biến đổi phối cảnh biết trước ($H_{\text{gt}}$) để đánh giá định lượng độ chính xác ghép ảnh (MACE, SSIM, PSNR, Overlap NCC, Mask IoU). Bộ dữ liệu có **8 site: 5 standard, 3 challenging**, gồm **8 ảnh raw**, **24 ảnh GT** (kèm 24 file JSON), **48 ảnh processed** (24 cặp `left`/`right` kèm 24 file JSON lưu $H_{\text{gt}}$ và `crop_box_a_in_gt`) và **24 dòng metadata**.

**Google Drive Mirror:** [datasets/](https://drive.google.com/drive/folders/1MuCBHI5fh7QiydnyyQKsaTzYCUOiIcCx?usp=sharing)

## Cấu trúc

```text
datasets/
├── raw/{standard,challenging}/site_XX/pair_01/
├── gt/
│   ├── {small,medium,large}/{standard,challenging}/
│   │   ├── site_XX_pair_01_gt_<gt_res>.jpg
│   │   └── site_XX_pair_01_gt_<gt_res>.json
│   └── gt_metadata.csv
├── processed/
│   └── {small,medium,large}/{standard,challenging}/
│       ├── site_XX_pair_01_left_<pair_res>.jpg
│       ├── site_XX_pair_01_right_<pair_res>.jpg
│       └── site_XX_pair_01_pair_<pair_res>.json
├── metadata.csv
├── README.md
├── checksums.sha256
└── contact_sheet.jpg
```

- `raw/`: giữ nguyên byte ảnh gốc.
- `gt/`: ảnh Ground Truth đã chuẩn hóa tỉ lệ `16:9` ở 3 mức `small` (`2560×1440`), `medium` (`3840×2160`), `large` (`7680×4320`) kèm JSON thông số và `gt_metadata.csv`.
- `processed/`: cặp ảnh `(left, right)` tách từ `gt/` ở đúng 3 kích thước chuẩn đề bài: `small` (`1280×720`), `medium` (`1920×1080`), `large` (`3840×2160`) kèm JSON chứa ma trận $H_{\text{gt}}$ và tọa độ crop của ảnh trái $A$.
- `contact_sheet.jpg`: hiển thị mỗi hàng một cặp processed (bộ `small`), ảnh trái trước ảnh phải, kèm phân loại, overlap và góc xoay.

## Địa điểm và thông số tách cặp

| Site | Địa điểm | Phân loại | Mức tách | Overlap thực tế | Góc xoay ($\theta$) | Tỉ lệ ($s$) | Chênh sáng ($\alpha$, $\beta$) | Ghi chú cảnh |
|---|---|---|---|---|---|---|---|---|
| 01 | Sân pickleball | standard | Mức 1 | `40.1%` | `+3.37°` | `0.984` | `0.974`, `-6.1` | Ảnh gốc dọc `3072×4096` (EXIF orientation `0`), ngược nắng, có flare. |
| 02 | Sân vận động | standard | Mức 1 | `40.7%` | `-1.63°` | `0.998` | `1.056`, `-6.1` | Khán đài ngoài trời buổi sáng, ánh sáng thuận (`4096×3072`). |
| 03 | Sân bóng rổ | challenging | Mức 2 | `31.3%` | `-6.45°` | `1.036` | `0.919`, `-12.3` | Ngược sáng mạnh, flare rõ, thêm vignetting và blur nhẹ. |
| 04 | Ngoài sân nhà thi đấu | standard | Mức 1 | `43.3%` | `-2.00°` | `0.997` | `1.049`, `-3.2` | Cây ở tiền cảnh và nhà thi đấu mái vòm ở hậu cảnh. |
| 05 | Đường chạy | standard | Mức 1 | `44.0%` | `-1.81°` | `1.006` | `1.051`, `-5.0` | Lối đi giữa bãi cỏ và hàng cây, ánh sáng rõ. |
| 06 | Khán đài sân vận động | challenging | Mức 2 | `25.9%` | `-4.58°` | `0.960` | `0.915`, `-8.0` | Chói mặt trời trực diện, vùng trời bão hòa, overlap thấp. |
| 07 | Ngoài đường | challenging | Mức 2 | `32.6%` | `-5.55°` | `1.036` | `1.116`, `+6.0` | Xe, người đi bộ và hai thân cây lớn ở tiền cảnh. |
| 08 | Lối đi hàng cây | standard | Mức 1 | `47.9%` | `-2.82°` | `0.994` | `1.026`, `+5.0` | Lối đi đối xứng giữa hai hàng cây, nắng/bóng râm xen kẽ. |

## Chuẩn hóa ảnh Ground Truth (`raw/` → `gt/`)

- Chuyển RGB sau khi kiểm tra EXIF orientation hợp lệ. Site 01 có orientation `0` không hợp lệ nhưng pixel đã đúng chiều dọc, nên giữ nguyên chiều hiện tại.
- Crop giữa tỉ lệ `16:9` theo tọa độ `[left, top, right, bottom]` (cạnh phải/dưới không lấy vào):
  - Site 01 (`3072×4096`): `[0, 1184, 3072, 2912]` → `3072×1728`.
  - Site 02 (`4096×3072`): `[0, 384, 4096, 2688]` → `4096×2304`.
  - Site 03–08 (`3264×2448`): `[0, 306, 3264, 2142]` → `3264×1836`.
- Từ cùng vùng crop, resize độc lập bằng bộ lọc Lanczos tới `small` `2560×1440`, `medium` `3840×2160`, `large` `7680×4320`. Bản `medium` (`1.18×–1.25×` trừ Site 02) và bản `large` (`1.88×–2.50×`) được đánh dấu `upscaled=true`.
- Lưu JPEG RGB, quality 95, subsampling 4:4:4 (`subsampling=0`), không giữ EXIF orientation.

## Quy trình tách 1 ảnh GT thành cặp ảnh `(Left, Right)` (`gt/` → `processed/`)

Toàn bộ quá trình tách cặp được tự động hóa xác định (deterministic) trong script [tools/generate_synthetic_pairs.py](../tools/generate_synthetic_pairs.py) và chạy thống nhất trên cùng bộ tham số hình học chuẩn hóa cho cả 3 độ phân giải (`small`, `medium`, `large`):

### Bước 1 — Xác định kích thước khung cặp và biên an toàn
- Mỗi cặp `(Left, Right)` có kích thước bằng chính xác $0.5\times$ ảnh GT tương ứng, đạt **đúng 3 kích thước chuẩn của đề bài** (giữ nguyên tỉ lệ `16:9` và hệ số tỉ lệ $2:3:6$ giữa 3 độ phân giải):
  - `small`: GT `2560×1440` → cặp `1280×720` (720p)
  - `medium`: GT `3840×2160` → cặp `1920×1080` (1080p)
  - `large`: GT `7680×4320` → cặp `3840×2160` (4K)
- Tỉ lệ $0.5\times$ giúp ảnh ghép nằm trực tiếp trong hệ tọa độ $1:1$ của ảnh GT và chừa đủ biên an toàn ở 4 cạnh (tối thiểu `8%` theo chiều ngang và `25%` theo chiều dọc) để khi xoay và biến dạng phối cảnh ảnh phải $B$, không bao giờ xuất hiện viền đen ở góc ảnh.

### Bước 2 — Cắt ảnh trái $A$ và ghi nhận tọa độ trong GT
- Từ tỉ lệ chồng lấp mục tiêu (`target_overlap`), tính độ dịch ngang danh định $\Delta x = (1 - \text{target\_overlap}) \cdot W_P$.
- Căn giữa tổng bề rộng cặp $(W_P + \Delta x)$ vào giữa ảnh GT để tính góc trên-trái nguyên $(x_{A0}, y_{A0})$ của ảnh trái $A$:
  $$x_{A0} = \text{round}\!\left(\frac{W_G - (W_P + \Delta x)}{2}\right), \quad y_{A0} = \text{round}\!\left(\frac{H_G - H_P}{2}\right)$$
- Cắt trực tiếp ảnh trái $A$ từ ảnh GT theo hộp `crop_box_a_in_gt = [x_A0, y_A0, x_A0 + W_P, y_A0 + H_P]`.
- Phép ánh xạ từ hệ tọa độ ảnh $A$ sang hệ tọa độ GT là ma trận tịnh tiến nguyên $T_A$:
  $$p_G = T_A \, p_A, \quad T_A = \begin{bmatrix} 1 & 0 & x_{A0} \\ 0 & 1 & y_{A0} \\ 0 & 0 & 1 \end{bmatrix}$$

### Bước 3 — Sinh 4 góc biến đổi phối cảnh cho ảnh phải $B$ theo 2 mức độ khó
Với mỗi `site_id`, bộ sinh số ngẫu nhiên dùng seed cố định `seed = 20261025 + site_num * 97` để sinh 1 bộ tham số chuẩn hóa dùng chung cho cả 3 độ phân giải:

| Tham số biến đổi lên ảnh phải $B$ | Mức 1 — `standard` (`level_1_standard`) | Mức 2 — `challenging` (`level_2_challenging`) |
|---|---|---|
| Overlap mục tiêu (`target_overlap`) | `42% – 48%` | `31% – 35%` |
| Dịch dọc (`dy_norm`) | $\pm 3\%\,H_P$ | $\pm 5\%\,H_P$ |
| Xoay mặt phẳng (`rotation_deg`) | $\pm [1.6^\circ, 3.4^\circ]$ | $\pm [4.5^\circ, 6.8^\circ]$ |
| Co giãn tỉ lệ (`scale`) | `[0.98, 1.02]` | `[0.96, 1.04]` |
| Nhiễu phối cảnh 4 góc (`corner_jitter_norm`) | $\pm 2.4\%$ cạnh khung | $\pm 4.8\%$ cạnh khung |
| Chênh tương phản ($\alpha$) & độ sáng ($\beta$) | $\alpha = 1 \pm [0.025, 0.06]$, $\beta = \pm [3, 7]$ | $\alpha = 1 \pm [0.06, 0.12]$, $\beta = \pm [6, 13]$ |
| Vignetting (tối 4 góc) | Không (`0.0`) | Có (`10% – 14%`) |
| Blur quang học (`blur_sigma`) | Không (`0.0`) | Gaussian $\sigma = 0.65$ |
| Nhiễu cảm biến (`noise_sigma`) | Gaussian $\sigma = 2.5$ | Gaussian $\sigma = 4.0$ |
| Nén JPEG (4:4:4) | Left `Q=95`, Right `Q=92` | Left `Q=95`, Right `Q=90` |

Từ 4 góc cục bộ của ảnh $B$, xoay theo $\theta$, nhân tỉ lệ $s$ quanh tâm ảnh $B$ (dịch sang phải $\Delta x$ và dọc $\Delta y$), rồi cộng nhiễu phối cảnh 4 góc để thu được tứ giác đích $q_G = [q_0, q_1, q_2, q_3]$ trong hệ tọa độ GT. Script kiểm tra tự động đảm bảo cả 4 đỉnh $q_G$ nằm hoàn toàn bên trong $[3, W_G - 4] \times [3, H_G - 4]$.

### Bước 4 — Tính ma trận Ground Truth $H_{\text{gt}}$ và overlap thực tế
- Tính ma trận biến đổi phối cảnh từ ảnh $B$ sang ảnh GT bằng `cv2.getPerspectiveTransform`:
  $$p_G \sim H_{B \to G} \, p_B$$
- Suy ra ma trận Homography Ground Truth ánh xạ từ ảnh phải $B$ về hệ tọa độ ảnh trái $A$ (khớp quy ước $p_A \sim H \, p_B$ của Stage 5 trong đồ án):
  $$H_{\text{gt}} = H_{B \to A} = T_A^{-1} \cdot H_{B \to G} \quad (\text{chuẩn hóa } h_{22} = 1.0)$$
- Tính tỉ lệ overlap thực tế (`overlap_pct`) bằng trung bình hai tỉ số diện tích giao đa giác lồi giữa hình chữ nhật $A$ và tứ giác $B_G$ trong hệ tọa độ GT (`cv2.intersectConvexConvex`).

### Bước 5 — Lấy mẫu ngược ảnh phải $B$ và áp dụng nhiễu quang học
- Tạo ảnh phải $B$ sạch bằng nội suy bậc ba ngược trực tiếp từ ảnh GT:
  `cv2.warpPerspective(gt_rgb, H_B_to_G, (W_P, H_P), flags=INTER_CUBIC | WARP_INVERSE_MAP)`.
- Áp dụng lần lượt lên ảnh $B$: làm mờ Gaussian nhẹ (nếu Mức 2) → biến đổi tuyến tính tương phản/độ sáng ($\alpha \cdot I + \beta$) → tối góc radial vignetting (nếu Mức 2) → cộng nhiễu cảm biến Gaussian $\mathcal{N}(0, \sigma^2)$ → cắt ngưỡng $[0, 255]$ và nén JPEG độc lập.

### Bước 6 — Xuất cặp ảnh và file JSON Ground Truth
Mỗi cặp lưu 3 tệp trong `processed/{size}/{category}/`:
- `<pair_id>_left_<W>x<H>.jpg` và `<pair_id>_right_<W>x<H>.jpg`.
- `<pair_id>_pair_<W>x<H>.json` chứa đầy đủ:
  - `homography_b_to_a`: ma trận $H_{\text{gt}}$ ($3 \times 3$, ánh xạ $B \to A$) để tính sai số 4 góc **MACE**.
  - `crop_box_a_in_gt` (`[x_A0, y_A0, x_A1, y_A1]`) và `translation_a_to_gt` ($T_A$): dùng để đặt ảnh panorama ghép được (có gốc canvas `(origin_x, origin_y)` trong hệ tọa độ $A$) về đúng vị trí `(x_A0 + origin_x, y_A0 + origin_y)` trên ảnh GT khi tính **SSIM / PSNR / Overlap NCC / Mask IoU**.
  - `homography_b_to_gt`, `quad_b_in_gt`, `overlap_pct`, `synthetic_params`, và SHA-256 của 2 ảnh.

### Tái tạo bộ dữ liệu
Từ thư mục gốc của repository, chạy:

```bash
python tools/generate_synthetic_pairs.py
```

## Metadata

- `metadata.csv` mã hóa UTF-8 (24 dòng, sắp xếp theo `pair_id` → `small`, `medium`, `large`), giữ đầy đủ các trường chuẩn như `data/metadata.csv` (`pair_id`, `category`, `site`, `left_image`, `right_image`, `resolution`, `overlap_note`, `capture_note`, `failure_reason`, ...) và bổ sung liên kết trực tiếp tới `gt_image`, `gt_json`, `pair_json`, `crop_box_a_in_gt`, `difficulty_level`.
- `gt/gt_metadata.csv` mã hóa UTF-8-SIG (24 dòng, sắp xếp theo `small` → `medium` → `large`, rồi `pair_id`), lưu thông tin chi tiết của 24 ảnh GT.
- Toàn bộ đường dẫn trong metadata là đường dẫn tương đối tính từ thư mục `datasets/`.

## Kiểm tra và sử dụng

Từ thư mục `datasets/`, kiểm tra tính toàn vẹn bằng:

```bash
sha256sum -c checksums.sha256
```

Manifest bao phủ toàn bộ 132 tệp trong `datasets/` (8 ảnh raw, 24 ảnh GT + 24 JSON, 48 ảnh processed + 24 JSON, 2 file metadata CSV, README và contact sheet). Khi đánh giá pipeline (V0/V1/V2/V3), dùng các cặp `category=standard` cho benchmark chính và `category=challenging` cho phân tích trường hợp khó.
