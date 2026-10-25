# Stage 5 - Homography Estimation (RANSAC V0)

Tài liệu chi tiết về thiết kế, cơ sở toán học và hướng dẫn sử dụng Stage 5 (Ước lượng ma trận Homography bằng thuật toán RANSAC) trong pipeline ghép ảnh Panorama.

---

## 1. Tổng quan & Vai trò trong Pipeline

- **Vị trí pipeline**: Nhận danh sách các cặp điểm tương ứng (keypoint matches) giữa Ảnh A và Ảnh B từ **Stage 4 (Matching)**.
- **Nhiệm vụ**: Ước lượng ma trận biến đổi phối cảnh 2D (Projective Homography) kích thước $3 \times 3$, ký hiệu là $H$, ánh xạ hệ tọa độ từ Ảnh B sang Ảnh A:
  $$p_A \sim H \cdot p_B \iff \begin{bmatrix} x_A \\ y_A \\ 1 \end{bmatrix} \sim \begin{bmatrix} h_{00} & h_{01} & h_{02} \\ h_{10} & h_{11} & h_{12} \\ h_{20} & h_{21} & h_{22} \end{bmatrix} \begin{bmatrix} x_B \\ y_B \\ 1 \end{bmatrix}$$
- **Đầu ra**: Cung cấp ma trận $H$ tối ưu và danh sách các điểm inliers (các cặp match thực sự đúng) cho **Stage 6 (Warping and Blending)** để nắn phẳng và hòa trộn ảnh panorama.
- **Thách thức**: Kết quả matching từ Stage 4 luôn chứa một lượng lớn điểm ngoại lai (outliers / false matches) do cấu trúc lặp lại, nhiễu và vùng không chồng lấp. Thuật toán **RANSAC (Random Sample Consensus)** được sử dụng để loại bỏ triệt để các outlier này.

---

## 2. Nguyên lý toán học & Thuật toán

### 2.1. Biến đổi Homography 2D & Số bậc tự do (8 DOF)
Ma trận Homography $H$ có kích thước $3 \times 3$ với 9 phần tử. Tuy nhiên, vì tọa độ đồng nhất (homogeneous coordinates) chỉ xác định sai khác một thừa số tỉ lệ ($p_A \sim H p_B$), ma trận $H$ chỉ có **8 bậc tự do (Degrees of Freedom - DOF)**.
Trong các bài toán ghép ảnh camera xoay quanh tâm phối cảnh, $h_{22} \ne 0$. Ta chuẩn hóa $h_{22} = 1.0$.

### 2.2. Thuật toán Normalized Direct Linear Transformation (Normalized 4-Point DLT)

Nhằm tránh hiện tượng ma trận bị xấu số (ill-conditioned matrix với $\kappa(M) \gg 10^7$) khi làm việc với ảnh độ phân giải lớn (Full HD / 4K), thuật toán áp dụng phương pháp **Chuẩn hóa tọa độ đẳng hướng (Hartley & Zisserman)** trước khi giải hệ phương trình:

1. **Chuẩn hóa tọa độ (Isotropic Normalization)**:
   - Với 4 điểm ở mỗi ảnh, tính trọng tâm $(\bar{x}, \bar{y})$ và khoảng cách trung bình $d_{\text{avg}}$ đến trọng tâm.
   - Co tỉ lệ sao cho khoảng cách trung bình bằng $\sqrt{2}$:
     $$s = \frac{\sqrt{2}}{\frac{1}{4}\sum_{i=0}^3 \sqrt{(x_i - \bar{x})^2 + (y_i - \bar{y})^2}}$$
   - Ma trận chuẩn hóa $T$ và ma trận nghịch đảo $T^{-1}$:
     $$T = \begin{bmatrix} s & 0 & -s\bar{x} \\ 0 & s & -s\bar{y} \\ 0 & 0 & 1 \end{bmatrix}, \quad T^{-1} = \begin{bmatrix} 1/s & 0 & \bar{x} \\ 0 & 1/s & \bar{y} \\ 0 & 0 & 1 \end{bmatrix}$$
   - Tọa độ sau chuẩn hóa: $\tilde{p}_B = T_B p_B$ và $\tilde{p}_A = T_A p_A$.

2. **Thiết lập hệ phương trình DLT trên tọa độ chuẩn hóa**:
   Mỗi cặp điểm tương ứng $\tilde{p}_{B} = (\tilde{x}, \tilde{y})$ và $\tilde{p}_{A} = (\tilde{u}, \tilde{v})$ thiết lập 2 phương trình đại số tuyến tính:
   $$\begin{aligned}
   \tilde{h}_{00} \tilde{x} + \tilde{h}_{01} \tilde{y} + \tilde{h}_{02} - \tilde{u} \tilde{x} \tilde{h}_{20} - \tilde{u} \tilde{y} \tilde{h}_{21} &= \tilde{u} \\
   \tilde{h}_{10} \tilde{x} + \tilde{h}_{11} \tilde{y} + \tilde{h}_{12} - \tilde{v} \tilde{x} \tilde{h}_{20} - \tilde{v} \tilde{y} \tilde{h}_{21} &= \tilde{v}
   \end{aligned}$$

   Với 4 cặp điểm, ta giải hệ $8 \times 8$:
   $$M \cdot \tilde{\mathbf{h}} = \mathbf{b}$$
   bằng phương pháp **Khử Gauss với phần tử chọn trục từng phần (Gaussian Elimination with Partial Pivoting)**. Nhờ chuẩn hóa tọa độ, số điều kiện $\kappa(M) \approx 1 - 5$, loại bỏ hoàn toàn trôi số dấu chấm động.

3. **Khôi phục ma trận gốc (Denormalization)**:
   $$H = T_A^{-1} \cdot \tilde{H} \cdot T_B$$
   sau đó chuẩn hóa ma trận để $h_{22} = 1.0$.

### 2.3. Kiểm tra tính suy biến (Collinearity Check)
Nếu có bất kỳ 3 điểm nào trong số 4 điểm lấy mẫu nằm trên cùng một đường thẳng (collinear), ma trận $M$ sẽ bị suy biến ($\det(M) \approx 0$).
Thuật toán kiểm tra diện tích tam giác có hướng bằng tích có hướng 2D:
$$\text{Cross}(p_1, p_2, p_3) = (x_2 - x_1)(y_3 - y_1) - (x_3 - x_1)(y_2 - y_1)$$
Nếu $|\text{Cross}| < 10^{-4}$ cho bất kỳ bộ 3 điểm nào trong 4 điểm ở ảnh A hoặc ảnh B, tập mẫu bị hủy ngay lập tức và RANSAC lấy mẫu lại.

### 2.4. Vòng lặp đồng thuận RANSAC (Consensus Loop)
1. **Lấy mẫu (Sampling)**: Chọn ngẫu nhiên 4 cặp điểm bằng bộ sinh số giả ngẫu nhiên LCG xác định.
2. **Kiểm tra suy biến**: Hủy nếu có 3 điểm thẳng hàng.
3. **Giải DLT 4 điểm**: Tìm ma trận $H$ giả thuyết.
4. **Đánh giá Inlier (Consensus)**: Với mọi cặp điểm $i$ trong tập dữ liệu, tính khoảng cách chiếu Euclid:
   $$e_i = \| p_{A, i} - H \cdot p_{B, i} \|_2$$
   Nếu $e_i \le \text{inlier\_threshold}$ (mặc định $3.0$ pixels), điểm $i$ được xem là inlier.
5. **Cập nhật Model tốt nhất**: Lưu lại giả thuyết $H$ có số lượng inlier lớn nhất (và có sai số trung bình nhỏ nhất khi hòa inlier).

---

## 3. Cấu trúc Source Code

```text
src/
|-- include/
|   |-- V0-homography.hpp            # Khai báo cấu trúc HomographyMatrix, Input/Output, Service
|   |-- data.hpp                     # Base classes: Object, Input, Output
|   `-- service.hpp                  # Base class: Service (execute, getName, getExecutionTime)
|-- 5-homography-estimation/
|   |-- V0-homography-algorithm.cpp  # Cài đặt giải DLT 8x8, kiểm tra thẳng hàng, RANSAC loop
|   |-- V0-homography-controller.cpp # Cài đặt Service OOP, xuất CSV/JSON kết quả
|   |-- V0-homography-config.hpp     # Khai báo đọc cấu hình INI
|   `-- V0-homography-config.cpp     # Cài đặt parser cấu hình configs/stage5.ini
`-- utils/
    `-- timer.hpp                    # Đo thời gian Profiling::measureMs
```

---

## 4. Cấu hình (`configs/stage5.ini`)

```ini
[homography]
max_iterations = 1000
inlier_threshold = 3.0
seed = 42
```

---

## 5. Hướng dẫn biên dịch và kiểm thử

### 5.1. Biên dịch
```bash
# Tạo thư mục build và sinh cấu hình
cmake -B build

# Biên dịch toàn bộ
cmake --build build
```

### 5.2. Chạy bộ Unit Test tự động
Dự án đi kèm bộ 13 test case tổng hợp kiểm thử toàn diện mọi trường hợp toán học và nghiệp vụ:
```bash
./build/test_stage5
```

Danh sách 13 test case:
1. `test_homography_identity`: Ma trận đơn vị ánh xạ điểm về chính nó.
2. `test_dlt_pure_translation`: 4-point DLT phục hồi chính xác phép tịnh tiến thuần túy.
3. `test_dlt_affine_scale_rotation`: Phục hồi chính xác phép quay và phóng đại.
4. `test_dlt_projective_warp`: Phục hồi chính xác biến đổi phối cảnh tổng quát.
5. `test_collinear_point_detection`: Phát hiện và loại bỏ các điểm thẳng hàng suy biến.
6. `test_ransac_clean_data`: Dữ liệu sạch 100% inlier phục hồi ma trận gốc với sai số $< 10^{-3}$.
7. `test_ransac_heavy_outliers`: Dữ liệu nhiễu cao (50% outlier) loại bỏ toàn bộ outlier và tìm đủ 100% inlier thực.
8. `test_determinism_across_runs`: Đảm bảo tính xác định tuyệt đối giữa các lần chạy cùng seed.
9. `test_polymorphic_service_controller`: Kiểm tra gọi đa hình qua con trỏ `Service*` và đo thời gian.
10. `test_object_contracts`: Kiểm tra các phương thức `clone()`, `clear()`, `printInfo()`, `getType()`.
11. `test_config_io`: Kiểm tra serialize và deserialize file cấu hình INI.
12. `test_output_serialization`: Kiểm tra xuất kết quả ra file JSON và CSV.
13. `test_generate_worked_example`: Sinh dữ liệu mẫu minh họa cho notebook báo cáo.

---

## 6. Định dạng xuất dữ liệu

### File JSON (`output/stage5_example.json`)
```json
{
  "stage": "Stage 5 - Homography Estimation",
  "version": "V0",
  "total_matches": 60,
  "inlier_count": 36,
  "inlier_ratio": 0.6,
  "avg_inlier_error": 0.246784,
  "iterations_used": 1000,
  "timing": {
    "sampling_ms": 0.162,
    "dlt_solve_ms": 1.118,
    "evaluation_ms": 2.193,
    "total_ms": 3.847
  },
  "homography": [
    [1.0352451, -0.18197994, 39.674558],
    [0.18259887, 1.0340777, -25.295897],
    [0.00015003811, -7.9901246e-05, 1]
  ],
  "inlier_indices": [0, 1, 2, ..., 35]
}
```

