/**
 * @file V1-homography.cu
 * @brief Triển khai Stage 5 V1 (Basic CUDA): ước lượng ma trận Homography 3x3 bằng RANSAC + Normalized 4-Point DLT (FP64).
 * @authors Lê Đức Thành (23120165)
 * @date 2026-11-30
 */

#include "V1-homography.hpp"

#include "cuda_buffer.cuh"
#include "cuda_common.cuh"
#include "cuda_device_types.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int kRansacBlockSize = 128;

/**
 * @brief Kiểm tra 3 điểm có gần thẳng hàng hay không bằng tích có hướng (tránh ma trận suy biến trong DLT).
 */
__device__ bool d_check_collinear(
    float x1, float y1,
    float x2, float y2,
    float x3, float y3
) {
    double cross = static_cast<double>(x2 - x1) * static_cast<double>(y3 - y1) -
                   static_cast<double>(x3 - x1) * static_cast<double>(y2 - y1);
    return fabs(cross) < 1e-4;
}

/**
 * @brief Chuẩn hóa Hartley cho tập 4 điểm: tịnh tiến tâm về gốc (0, 0) và co giãn sao cho khoảng cách trung bình bằng sqrt(2) để ổn định số học.
 */
__device__ bool d_compute_normalization(
    const float xs[4],
    const float ys[4],
    double T[9],
    double inv_T[9]
) {
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (int i = 0; i < 4; ++i) {
        sum_x += xs[i];
        sum_y += ys[i];
    }
    double mean_x = sum_x * 0.25;
    double mean_y = sum_y * 0.25;

    double dist_sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        double dx = static_cast<double>(xs[i]) - mean_x;
        double dy = static_cast<double>(ys[i]) - mean_y;
        dist_sum += sqrt(dx * dx + dy * dy);
    }
    double avg_dist = dist_sum * 0.25;
    if (avg_dist < 1e-12) {
        return false;
    }

    double s = sqrt(2.0) / avg_dist;

    T[0] = s;   T[1] = 0.0; T[2] = -s * mean_x;
    T[3] = 0.0; T[4] = s;   T[5] = -s * mean_y;
    T[6] = 0.0; T[7] = 0.0; T[8] = 1.0;

    inv_T[0] = 1.0 / s; inv_T[1] = 0.0;     inv_T[2] = mean_x;
    inv_T[3] = 0.0;     inv_T[4] = 1.0 / s; inv_T[5] = mean_y;
    inv_T[6] = 0.0;     inv_T[7] = 0.0;     inv_T[8] = 1.0;

    return true;
}

// Nhân hai ma trận 3x3 (FP64) để giải chuẩn hóa H = T_dst^-1 * H_norm * T_src.
__device__ void d_matmul3x3(const double A[9], const double B[9], double C[9]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                           A[r * 3 + 1] * B[1 * 3 + c] +
                           A[r * 3 + 2] * B[2 * 3 + c];
        }
    }
}

/**
 * @brief Kernel 1 (1 thread/giả thuyết RANSAC): kiểm tra thẳng hàng, chuẩn hóa Hartley,
 *        khử Gauss hệ tuyến tính 8x8 (FP64) và giải chuẩn hóa để tìm ma trận Homography H_i.
 */
__global__ void v1_ransac_dlt_kernel(
    const DeviceCorrespondence* __restrict__ d_corrs,
    const int* __restrict__ d_samples,
    int max_iterations,
    double* __restrict__ d_H,
    std::uint8_t* __restrict__ d_valid
) {
    int iter = blockIdx.x * blockDim.x + threadIdx.x;
    if (iter >= max_iterations) {
        return;
    }

    int base = iter * 4;
    float ax[4];
    float ay[4];
    float bx[4];
    float by[4];
    for (int i = 0; i < 4; ++i) {
        DeviceCorrespondence c = d_corrs[d_samples[base + i]];
        ax[i] = c.ax;
        ay[i] = c.ay;
        bx[i] = c.bx;
        by[i] = c.by;
    }

    // Kiểm tra suy biến: toàn bộ 4 bộ ba điểm ở ảnh A và 4 bộ ba điểm ở ảnh B
    if (d_check_collinear(ax[0], ay[0], ax[1], ay[1], ax[2], ay[2]) ||
        d_check_collinear(ax[0], ay[0], ax[1], ay[1], ax[3], ay[3]) ||
        d_check_collinear(ax[0], ay[0], ax[2], ay[2], ax[3], ay[3]) ||
        d_check_collinear(ax[1], ay[1], ax[2], ay[2], ax[3], ay[3]) ||
        d_check_collinear(bx[0], by[0], bx[1], by[1], bx[2], by[2]) ||
        d_check_collinear(bx[0], by[0], bx[1], by[1], bx[3], by[3]) ||
        d_check_collinear(bx[0], by[0], bx[2], by[2], bx[3], by[3]) ||
        d_check_collinear(bx[1], by[1], bx[2], by[2], bx[3], by[3])) {
        d_valid[iter] = 0;
        return;
    }

    double T_b[9];
    double inv_T_b[9];
    double T_a[9];
    double inv_T_a[9];
    if (!d_compute_normalization(bx, by, T_b, inv_T_b) ||
        !d_compute_normalization(ax, ay, T_a, inv_T_a)) {
        d_valid[iter] = 0;
        return;
    }

    double M[8][8];
    double rhs[8];
    for (int i = 0; i < 4; ++i) {
        double x = T_b[0] * bx[i] + T_b[2];
        double y = T_b[4] * by[i] + T_b[5];
        double u = T_a[0] * ax[i] + T_a[2];
        double v = T_a[4] * ay[i] + T_a[5];

        int row1 = 2 * i;
        int row2 = 2 * i + 1;

        M[row1][0] = x;    M[row1][1] = y;    M[row1][2] = 1.0;
        M[row1][3] = 0.0;  M[row1][4] = 0.0;  M[row1][5] = 0.0;
        M[row1][6] = -u * x; M[row1][7] = -u * y;
        rhs[row1] = u;

        M[row2][0] = 0.0;  M[row2][1] = 0.0;  M[row2][2] = 0.0;
        M[row2][3] = x;    M[row2][4] = y;    M[row2][5] = 1.0;
        M[row2][6] = -v * x; M[row2][7] = -v * y;
        rhs[row2] = v;
    }

    // Khử Gauss với chọn phần tử trụ cục bộ (partial pivoting)
    for (int col = 0; col < 8; ++col) {
        int max_row = col;
        double max_val = fabs(M[col][col]);
        for (int r = col + 1; r < 8; ++r) {
            double val = fabs(M[r][col]);
            if (val > max_val) {
                max_val = val;
                max_row = r;
            }
        }

        if (max_val < 1e-12) {
            d_valid[iter] = 0;
            return;
        }

        if (max_row != col) {
            for (int c = 0; c < 8; ++c) {
                double tmp = M[col][c];
                M[col][c] = M[max_row][c];
                M[max_row][c] = tmp;
            }
            double tmp_b = rhs[col];
            rhs[col] = rhs[max_row];
            rhs[max_row] = tmp_b;
        }

        for (int r = col + 1; r < 8; ++r) {
            double factor = M[r][col] / M[col][col];
            rhs[r] -= factor * rhs[col];
            for (int c = col; c < 8; ++c) {
                M[r][c] -= factor * M[col][c];
            }
        }
    }

    // Thế ngược để tìm H_norm
    double H_norm[9];
    H_norm[8] = 1.0;
    for (int r = 7; r >= 0; --r) {
        double sum = rhs[r];
        for (int c = r + 1; c < 8; ++c) {
            sum -= M[r][c] * H_norm[c];
        }
        H_norm[r] = sum / M[r][r];
        if (!isfinite(H_norm[r])) {
            d_valid[iter] = 0;
            return;
        }
    }

    // Giải chuẩn hóa: H = inv_T_a * H_norm * T_b
    double tmp[9];
    double H[9];
    d_matmul3x3(inv_T_a, H_norm, tmp);
    d_matmul3x3(tmp, T_b, H);

    if (fabs(H[8]) > 1e-12) {
        double s = 1.0 / H[8];
        for (int k = 0; k < 9; ++k) {
            H[k] *= s;
        }
    }

    int h_base = iter * 9;
    for (int k = 0; k < 9; ++k) {
        d_H[h_base + k] = H[k];
    }
    d_valid[iter] = 1;
}

/**
 * @brief Kernel 2 (1 thread/giả thuyết RANSAC): chiếu toàn bộ cặp khớp qua H_i (FP64),
 *        đếm số inlier có sai số tái chiếu <= threshold và tính sai số trung bình để phá hòa.
 */
__global__ void v1_ransac_eval_kernel(
    const DeviceCorrespondence* __restrict__ d_corrs,
    int num_corrs,
    const double* __restrict__ d_H,
    const std::uint8_t* __restrict__ d_valid,
    int max_iterations,
    double inlier_threshold,
    int* __restrict__ d_counts,
    double* __restrict__ d_avg_err
) {
    int iter = blockIdx.x * blockDim.x + threadIdx.x;
    if (iter >= max_iterations) {
        return;
    }

    if (d_valid[iter] == 0) {
        d_counts[iter] = 0;
        d_avg_err[iter] = 1e9;
        return;
    }

    int h_base = iter * 9;
    double h[9];
    for (int k = 0; k < 9; ++k) {
        h[k] = d_H[h_base + k];
    }

    int count = 0;
    double total_err = 0.0;

    for (int i = 0; i < num_corrs; ++i) {
        DeviceCorrespondence c = d_corrs[i];
        double wx = h[0] * c.bx + h[1] * c.by + h[2];
        double wy = h[3] * c.bx + h[4] * c.by + h[5];
        double w  = h[6] * c.bx + h[7] * c.by + h[8];

        float proj_x = (fabs(w) < 1e-12) ? 0.0f : static_cast<float>(wx / w);
        float proj_y = (fabs(w) < 1e-12) ? 0.0f : static_cast<float>(wy / w);

        double dx = static_cast<double>(c.ax - proj_x);
        double dy = static_cast<double>(c.ay - proj_y);
        double err = sqrt(dx * dx + dy * dy);

        if (err <= inlier_threshold) {
            ++count;
            total_err += err;
        }
    }

    d_counts[iter] = count;
    d_avg_err[iter] = (count > 0) ? (total_err / count) : 0.0;
}

} // namespace

// Hàm điều phối Stage 5 V1: sinh chuỗi mẫu LCG seed=42 trên host, chạy DLT + Eval trên GPU và chọn giả thuyết tốt nhất.
Stage5Output V1_estimate_homography(
    const Stage5Input& input,
    const HomographyConfig& config,
    double* out_transfer_ms
) {
    Stage5Output output;
    if (!V0__homography_validate_input(input) ||
        config.max_iterations <= 0 ||
        !std::isfinite(config.inlier_threshold) ||
        config.inlier_threshold <= 0.0) {
        return output;
    }

    std::size_t total_points = input.correspondences.size();
    std::size_t max_iters = static_cast<std::size_t>(config.max_iterations);
    output.total_matches = static_cast<int>(total_points);

    // 1. Sinh trước chuỗi mẫu 4 điểm xác định bằng LCG trên host (khớp hoàn toàn V0)
    auto s_start = std::chrono::high_resolution_clock::now();
    uint32_t rng_state = (config.seed == 0) ? 42u : config.seed;
    std::vector<int> h_samples(max_iters * 4);
    int total_points_i32 = static_cast<int>(total_points);
    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        std::array<int, 4> sample_indices = V0__homography_sample_4_points(total_points_i32, rng_state);
        for (std::size_t j = 0; j < 4; ++j) {
            h_samples[iter * 4 + j] = sample_indices[j];
        }
    }
    auto s_end = std::chrono::high_resolution_clock::now();
    double sampling_ms = std::chrono::duration<double, std::milli>(s_end - s_start).count();

    // 2. Đóng gói các cặp điểm tương ứng sang mảng phẳng DeviceCorrespondence
    std::vector<DeviceCorrespondence> h_corrs(total_points);
    for (std::size_t i = 0; i < total_points; ++i) {
        const PointCorrespondence& c = input.correspondences[i];
        h_corrs[i] = DeviceCorrespondence{ c.pt_a.x, c.pt_a.y, c.pt_b.x, c.pt_b.y };
    }

    // 3. Nạp dữ liệu đầu vào và cấp phát buffer đầu ra trên GPU
    double transfer_ms = 0.0;

    DeviceBuffer<DeviceCorrespondence> d_corrs;
    d_corrs.copyFromHost(h_corrs.data(), h_corrs.size(), transfer_ms);

    DeviceBuffer<int> d_samples;
    d_samples.copyFromHost(h_samples.data(), h_samples.size(), transfer_ms);

    DeviceBuffer<double> d_H(max_iters * 9);
    DeviceBuffer<std::uint8_t> d_valid(max_iters);
    DeviceBuffer<int> d_counts(max_iters);
    DeviceBuffer<double> d_avg_err(max_iters);

    // 4. Chạy Kernel 1 (giải DLT) và Kernel 2 (đánh giá đồng thuận)
    int max_iters_i32 = static_cast<int>(max_iters);
    int grid_size = cudaDivUp(max_iters_i32, kRansacBlockSize);

    CudaEventTimer dlt_timer;
    dlt_timer.start();
    v1_ransac_dlt_kernel<<<grid_size, kRansacBlockSize>>>(
        d_corrs.data(),
        d_samples.data(),
        max_iters_i32,
        d_H.data(),
        d_valid.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    double dlt_ms = dlt_timer.stopMs();

    CudaEventTimer eval_timer;
    eval_timer.start();
    v1_ransac_eval_kernel<<<grid_size, kRansacBlockSize>>>(
        d_corrs.data(),
        total_points_i32,
        d_H.data(),
        d_valid.data(),
        max_iters_i32,
        config.inlier_threshold,
        d_counts.data(),
        d_avg_err.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    double eval_ms = eval_timer.stopMs();

    // 5. Tải kết quả các giả thuyết về host
    std::vector<std::uint8_t> h_valid(max_iters, 0);
    std::vector<int> h_counts(max_iters, 0);
    std::vector<double> h_avg_err(max_iters, 1e9);
    std::vector<double> h_H(max_iters * 9, 0.0);

    d_valid.copyToHost(h_valid.data(), h_valid.size(), transfer_ms);
    d_counts.copyToHost(h_counts.data(), h_counts.size(), transfer_ms);
    d_avg_err.copyToHost(h_avg_err.data(), h_avg_err.size(), transfer_ms);
    d_H.copyToHost(h_H.data(), h_H.size(), transfer_ms);

    if (out_transfer_ms != nullptr) {
        *out_transfer_ms += transfer_ms;
    }

    // 6. Chọn giả thuyết tốt nhất theo đúng thứ tự so sánh của V0
    int best_iter = -1;
    int best_inlier_count = 0;
    double best_avg_error = 1e9;

    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        if (h_valid[iter] == 0) {
            continue;
        }
        int current_count = h_counts[iter];
        double current_err = h_avg_err[iter];
        if (current_count > best_inlier_count ||
            (current_count == best_inlier_count && current_err < best_avg_error)) {
            best_inlier_count = current_count;
            best_avg_error = current_err;
            best_iter = static_cast<int>(iter);
        }
    }

    HomographyMatrix best_H;
    std::vector<int> best_inliers;
    if (best_iter >= 0) {
        std::size_t h_base = static_cast<std::size_t>(best_iter) * 9;
        for (std::size_t k = 0; k < 9; ++k) {
            best_H.data[k] = h_H[h_base + k];
        }
        double verified_avg_err = 0.0;
        V0__homography_count_inliers(
            best_H, input.correspondences, config.inlier_threshold,
            best_inliers, verified_avg_err
        );
    }

    output.homography = best_H;
    output.inlier_indices = std::move(best_inliers);
    output.inlier_count = best_inlier_count;
    output.inlier_ratio = (total_points > 0)
        ? (static_cast<double>(best_inlier_count) / static_cast<double>(total_points))
        : 0.0;
    output.avg_inlier_error = (best_inlier_count > 0) ? best_avg_error : 0.0;
    output.iterations_used = config.max_iterations;

    output.timing.sampling_ms = sampling_ms;
    output.timing.dlt_solve_ms = dlt_ms;
    output.timing.evaluation_ms = eval_ms;
    output.timing.total_ms = sampling_ms + dlt_ms + eval_ms;

    return output;
}

// Hàm điều phối Stage 5 V1: sinh chuỗi mẫu LCG seed=42 trên host, chạy DLT + Eval trên GPU và chọn giả thuyết tốt nhất.
Stage5Output V1_estimate_homography(
    const Stage4Input& stage4Input,
    const Stage4Output& stage4Output,
    const HomographyConfig& config,
    double* out_transfer_ms
) {
    Stage5Input input(stage4Input, stage4Output);
    return V1_estimate_homography(input, config, out_transfer_ms);
}
