/**
 * @file V0-homography-algorithm.cpp
 * @brief Giải hệ 8x8 bằng khử Gauss cho Hartley Normalized DLT và đánh giá đồng thuận RANSAC.
 * @authors Lê Đức Thành (23120165), Hoàng Ngọc (23120146)
 * @date 2026-10-25
 */

#include "V0-homography.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

bool V0__homography_validate_input(const Stage5Input& input) {
    if (input.correspondences.size() < 4) {
        return false;
    }
    for (const auto& c : input.correspondences) {
        if (!std::isfinite(c.pt_a.x) || !std::isfinite(c.pt_a.y) ||
            !std::isfinite(c.pt_b.x) || !std::isfinite(c.pt_b.y)) {
            return false;
        }
    }
    return true;
}

std::array<int, 4> V0__homography_sample_4_points(int total_points, uint32_t& rng_state) {
    std::array<int, 4> indices = {-1, -1, -1, -1};
    int count = 0;

    while (count < 4) {
        // Bộ sinh số giả ngẫu nhiên LCG (hằng số Knuth / Numerical Recipes)
        rng_state = rng_state * 1664525u + 1013904223u;
        int candidate = static_cast<int>(rng_state % static_cast<uint32_t>(total_points));

        bool duplicate = false;
        for (int i = 0; i < count; ++i) {
            if (indices[i] == candidate) {
                duplicate = true;
                break;
            }
        }

        if (!duplicate) {
            indices[count++] = candidate;
        }
    }

    return indices;
}

bool V0__homography_check_collinear(const Point2D& p1, const Point2D& p2, const Point2D& p3, double eps) {
    // Tích có hướng (gấp đôi diện tích có hướng của tam giác): (x2 - x1)*(y3 - y1) - (x3 - x1)*(y2 - y1)
    double cross = static_cast<double>(p2.x - p1.x) * static_cast<double>(p3.y - p1.y) -
                   static_cast<double>(p3.x - p1.x) * static_cast<double>(p2.y - p1.y);
    return std::abs(cross) < eps;
}

bool V0__homography_check_subset_collinear(
    const std::vector<PointCorrespondence>& correspondences,
    const std::array<int, 4>& indices
) {
    const Point2D& a0 = correspondences[indices[0]].pt_a;
    const Point2D& a1 = correspondences[indices[1]].pt_a;
    const Point2D& a2 = correspondences[indices[2]].pt_a;
    const Point2D& a3 = correspondences[indices[3]].pt_a;

    const Point2D& b0 = correspondences[indices[0]].pt_b;
    const Point2D& b1 = correspondences[indices[1]].pt_b;
    const Point2D& b2 = correspondences[indices[2]].pt_b;
    const Point2D& b3 = correspondences[indices[3]].pt_b;

    // Kiểm tra cả 4 bộ ba điểm trong ảnh A
    if (V0__homography_check_collinear(a0, a1, a2) ||
        V0__homography_check_collinear(a0, a1, a3) ||
        V0__homography_check_collinear(a0, a2, a3) ||
        V0__homography_check_collinear(a1, a2, a3)) {
        return true;
    }

    // Kiểm tra cả 4 bộ ba điểm trong ảnh B
    if (V0__homography_check_collinear(b0, b1, b2) ||
        V0__homography_check_collinear(b0, b1, b3) ||
        V0__homography_check_collinear(b0, b2, b3) ||
        V0__homography_check_collinear(b1, b2, b3)) {
        return true;
    }

    return false;
}

bool V0__homography_compute_normalization_matrix(
    const std::array<Point2D, 4>& pts,
    HomographyMatrix& out_T,
    HomographyMatrix& out_inv_T
) {
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (int i = 0; i < 4; ++i) {
        sum_x += pts[i].x;
        sum_y += pts[i].y;
    }
    double mean_x = sum_x * 0.25;
    double mean_y = sum_y * 0.25;

    double dist_sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        double dx = static_cast<double>(pts[i].x) - mean_x;
        double dy = static_cast<double>(pts[i].y) - mean_y;
        dist_sum += std::sqrt(dx * dx + dy * dy);
    }
    double avg_dist = dist_sum * 0.25;
    if (avg_dist < 1e-12) {
        return false; // Các điểm trùng nhau
    }

    double s = std::sqrt(2.0) / avg_dist;

    out_T.data = {
        s,   0.0, -s * mean_x,
        0.0, s,   -s * mean_y,
        0.0, 0.0, 1.0
    };

    out_inv_T.data = {
        1.0 / s, 0.0,     mean_x,
        0.0,     1.0 / s, mean_y,
        0.0,     0.0,     1.0
    };

    return true;
}

bool V0__homography_solve_4pt_dlt(
    const std::vector<PointCorrespondence>& correspondences,
    const std::array<int, 4>& indices,
    HomographyMatrix& out_H
) {
    // 1. Trích xuất 4 cặp điểm tương ứng
    std::array<Point2D, 4> pts_b;
    std::array<Point2D, 4> pts_a;
    for (int i = 0; i < 4; ++i) {
        pts_b[i] = correspondences[indices[i]].pt_b;
        pts_a[i] = correspondences[indices[i]].pt_a;
    }

    // 2. Tính ma trận chuẩn hóa tọa độ Hartley
    HomographyMatrix T_b, inv_T_b;
    HomographyMatrix T_a, inv_T_a;
    if (!V0__homography_compute_normalization_matrix(pts_b, T_b, inv_T_b) ||
        !V0__homography_compute_normalization_matrix(pts_a, T_a, inv_T_a)) {
        return false;
    }

    // Hệ tuyến tính 8x8: M * h = b trên tọa độ đã chuẩn hóa (Hartley Normalized DLT).
    // Mỗi cặp điểm (x_b, y_b) -> (x_a, y_a) đóng góp hai phương trình:
    //   h00*x + h01*y + h02 - u*x*h20 - u*y*h21 = u
    //   h10*x + h11*y + h12 - v*x*h20 - v*y*h21 = v
    std::array<std::array<double, 8>, 8> M{};
    std::array<double, 8> b{};

    for (int i = 0; i < 4; ++i) {
        double x = T_b.data[0] * pts_b[i].x + T_b.data[2];
        double y = T_b.data[4] * pts_b[i].y + T_b.data[5];
        double u = T_a.data[0] * pts_a[i].x + T_a.data[2];
        double v = T_a.data[4] * pts_a[i].y + T_a.data[5];

        int row1 = 2 * i;
        int row2 = 2 * i + 1;

        // Phương trình 1: x_a
        M[row1][0] = x;
        M[row1][1] = y;
        M[row1][2] = 1.0;
        M[row1][3] = 0.0;
        M[row1][4] = 0.0;
        M[row1][5] = 0.0;
        M[row1][6] = -u * x;
        M[row1][7] = -u * y;
        b[row1]    = u;

        // Phương trình 2: y_a
        M[row2][0] = 0.0;
        M[row2][1] = 0.0;
        M[row2][2] = 0.0;
        M[row2][3] = x;
        M[row2][4] = y;
        M[row2][5] = 1.0;
        M[row2][6] = -v * x;
        M[row2][7] = -v * y;
        b[row2]    = v;
    }

    // Khử Gauss với chọn phần tử trụ cục bộ (partial pivoting)
    for (int col = 0; col < 8; ++col) {
        // 1. Chọn phần tử trụ (pivot)
        int max_row = col;
        double max_val = std::abs(M[col][col]);
        for (int r = col + 1; r < 8; ++r) {
            double val = std::abs(M[r][col]);
            if (val > max_val) {
                max_val = val;
                max_row = r;
            }
        }

        if (max_val < 1e-12) {
            return false; // Ma trận gần suy biến
        }

        // Hoán đổi hàng trụ
        if (max_row != col) {
            std::swap(M[col], M[max_row]);
            std::swap(b[col], b[max_row]);
        }

        // 2. Khử các phần tử bên dưới hàng trụ
        for (int r = col + 1; r < 8; ++r) {
            double factor = M[r][col] / M[col][col];
            b[r] -= factor * b[col];
            for (int c = col; c < 8; ++c) {
                M[r][c] -= factor * M[col][c];
            }
        }
    }

    // 3. Thế ngược để tìm ma trận homography chuẩn hóa H_norm
    HomographyMatrix H_norm;
    H_norm.data[8] = 1.0;
    for (int r = 7; r >= 0; --r) {
        double sum = b[r];
        for (int c = r + 1; c < 8; ++c) {
            sum -= M[r][c] * H_norm.data[c];
        }
        H_norm.data[r] = sum / M[r][r];
        if (!std::isfinite(H_norm.data[r])) {
            return false;
        }
    }

    // 4. Giải chuẩn hóa: H = T_a^-1 * H_norm * T_b
    HomographyMatrix H = inv_T_a * H_norm * T_b;
    H.normalize();

    out_H = H;
    return true;
}

double V0__homography_compute_error(const HomographyMatrix& H, const PointCorrespondence& corr) {
    Point2D proj = H.project(corr.pt_b);
    double dx = static_cast<double>(corr.pt_a.x - proj.x);
    double dy = static_cast<double>(corr.pt_a.y - proj.y);
    return std::sqrt(dx * dx + dy * dy);
}

int V0__homography_count_inliers(
    const HomographyMatrix& H,
    const std::vector<PointCorrespondence>& correspondences,
    double threshold,
    std::vector<int>& out_inliers,
    double& out_avg_error
) {
    out_inliers.clear();
    double total_err = 0.0;

    for (int i = 0; i < static_cast<int>(correspondences.size()); ++i) {
        double err = V0__homography_compute_error(H, correspondences[i]);
        if (err <= threshold) {
            out_inliers.push_back(i);
            total_err += err;
        }
    }

    out_avg_error = out_inliers.empty() ? 0.0 : (total_err / out_inliers.size());
    return static_cast<int>(out_inliers.size());
}

Stage5Output V0__homography_RANSAC(
    const Stage5Input& input,
    const HomographyConfig& config
) {
    Stage5Output output;
    if (!V0__homography_validate_input(input)) {
        return output;
    }

    const auto& correspondences = input.correspondences;
    int total_points = static_cast<int>(correspondences.size());
    output.total_matches = total_points;

    uint32_t rng_state = (config.seed == 0) ? 42u : config.seed;

    HomographyMatrix best_H;
    std::vector<int> best_inliers;
    int best_inlier_count = 0;
    double best_avg_error = 1e9;

    auto total_start = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < config.max_iterations; ++iter) {
        // Bước 2: Lấy mẫu ngẫu nhiên 4 điểm
        auto s_start = std::chrono::high_resolution_clock::now();
        std::array<int, 4> sample_indices = V0__homography_sample_4_points(total_points, rng_state);
        auto s_end = std::chrono::high_resolution_clock::now();
        output.timing.sampling_ms += std::chrono::duration<double, std::milli>(s_end - s_start).count();

        // Bước 3: Kiểm tra suy biến (thẳng hàng)
        if (V0__homography_check_subset_collinear(correspondences, sample_indices)) {
            continue;
        }

        // Bước 4: Giải 4-Point DLT
        HomographyMatrix H_candidate;
        auto dlt_start = std::chrono::high_resolution_clock::now();
        bool solve_ok = V0__homography_solve_4pt_dlt(correspondences, sample_indices, H_candidate);
        auto dlt_end = std::chrono::high_resolution_clock::now();
        output.timing.dlt_solve_ms += std::chrono::duration<double, std::milli>(dlt_end - dlt_start).count();

        if (!solve_ok) {
            continue;
        }

        // Bước 5 & 6: Đánh giá đồng thuận và đếm inlier
        std::vector<int> current_inliers;
        double current_avg_error = 0.0;
        auto eval_start = std::chrono::high_resolution_clock::now();
        int current_inlier_count = V0__homography_count_inliers(
            H_candidate, correspondences, config.inlier_threshold,
            current_inliers, current_avg_error
        );
        auto eval_end = std::chrono::high_resolution_clock::now();
        output.timing.evaluation_ms += std::chrono::duration<double, std::milli>(eval_end - eval_start).count();

        // Cập nhật giả thuyết đồng thuận tốt nhất
        if (current_inlier_count > best_inlier_count ||
            (current_inlier_count == best_inlier_count && current_avg_error < best_avg_error)) {
            best_inlier_count = current_inlier_count;
            best_avg_error = current_avg_error;
            best_H = H_candidate;
            best_inliers = std::move(current_inliers);
        }
    }

    auto total_end = std::chrono::high_resolution_clock::now();
    output.timing.total_ms = std::chrono::duration<double, std::milli>(total_end - total_start).count();

    output.homography = best_H;
    output.inlier_indices = std::move(best_inliers);
    output.inlier_count = best_inlier_count;
    output.inlier_ratio = (total_points > 0) ? (static_cast<double>(best_inlier_count) / total_points) : 0.0;
    output.avg_inlier_error = (best_inlier_count > 0) ? best_avg_error : 0.0;
    output.iterations_used = config.max_iterations;

    return output;
}

Stage5Output V0__homography_RANSAC(
    const Stage4Input& stage4Input,
    const Stage4Output& stage4Output,
    const HomographyConfig& config
) {
    Stage5Input input(stage4Input, stage4Output);
    return V0__homography_RANSAC(input, config);
}
