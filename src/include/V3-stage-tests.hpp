/**
 * @file V3-stage-tests.hpp
 * @brief Khai báo các điểm vào kiểm thử và benchmark độc lập (pure C++17) cho các stage CUDA V3.
 * @authors Nguyễn Tấn Hùng (23122007), Lê Đức Thành (23120165), Hoàng Minh Trung (23122014), Hoàng Ngọc (23120146)
 * @date 2026-12-05
 * @history
 *   - 2026-12-02 | Nguyễn Tấn Hùng (23122007): Thêm entry point kiểm thử/benchmark Stage 1 V3.
 *   - 2026-12-03 | Lê Đức Thành (23120165): Thêm entry point kiểm thử/benchmark Stage 3 V3.
 *   - 2026-12-04 | Hoàng Minh Trung (23122014): Thêm entry point kiểm thử/benchmark Stage 4 & Stage 6 V3.
 *   - 2026-12-05 | Hoàng Ngọc (23120146): Sửa lỗi biên dịch tích hợp V3.
 */

#pragma once

#include "V0-BRIEF.hpp"
#include "V0-mactching.hpp"
#include "V0-warping-blending.hpp"
#include "image.hpp"

#include <vector>

// =========================================================================
// Stage 1 (V3)
// =========================================================================

/**
 * @struct V3Stage1BenchMetrics
 * @brief Aggregated GPU-only timing comparison (ms) for Stage 1 V2 vs V3 across a stereo pair.
 */
struct V3Stage1BenchMetrics {
    double v2_gray_ms = 0.0;
    double v2_blur_ms = 0.0;
    double v2_total_ms = 0.0;
    double v3_gray_h_ms = 0.0;
    double v3_blur_v_ms = 0.0;
    double v3_total_ms = 0.0;
};

/**
 * @brief Runs Stage 1 V3 (fused grayscale + separable 5-tap blur) in isolation on a single image.
 */
GrayImage V3_test_stage1_standalone(const ColorImage& img);

/**
 * @brief Benchmarks Stage 1 V2 vs V3 GPU execution time on a pair of images using 2 CUDA streams.
 */
V3Stage1BenchMetrics V3_bench_stage1_pair(
    const ColorImage& imgA,
    const ColorImage& imgB,
    int warmup_runs,
    int timed_runs
);

// =========================================================================
// Stage 3 (V3) -- @authors Lê Đức Thành (23120165)
// =========================================================================

/**
 * @brief Runs Stage 3 V3 in isolation on a single Stage3Input for bit-exactness verification.
 */
Stage3Output V3_test_stage3_standalone(
    const Stage3Input& input,
    const BriefConfig& cfg
);

/**
 * @brief Benchmarks GPU-resident Stage 3 V2 vs V3 on a dual-image pair using 2 concurrent streams.
 */
void V3_benchmark_stage3_pair_v2_vs_v3(
    const Stage3Input& input_a,
    const Stage3Input& input_b,
    const BriefConfig& cfg,
    int runs,
    double& out_v2_gpu_ms,
    double& out_v3_gpu_ms
);

// =========================================================================
// Stage 4 (V3) -- @authors Hoàng Minh Trung (23122014)
// =========================================================================

/**
 * @struct V3Stage4BenchMetrics
 * @brief Averaged GPU-only Stage 4 timing (ms), V2 vs V3, for one descriptor pair.
 */
struct V3Stage4BenchMetrics {
    int num_a = 0;
    int num_b = 0;
    int match_count = 0;
    double v2_hamming_ms = 0.0;  ///< V2 s4_hamming (brute-force kernel)
    double v2_filter_ms = 0.0;   ///< V2 s4_filter_gpu (cross-check, if enabled, + compaction)
    double v3_hamming_ms = 0.0;  ///< V3 s4_hamming (tiled kernel)
    double v3_filter_ms = 0.0;   ///< V3 s4_filter_gpu
    double d2h_ms = 0.0;         ///< V3 s4_d2h
};

/**
 * @brief Runs Stage 4 V3 in isolation: uploads the descriptors, launches V3_stage4_launch, and
 *        rebuilds the Stage4Output (same order and optional distance sort as V1/V0).
 * @throws std::length_error If a descriptor count exceeds INT_MAX (as V1_match).
 * Empty input returns an empty output without touching the GPU (as V1_match).
 */
Stage4Output V3_test_stage4_standalone(const Stage4Input& input, const MatchingConfig& cfg);

/**
 * @brief Benchmarks Stage 4 V2 vs V3 (GPU event times) on one descriptor pair, averaged over
 *        timed_runs runs after warmup_runs runs. Throws std::runtime_error if the two versions
 *        ever disagree on the match count. Empty input returns zeroed metrics.
 */
V3Stage4BenchMetrics V3_bench_stage4_v2_vs_v3(
    const Stage4Input& input,
    const MatchingConfig& cfg,
    int warmup_runs,
    int timed_runs
);

// =========================================================================
// Stage 6 (V3) -- @authors Hoàng Minh Trung (23122014)
// =========================================================================

/**
 * @struct V3Stage6BenchMetrics
 * @brief Averaged GPU-only Stage 6 timing (ms) and VRAM comparison, V2 vs V3, for one image pair.
 */
struct V3Stage6BenchMetrics {
    int canvas_w = 0;
    int canvas_h = 0;
    double v2_gpu_ms = 0.0;      ///< V2 s6_wall
    double v2_d2h_ms = 0.0;      ///< V2 s6_d2h
    double v3_mask_ms = 0.0;     ///< V3 s6_mask_b
    double v3_dt_ms = 0.0;       ///< V3 s6_dtB (transpose + row DT + transpose + column DT)
    double v3_blend_ms = 0.0;    ///< V3 s6_blend (fused warp-B + blend)
    double v3_gpu_ms = 0.0;      ///< V3 s6_wall
    double v3_d2h_ms = 0.0;      ///< V3 s6_d2h
    double v2_bytes_per_px = 0.0;  ///< VRAM of the Stage 6 canvas buffers / canvas pixels
    double v3_bytes_per_px = 0.0;
};

/**
 * @brief Runs the V3 distance transform (transpose + row DT + transpose + column DT) on one 0/255 mask.
 *        Result must equal the V0 edge distance map. Row-major, size width * height.
 * @throws std::invalid_argument If the mask is empty.
 */
std::vector<int> V3_test_dist_transform_transposed(const GrayImage& mask);

/**
 * @brief Runs Stage 6 V3 in isolation: uploads A and B, computes the canvas, launches
 *        V3_stage6_launch and rebuilds the panorama from the pinned output buffer.
 * @throws std::invalid_argument In the same cases as V0/V1 (bad images, H, canvas limit).
 * @throws std::length_error If the canvas exceeds a CUDA 2D grid limit.
 */
ColorImage V3_test_stage6_standalone(
    const ColorImage& imgA,
    const ColorImage& imgB,
    const HomographyMatrix& homography,
    const WarpingBlendingConfig& cfg
);

/// One (A, B, H) input for V3_test_stage6_reuse_workspace.
struct V3Stage6Case {
    ColorImage imgA;
    ColorImage imgB;
    HomographyMatrix homography;
};

/**
 * @brief Runs every case sequentially through ONE GpuPipelineWorkspace (canvas size may change
 *        between cases, exercising buffer reuse and growth) and returns the panoramas in order.
 * @throws std::invalid_argument In the same cases as V0/V1 (bad images, H, canvas limit).
 * @throws std::length_error If the canvas exceeds a CUDA 2D grid limit.
 */
std::vector<ColorImage> V3_test_stage6_reuse_workspace(
    const std::vector<V3Stage6Case>& cases,
    const WarpingBlendingConfig& cfg
);

/**
 * @brief Benchmarks Stage 6 V2 vs V3 (GPU event times) on one pair, averaged over timed_runs
 *        runs after warmup_runs runs.
 */
V3Stage6BenchMetrics V3_bench_stage6_v2_vs_v3(
    const ColorImage& imgA,
    const ColorImage& imgB,
    const HomographyMatrix& homography,
    const WarpingBlendingConfig& cfg,
    int warmup_runs,
    int timed_runs
);
