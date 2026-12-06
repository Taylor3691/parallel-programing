/**
 * @file V1-homography.hpp
 * @brief Khai báo giao diện Stage 5 V1 (Basic CUDA): ước lượng Homography bằng RANSAC + 4-Point Normalized DLT.
 * @authors Lê Đức Thành (23120165)
 * @date 2026-11-30
 */

#pragma once

#include "V0-homography.hpp"

/**
 * @brief Top-level V1 (Basic CUDA) execution function for Stage 5 Homography estimation.
 *
 * Pre-generates the deterministic LCG 4-point sample table on Host, then launches two
 * 1D CUDA kernels (1 thread per RANSAC hypothesis, FP64 precision):
 *   1. v1_ransac_dlt_kernel: collinearity check + Hartley normalization + 8x8 Gaussian elimination
 *   2. v1_ransac_eval_kernel: reprojection error evaluation and inlier counting across all matches
 *
 * @param input Stage 5 input containing matched 2D point correspondences.
 * @param config Homography RANSAC configuration (identical parameters to V0).
 * @param out_transfer_ms Optional pointer to accumulate H2D + D2H transfer time in ms.
 * @return Stage5Output Best homography, inlier indices/count, and step timings.
 */
Stage5Output V1_estimate_homography(
    const Stage5Input& input,
    const HomographyConfig& config,
    double* out_transfer_ms = nullptr
);

/**
 * @brief Compatibility overload accepting Stage4Input and Stage4Output directly from Stage 4.
 */
Stage5Output V1_estimate_homography(
    const Stage4Input& stage4Input,
    const Stage4Output& stage4Output,
    const HomographyConfig& config,
    double* out_transfer_ms = nullptr
);
