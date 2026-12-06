/**
 * @file V1-warping-blending.hpp
 * @brief Khai báo giao diện Stage 6 V1 (Basic CUDA): biến đổi phối cảnh ngược và Feather Blending.
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-11-30
 */

#pragma once

#include "V0-warping-blending.hpp"

#include <vector>

/**
 * @brief Top-level V1 (Basic CUDA) execution function for Stage 6 warping and feather blending.
 *
 * The canvas size, origin and H^-1 are computed on the host exactly as V0 does (same exceptions).
 * Four GPU steps follow: (1) inverse bilinear warp of A and B (2D grid, 1 thread per canvas pixel),
 * (2) row pass and (3) column pass of a separable L1 distance transform for each mask
 * (1 thread per row / column), (4) feather blend (1 thread per canvas pixel).
 * The device code uses the same expression order as V0 and is built with --fmad=false, so masks,
 * warped images and panorama are expected to be bit-exact to V0__warping_blending_process().
 *
 * Timing convention: canvas_ms is host time, warping_ms and blending_ms are CUDA-event kernel times,
 * total_ms is their sum (no transfers, allocation or host flatten/unflatten).
 *
 * @param input Two RGB images and the homography mapping B to A.
 * @param config Canvas size limit (same meaning as V0).
 * @param out_transfer_ms Optional pointer to accumulate H2D + D2H transfer time in ms.
 * @param keep_intermediates If true, also downloads warped_a/b and mask_a/b (for verification);
 *        if false, only the panorama is downloaded (benchmark mode).
 * @return Stage6Output Panorama, geometry and timing (intermediates only if requested).
 * @throws std::invalid_argument In the same cases as V0.
 * @throws std::length_error If canvas height exceeds 65535 * 16 rows (CUDA gridDim.y limit of the 2D warp
 *         grid; V0 has no such limit, unreachable for real image pairs), or if a 1D launch would need
 *         more than INT_MAX blocks (same note).
 */
Stage6Output V1_warping_blending(
    const Stage6Input& input,
    const WarpingBlendingConfig& config = {},
    double* out_transfer_ms = nullptr,
    bool keep_intermediates = false
);

/**
 * @brief Test hook: separable L1 distance transform of one 0/255 mask on the GPU.
 *
 * Result must equal the V0 edge distance map (distance to the nearest invalid pixel or canvas border).
 *
 * @param mask Binary mask (0 = invalid, non-zero = valid).
 * @param out_transfer_ms Optional pointer to accumulate H2D + D2H transfer time in ms.
 * @return std::vector<int> Row-major distances, size width * height.
 * @throws std::invalid_argument If the mask is empty.
 */
std::vector<int> V1__warping_blending_edge_distances(
    const GrayImage& mask,
    double* out_transfer_ms = nullptr
);
