/**
 * @file V1-BRIEF.hpp
 * @brief Khai báo giao diện Stage 3 V1 (Basic CUDA): trích xuất vector mô tả nhị phân BRIEF-256.
 * @authors Lê Đức Thành (23120165)
 * @date 2026-11-30
 */

#pragma once

#include "V0-BRIEF.hpp"

/**
 * @brief Top-level V1 (Basic CUDA) execution function for Stage 3 BRIEF-256 keypoint description.
 *
 * Uses a 1D CUDA grid (1 thread per keypoint, block = 256) with the 256 sampling pairs
 * stored in global memory and 8 uint32_t descriptor words packed in registers.
 * Output descriptors match V0 100% bit-for-bit in the exact same keypoint order.
 *
 * @param input Stage 3 input containing grayscale/blurred image and keypoints.
 * @param config BRIEF configuration (identical parameters to V0).
 * @param out_transfer_ms Optional pointer to accumulate H2D + D2H transfer time in ms.
 * @return Stage3Output Described keypoints, exact skipped_border_keypoints, and kernel timings.
 */
Stage3Output V1_description_BRIEF(
    const Stage3Input& input,
    const BriefConfig& config,
    double* out_transfer_ms = nullptr
);

/**
 * @brief Compatibility overload accepting Stage2Output directly from Stage 2.
 */
Stage3Output V1_description_BRIEF(
    const Stage2Output& stage2Output,
    const BriefConfig& config,
    double* out_transfer_ms = nullptr
);
