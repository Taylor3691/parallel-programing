/**
 * @file V1-matching.hpp
 * @brief Khai báo giao diện Stage 4 V1 (Basic CUDA): so khớp vét cạn khoảng cách Hamming + Lowe's Ratio Test.
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-11-30
 */

#pragma once

#include "V0-mactching.hpp"

/**
 * @brief Top-level V1 (Basic CUDA) execution function for Stage 4 brute-force Hamming matching.
 *
 * Uses a 1D CUDA grid (1 thread per query descriptor of image A, block = 256). Each thread scans
 * every descriptor of image B in global memory, keeps the best / second-best Hamming distance and
 * applies the distance threshold and Lowe ratio test. The optional cross-check runs as a second
 * kernel. Match order, distances, ratios and rejected_count are identical to
 * V0__matching_brute_force().
 *
 * @param input Stage 4 input containing the descriptor sets of image A and image B.
 * @param config Matching configuration (identical parameters to V0).
 * @param out_transfer_ms Optional pointer to accumulate H2D + D2H transfer time in ms.
 * @return Stage4Output Matches, counters and kernel timings.
 */
Stage4Output V1_match(
    const Stage4Input& input,
    const MatchingConfig& config,
    double* out_transfer_ms = nullptr
);
