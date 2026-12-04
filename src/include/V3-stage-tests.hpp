/**
 * @file V3-stage-tests.hpp
 * @brief Pure C++17 standalone test and benchmark entry points for V3 CUDA stages.
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-12-04
 *
 * Each stage owns one clearly separated section below ("Stage N") so that the per-stage branches
 * can be concatenated without conflicts.
 */

#pragma once

#include "V0-mactching.hpp"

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
