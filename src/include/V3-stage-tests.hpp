/**
 * @file V3-stage-tests.hpp
 * @brief Pure C++17 standalone test and benchmark entry points for V3 CUDA stages.
 * @date 2026-12-02
 */

#pragma once

#include "image.hpp"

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
