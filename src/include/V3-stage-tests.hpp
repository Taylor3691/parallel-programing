/**
 * @file V3-stage-tests.hpp
 * @brief Pure C++17 prototype declarations for isolated V3 stage unit tests and microbenchmarks.
 * @authors Lê Đức Thành (23120165)
 * @date 2026-12-03
 */

#pragma once

#include "V0-BRIEF.hpp"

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
