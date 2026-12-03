/**
 * @file V3-device-stages.hpp
 * @brief Prototype declarations for V3 optimized device-resident CUDA stage launchers.
 * @authors Lê Đức Thành (23120165)
 * @date 2026-12-03
 */

#pragma once

#include "V0-BRIEF.hpp"
#include "cuda_pipeline_workspace.cuh"

/**
 * @brief Ensures the BRIEF-256 sampling pattern is uploaded once to __constant__ memory.
 */
void V3_init_stage3_pattern(
    GpuPipelineWorkspace& ws,
    const BriefConfig& cfg,
    double& out_pattern_ms,
    double& out_transfer_ms
);

/**
 * @brief Stage 3 (V3): Launches Constant-Memory + __ldg() + uint4 BRIEF-256 description
 *        and order-preserving GPU compaction + async 4-byte D2H of valid descriptor count.
 */
void V3_stage3_launch(
    V2BranchWorkspace& br,
    int width,
    int height,
    int keep_count,
    int num_tests,
    const BriefConfig& cfg,
    cudaStream_t stream,
    V2EventPair& ev_desc,
    V2EventPair& ev_valid_d2h,
    V2SyncEvent& ev_s3_done
);
