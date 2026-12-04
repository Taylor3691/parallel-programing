/**
 * @file V3-device-stages.hpp
 * @brief Prototype declarations for V3 optimized device-resident CUDA stage launchers.
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-12-04
 *
 * Each stage owns one clearly separated section below ("Stage N") so that the per-stage branches
 * can be concatenated without conflicts.
 */

#pragma once

#include "V2-device-stages.hpp"
#include "cuda_pipeline_workspace.cuh"

// =========================================================================
// Stage 4 (V3) -- @authors Hoàng Minh Trung (23122014)
// =========================================================================

/**
 * @brief Stage 4 (V3): shared-memory tiled brute-force Hamming matching + ratio test + optional
 *        cross-check + order-preserving GPU compaction.
 *
 * Same signature and contract as V2_stage4_launch() so it can replace it in the pipeline runner.
 * Descriptors of image B (or A, for the cross-check) are staged tile by tile in shared memory and
 * shared by the whole thread block; distances use 64-bit __popcll. Results are bit-exact with
 * V1/V2: same (index_a, index_b, distance, ratio), same tie rule (lowest index wins), same order.
 *
 * Preconditions: ws.branchA.d_compact_desc[0..num_a) and ws.branchB.d_compact_desc[0..num_b) hold
 * the Stage 3 descriptors, already ordered on `stream`.
 * Postconditions: ws.h_match_count[0] and ws.h_compact_matches[0..count) (ordered by index_a, not
 * yet sorted by distance) are filled asynchronously on `stream`; ev_matches_ready is recorded after
 * the copies. If num_a <= 0 or num_b <= 0 the count is 0 and only the event is recorded.
 */
void V3_stage4_launch(
    GpuPipelineWorkspace& ws,
    int num_a,
    int num_b,
    const MatchingConfig& cfg,
    cudaStream_t stream,
    V2EventPair& ev_hamming,
    V2EventPair& ev_filter_gpu,
    V2EventPair& ev_d2h,
    V2SyncEvent& ev_matches_ready
);
