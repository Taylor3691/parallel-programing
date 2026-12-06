/**
 * @file V4-device-stages.hpp
 * @brief Khai báo các hàm launcher CUDA V4 (tối ưu thuật toán & SMEM cho Stage 2).
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-06
 */

#pragma once

#include "V0-FAST.hpp"
#include "cuda_pipeline_workspace.cuh"

// =========================================================================
// Stage 2 (V4): SMEM Halo FAST-9 + GPU 1-Bit Radix Sort (Counting Sort 0/1
//               using `noOneBefore` via Blelloch Parallel Exclusive Scan)
// =========================================================================

/**
 * @brief Stage 2 V4 (Part A): Launches SMEM-tiled FAST-9 score kernel + 7x7 NMS compaction
 *        + async 4-byte D2H of raw corner count.
 */
void V4_stage2_detect_launch(
    V2BranchWorkspace& br,
    int width,
    int height,
    const FASTConfig& cfg,
    cudaStream_t stream,
    V2EventPair& ev_score,
    V2EventPair& ev_nms,
    V2EventPair& ev_count_d2h,
    V2SyncEvent& ev_count_ready
);

/**
 * @brief Stage 2 V4 (Part B): Launches lossless 64-bit key packing + 1-bit GPU Radix Sort
 *        (Counting Sort on bit 0/1 with `noOneBefore` via Blelloch Exclusive Scan) + Top-K unpack.
 * @return Number of surviving Top-K keypoints (keep_count).
 */
int V4_stage2_sort_launch(
    V2BranchWorkspace& br,
    int raw_count,
    int width,
    int height,
    int total_pixels,
    const FASTConfig& cfg,
    cudaStream_t stream,
    V2EventPair& ev_topk
);
