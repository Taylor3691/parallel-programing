/**
 * @file V2-device-stages.hpp
 * @brief Prototype declarations for V2 device-resident CUDA stage launchers (Stages 1 through 6).
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-02
 */

#pragma once

#include "V0-BRIEF.hpp"
#include "V0-FAST.hpp"
#include "V0-homography.hpp"
#include "V0-mactching.hpp"
#include "V0-warping-blending.hpp"
#include "cuda_pipeline_workspace.cuh"

#include <cstddef>

/**
 * @struct V2CanvasSpec
 * @brief Host-computed canvas bounds and inverse homography passed into V2 2-stream Stage 6.
 */
struct V2CanvasSpec {
    int origin_x = 0;
    int origin_y = 0;
    int canvas_w = 0;
    int canvas_h = 0;
    std::size_t pixel_count = 0;
    HomographyMatrix inverse;
    double canvas_ms = 0.0;
};

/**
 * @brief Ensures cached read-only tables (Gaussian 5x5 kernel & BRIEF pattern) are uploaded once to VRAM.
 */
void V2_init_cached_tables(
    GpuPipelineWorkspace& ws,
    const BriefConfig& brief_cfg,
    double& out_pattern_ms,
    double& out_transfer_ms
);

/**
 * @brief Stage 1: Launches Grayscale BT.601 + 2D 5x5 Gaussian Blur on GPU-resident d_rgb -> d_blur.
 */
void V2_stage1_launch(
    V2BranchWorkspace& br,
    const DeviceBuffer<float>& d_kernel25,
    int width,
    int height,
    cudaStream_t stream,
    V2EventPair& ev_gray,
    V2EventPair& ev_blur
);

/**
 * @brief Stage 2 (Part A): Launches FAST-9 score + NMS compaction + async 4-byte D2H of raw corner count.
 */
void V2_stage2_detect_launch(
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
 * @brief Stage 2 (Part B): Launches Bitonic Sort Top-K on GPU-resident keypoints using synced raw count.
 * @return Number of surviving Top-K keypoints (keep_count).
 */
int V2_stage2_sort_launch(
    V2BranchWorkspace& br,
    int raw_count,
    int total_pixels,
    const FASTConfig& cfg,
    cudaStream_t stream,
    V2EventPair& ev_topk
);

/**
 * @brief Stage 3: Launches BRIEF-256 description + deterministic order-preserving GPU compaction
 *        + async 4-byte D2H of valid descriptor count.
 */
void V2_stage3_launch(
    V2BranchWorkspace& br,
    int width,
    int height,
    int keep_count,
    const DeviceBuffer<DeviceBriefPair>& d_pattern,
    int num_tests,
    const BriefConfig& cfg,
    cudaStream_t stream,
    V2EventPair& ev_desc,
    V2EventPair& ev_valid_d2h,
    V2SyncEvent& ev_s3_done
);

/**
 * @brief Stage 4: Launches Brute-Force Hamming matching + optional cross-check + order-preserving
 *        GPU match compaction + async D2H of compact matches into pinned workspace buffers.
 */
void V2_stage4_launch(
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

/**
 * @brief Stage 5: Gathers DeviceCorrespondence directly from GPU-resident keypoints, runs RANSAC
 *        4-Point Normalized DLT + consensus evaluation, and async D2H's 13 KB hypothesis summary.
 */
void V2_stage5_launch(
    GpuPipelineWorkspace& ws,
    int num_corrs,
    const HomographyConfig& cfg,
    cudaStream_t stream,
    V2EventPair& ev_h2d,
    V2EventPair& ev_dlt,
    V2EventPair& ev_eval,
    V2EventPair& ev_d2h_meta,
    V2SyncEvent& ev_meta_ready
);

/**
 * @brief Stage 6 (Host): Validates H, computes H^-1, and determines panorama canvas dimensions.
 */
V2CanvasSpec V2_stage6_compute_canvas(
    int width_a,
    int height_a,
    int width_b,
    int height_b,
    const HomographyMatrix& homography,
    const WarpingBlendingConfig& cfg
);

/**
 * @brief Stage 6 (GPU 2-Stream + 4-Chunk D2H): Runs Warp+DT for A on streamA and B on streamB
 *        concurrently, joins via cudaStreamWaitEvent, blends, and enqueues 4-chunk async D2H.
 *
 * Compiled in its own translation unit with --fmad=false for bit-exact parity with V0/V1.
 */
void V2_stage6_launch(
    GpuPipelineWorkspace& ws,
    int width_a,
    int height_a,
    int width_b,
    int height_b,
    const V2CanvasSpec& canvas,
    int chunk_y_bounds[kV2D2hChunks + 1]
);
