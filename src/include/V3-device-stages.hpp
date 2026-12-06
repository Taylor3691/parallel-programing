/**
 * @file V3-device-stages.hpp
 * @brief Khai báo các hàm launcher CUDA tối ưu phân cấp bộ nhớ (V3) chạy trực tiếp trên VRAM.
 * @authors Nguyễn Tấn Hùng (23122007), Lê Đức Thành (23120165), Hoàng Minh Trung (23122014), Hoàng Ngọc (23120146)
 * @date 2026-12-05
 * @history
 *   - 2026-12-02 | Nguyễn Tấn Hùng (23122007): Thêm launcher Stage 1 V3 (fused gray+blur-H SMEM halo + `__constant__`).
 *   - 2026-12-03 | Lê Đức Thành (23120165): Thêm launcher Stage 3 V3 (`__constant__`, `__ldg()`, `uint4`).
 *   - 2026-12-04 | Hoàng Minh Trung (23122014): Thêm launcher Stage 4 V3 (SMEM tiled Hamming) và Stage 6 V3 (Analytical A + transposed DT + fused blend).
 *   - 2026-12-05 | Hoàng Ngọc (23120146): Sửa lỗi biên dịch tích hợp V3.
 */

#pragma once

#include "V0-BRIEF.hpp"
#include "V2-device-stages.hpp"
#include "cuda_pipeline_workspace.cuh"

// =========================================================================
// Stage 1 (V3)
// =========================================================================

/**
 * @brief Initializes Stage 1 1D separable Gaussian filter weights in __constant__ memory once.
 */
void V3_init_stage1_constants();

/**
 * @brief Stage 1 V3: Launches fused RGB->Grayscale + horizontal 5-tap blur (to br.d_scores)
 *        followed by vertical 5-tap blur (to br.d_blur) using SMEM halo tiling & __constant__ weights.
 */
void V3_stage1_launch(
    V2BranchWorkspace& br,
    int width,
    int height,
    cudaStream_t stream,
    V2EventPair& ev_gray_h,
    V2EventPair& ev_blur_v
);

// =========================================================================
// Stage 3 (V3) -- @authors Lê Đức Thành (23120165)
// =========================================================================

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

// =========================================================================
// Stage 6 (V3) -- @authors Hoàng Minh Trung (23122014)
// =========================================================================

/**
 * @brief Stage 6 (V3): analytical Image A + SMEM-transposed coalesced Distance Transform + fused blend.
 *
 * Everything runs on ws.streamA (13 bytes/pixel of canvas VRAM instead of 19 for V2):
 * mask_b kernel -> transpose -> row DT (coalesced) -> transpose back -> column DT -> fused
 * warp-B + feather blend kernel (Image A is never warped: it is read directly from d_rgb), then a
 * 4-chunk async D2H into ws.h_pano. Output is bit-identical to V1/V2 Stage 6.
 *
 * Preconditions: ws.branchA.d_rgb / ws.branchB.d_rgb hold the packed RGB of A / B (uploaded on
 * streamA / streamB); canvas comes from V2_stage6_compute_canvas().
 * Postconditions: ws.d_pano holds the panorama; each of the kV2D2hChunks D2H chunks is followed by
 * ws.events.sync_d2h_chunk[c] recorded on streamA (same contract as V2_stage6_launch). The blend
 * kernel reads ws.branchB.d_rgb on streamA, so the caller must not write ws.branchB.d_rgb on streamB
 * until streamA's Stage 6 work has completed (e.g. after sync_d2h_chunk[kV2D2hChunks - 1] or a
 * streamA sync).
 *
 * Compiled in its own translation unit with --fmad=false for bit-exact parity with V0/V1.
 *
 * @throws std::length_error If the canvas exceeds a CUDA 2D grid limit.
 * @throws std::runtime_error If the Stage 6 V3 buffers do not fit in free VRAM (ensureStage6V3Capacity).
 */
void V3_stage6_launch(
    GpuPipelineWorkspace& ws,
    int width_a,
    int height_a,
    int width_b,
    int height_b,
    const V2CanvasSpec& canvas,
    int chunk_y_bounds[kV2D2hChunks + 1]
);
