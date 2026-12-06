/**
 * @file v2_pipeline_runner.cu
 * @brief V2 Device-Resident, Pinned-Memory, 2-Stream CUDA pipeline runner implementation.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-02
 */

#include "v2_pipeline_runner.hpp"

#include "V2-device-stages.hpp"
#include "cuda_device_types.hpp"
#include "cuda_pinned_buffer.cuh"
#include "cuda_pipeline_workspace.cuh"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>

V2PipelineRunner::V2PipelineRunner() {
    // Identical algorithm parameters to V0PipelineRunner & V1PipelineRunner for fair comparison
    m_fastConfig.threshold = 20;
    m_fastConfig.consecutive_pixels = 9;
    m_fastConfig.use_nms = true;
    m_fastConfig.max_keypoints = 5000;

    m_briefConfig.descriptor_bits = 256;
    m_briefConfig.patch_radius = 15;
    m_briefConfig.pattern_seed = 0x42524945u;

    m_matchingConfig.ratio_threshold = 0.75f;
    m_matchingConfig.max_hamming_distance = 256;
    m_matchingConfig.cross_check = false;

    m_homoConfig.max_iterations = 1000;
    m_homoConfig.inlier_threshold = 3.0;
    m_homoConfig.seed = 42;

    m_warpConfig.max_canvas_pixels = 200000000ULL;
}

V2PipelineRunner::~V2PipelineRunner() = default;

std::string V2PipelineRunner::getVersionName() const {
    return "V2 - Device-Resident CUDA (Pinned + 2 Streams)";
}

int V2PipelineRunner::getVersionId() const {
    return 2;
}

PipelineRunResult V2PipelineRunner::run(const ColorImage& imgA, const ColorImage& imgB) {
    PipelineRunResult result;
    result.gpu_name = getActiveGpuDeviceName();

    if (!cudaIsAvailable()) {
        result.success = false;
        result.error_message = "No CUDA-capable GPU device is available for V2 execution.";
        return result;
    }
    if (imgA.empty() || imgB.empty()) {
        result.success = false;
        result.error_message = "V2PipelineRunner: input images must be non-empty.";
        return result;
    }

    const int wA = imgA.getWidth();
    const int hA = imgA.getHeight();
    const int wB = imgB.getWidth();
    const int hB = imgB.getHeight();
    const std::int64_t pixelsA64 = static_cast<std::int64_t>(wA) * static_cast<std::int64_t>(hA);
    const std::int64_t pixelsB64 = static_cast<std::int64_t>(wB) * static_cast<std::int64_t>(hB);
    if (pixelsA64 > static_cast<std::int64_t>(INT_MAX) || pixelsB64 > static_cast<std::int64_t>(INT_MAX)) {
        result.success = false;
        result.error_message = "V2PipelineRunner: input image pixel count exceeds INT_MAX.";
        return result;
    }
    const int pixelsA = static_cast<int>(pixelsA64);
    const int pixelsB = static_cast<int>(pixelsB64);

    const auto pipeline_start = std::chrono::high_resolution_clock::now();

    try {
        // Lazily initialize reusable workspace (allocated once during warm-up, reused across runs)
        if (!m_workspace) {
            m_workspace = std::make_unique<GpuPipelineWorkspace>();
        }
        GpuPipelineWorkspace& ws = *m_workspace;
        ws.events.resetAll();

        double init_pattern_ms = 0.0;
        double init_transfer_ms = 0.0;
        V2_init_cached_tables(ws, m_briefConfig, init_pattern_ms, init_transfer_ms);

        // Pre-reserve per-branch VRAM before launching concurrent streams (O(1) no-op after warmup)
        ws.branchA.ensureImageCapacity(wA, hA);
        ws.branchB.ensureImageCapacity(wB, hB);

        // =====================================================================
        // PHASE 1: Concurrent Image A (streamA) & Image B (streamB) — Stages 1..3
        // =====================================================================

        // 1a. Pack Image A directly into pinned buffer & immediately start streamA (H2D + S1 + S2 detect)
        packColorImageToPinned(imgA, ws.branchA.h_rgb);

        ws.events.s1A_h2d.recordStart(ws.streamA);
        ws.branchA.d_rgb.copyFromHostAsync(ws.branchA.h_rgb.data(), ws.branchA.h_rgb.size(), ws.streamA);
        ws.events.s1A_h2d.recordStop(ws.streamA);

        V2_stage1_launch(
            ws.branchA, ws.d_kernel25, wA, hA, ws.streamA,
            ws.events.s1A_gray, ws.events.s1A_blur
        );
        V2_stage2_detect_launch(
            ws.branchA, wA, hA, m_fastConfig, ws.streamA,
            ws.events.s2A_score, ws.events.s2A_nms,
            ws.events.s2A_count_d2h, ws.events.sync_countA
        );

        // 1b. WHILE streamA is transferring & computing Image A, CPU packs Image B into pinned buffer!
        packColorImageToPinned(imgB, ws.branchB.h_rgb);

        ws.events.s1B_h2d.recordStart(ws.streamB);
        ws.branchB.d_rgb.copyFromHostAsync(ws.branchB.h_rgb.data(), ws.branchB.h_rgb.size(), ws.streamB);
        ws.events.s1B_h2d.recordStop(ws.streamB);

        V2_stage1_launch(
            ws.branchB, ws.d_kernel25, wB, hB, ws.streamB,
            ws.events.s1B_gray, ws.events.s1B_blur
        );
        V2_stage2_detect_launch(
            ws.branchB, wB, hB, m_fastConfig, ws.streamB,
            ws.events.s2B_score, ws.events.s2B_nms,
            ws.events.s2B_count_d2h, ws.events.sync_countB
        );

        // 1c. Sync tiny 4-byte corner counts and enqueue Bitonic Sort + Stage 3 (BRIEF + GPU Compact)
        ws.events.sync_countA.syncHost();
        const int keepA = V2_stage2_sort_launch(
            ws.branchA, ws.branchA.h_kp_count.data()[0], pixelsA,
            m_fastConfig, ws.streamA, ws.events.s2A_topk
        );
        V2_stage3_launch(
            ws.branchA, wA, hA, keepA, ws.d_brief_pattern, ws.cached_brief_num_tests,
            m_briefConfig, ws.streamA, ws.events.s3A_desc, ws.events.s3A_valid_d2h,
            ws.events.sync_s3A
        );

        ws.events.sync_countB.syncHost();
        const int keepB = V2_stage2_sort_launch(
            ws.branchB, ws.branchB.h_kp_count.data()[0], pixelsB,
            m_fastConfig, ws.streamB, ws.events.s2B_topk
        );
        V2_stage3_launch(
            ws.branchB, wB, hB, keepB, ws.d_brief_pattern, ws.cached_brief_num_tests,
            m_briefConfig, ws.streamB, ws.events.s3B_desc, ws.events.s3B_valid_d2h,
            ws.events.sync_s3B
        );

        result.keypoints_left = keepA;
        result.keypoints_right = keepB;

        // =====================================================================
        // PHASE 2: Stream-to-Stream Join #1 (streamA waits for streamB Stage 3)
        //          -> Stage 4 (Matching) -> Stage 5 (RANSAC Homography)
        // =====================================================================
        ws.events.sync_s3B.waitOnStream(ws.streamA);
        ws.events.sync_s3A.syncHost();
        ws.events.sync_s3B.syncHost();

        const int validA = std::max(0, std::min(keepA, ws.branchA.h_valid_desc_count.data()[0]));
        const int validB = std::max(0, std::min(keepB, ws.branchB.h_valid_desc_count.data()[0]));

        double s4_host_filter_ms = 0.0;
        int match_count = 0;

        if (validA > 0 && validB > 0) {
            V2_stage4_launch(
                ws, validA, validB, m_matchingConfig, ws.streamA,
                ws.events.s4_hamming, ws.events.s4_filter_gpu,
                ws.events.s4_d2h, ws.events.sync_s4_matches
            );
            ws.events.sync_s4_matches.syncHost();

            const auto f_start = std::chrono::high_resolution_clock::now();
            match_count = std::max(0, std::min(validA, ws.h_match_count.data()[0]));
            if (m_matchingConfig.sort_by_distance && match_count > 1) {
                DeviceMatch* m_ptr = ws.h_compact_matches.data();
                std::sort(
                    m_ptr,
                    m_ptr + match_count,
                    [](const DeviceMatch& a, const DeviceMatch& b) {
                        return a.distance < b.distance;
                    }
                );
            }
            const auto f_end = std::chrono::high_resolution_clock::now();
            s4_host_filter_ms = std::chrono::duration<double, std::milli>(f_end - f_start).count();
        }
        result.raw_matches = match_count;

        // Stage 5: RANSAC 4-Point Normalized DLT (identical parameters & LCG sequence as V0/V1)
        HomographyConfig homoCfg = m_homoConfig;
        homoCfg.inlier_threshold =
            m_homoConfig.inlier_threshold * std::max(1.0, static_cast<double>(wA) / 1280.0);

        double s5_sampling_ms = 0.0;
        HomographyMatrix best_H;
        int best_inlier_count = 0;
        double best_avg_error = 1e9;

        if (match_count >= 4 && homoCfg.max_iterations > 0 &&
            std::isfinite(homoCfg.inlier_threshold) && homoCfg.inlier_threshold > 0.0) {
            ws.ensureStage5Capacity(match_count, homoCfg.max_iterations);

            const DeviceMatch* sorted_matches = ws.h_compact_matches.data();
            V2MatchPair* pairs_out = ws.h_match_pairs.data();
            for (int i = 0; i < match_count; ++i) {
                pairs_out[i] = V2MatchPair{ sorted_matches[i].index_a, sorted_matches[i].index_b };
            }

            const auto s_start = std::chrono::high_resolution_clock::now();
            std::uint32_t rng_state = (homoCfg.seed == 0u) ? 42u : homoCfg.seed;
            int* samples_out = ws.h_samples.data();
            for (int iter = 0; iter < homoCfg.max_iterations; ++iter) {
                const std::array<int, 4> sample_indices =
                    V0__homography_sample_4_points(match_count, rng_state);
                samples_out[iter * 4 + 0] = sample_indices[0];
                samples_out[iter * 4 + 1] = sample_indices[1];
                samples_out[iter * 4 + 2] = sample_indices[2];
                samples_out[iter * 4 + 3] = sample_indices[3];
            }
            const auto s_end = std::chrono::high_resolution_clock::now();
            s5_sampling_ms = std::chrono::duration<double, std::milli>(s_end - s_start).count();

            V2_stage5_launch(
                ws, match_count, homoCfg, ws.streamA,
                ws.events.s5_h2d, ws.events.s5_dlt, ws.events.s5_eval,
                ws.events.s5_d2h_meta, ws.events.sync_s5_meta
            );
            ws.events.sync_s5_meta.syncHost();

            int best_iter = -1;
            const std::uint8_t* h_valid = ws.h_ransac_valid.data();
            const int* h_counts = ws.h_ransac_counts.data();
            const double* h_avg_err = ws.h_ransac_avg_err.data();
            for (int iter = 0; iter < homoCfg.max_iterations; ++iter) {
                if (h_valid[iter] == 0) {
                    continue;
                }
                const int current_count = h_counts[iter];
                const double current_err = h_avg_err[iter];
                if (current_count > best_inlier_count ||
                    (current_count == best_inlier_count && current_err < best_avg_error)) {
                    best_inlier_count = current_count;
                    best_avg_error = current_err;
                    best_iter = iter;
                }
            }

            if (best_iter >= 0) {
                ws.events.s5_d2h_H.recordStart(ws.streamA);
                CUDA_CHECK(cudaMemcpyAsync(
                    ws.h_best_H.data(),
                    ws.d_H.data() + static_cast<std::size_t>(best_iter) * 9u,
                    9u * sizeof(double),
                    cudaMemcpyDeviceToHost,
                    ws.streamA
                ));
                ws.events.s5_d2h_H.recordStop(ws.streamA);
                ws.events.sync_s5_H.record(ws.streamA);
                ws.events.sync_s5_H.syncHost();

                for (std::size_t k = 0; k < 9; ++k) {
                    best_H.data[k] = ws.h_best_H.data()[k];
                }
            }
        }

        result.inliers = best_inlier_count;
        result.avg_inlier_error = (best_inlier_count > 0) ? best_avg_error : 0.0;
        result.homography = best_H.data;

        if (best_inlier_count < 4) {
            throw std::invalid_argument("Stage 5 khong du inlier (>= 4) de ghep anh o Stage 6");
        }

        // =====================================================================
        // PHASE 3: Stage 6 — 2-Stream Warp+DT + Stream-to-Stream Join #2
        //          + Hidden CPU Output Pre-Allocation + 4-Chunk Pipelined D2H
        // =====================================================================
        const V2CanvasSpec canvas = V2_stage6_compute_canvas(
            wA, hA, wB, hB, best_H, m_warpConfig
        );

        int chunk_y_bounds[kV2D2hChunks + 1] = {0};
        V2_stage6_launch(ws, wA, hA, wB, hB, canvas, chunk_y_bounds);

        // Pre-allocate result.output_image rows on CPU CONCURRENTLY while GPU runs Stage 6!
        prepareColorImageRows(result.output_image, canvas.canvas_w, canvas.canvas_h);

        // Overlapped 4-chunk D2H copy: as chunk c finishes DMA, CPU copies its rows while chunk c+1 transfers
        for (int c = 0; c < kV2D2hChunks; ++c) {
            ws.events.sync_d2h_chunk[c].syncHost();
            copyPinnedRowsToColorImage(
                ws.h_pano.data(),
                canvas.canvas_w,
                chunk_y_bounds[c],
                chunk_y_bounds[c + 1],
                result.output_image
            );
        }

        CUDA_CHECK(cudaStreamSynchronize(ws.streamA));
        CUDA_CHECK(cudaStreamSynchronize(ws.streamB));

        // =====================================================================
        // Aggregate Async CUDA Event Timings (queried once after completion)
        // =====================================================================
        const auto pipeline_end = std::chrono::high_resolution_clock::now();
        const double wall_pipeline_ms =
            std::chrono::duration<double, std::milli>(pipeline_end - pipeline_start).count();

        result.timings.s1_grayscale_ms =
            ws.events.s1A_gray.elapsedMs() + ws.events.s1B_gray.elapsedMs();
        result.timings.s1_blur_ms =
            ws.events.s1A_blur.elapsedMs() + ws.events.s1B_blur.elapsedMs();
        result.timings.stage1_prep_ms =
            result.timings.s1_grayscale_ms + result.timings.s1_blur_ms;
        result.timings.s1_transfer_ms =
            ws.events.s1A_h2d.elapsedMs() + ws.events.s1B_h2d.elapsedMs() + init_transfer_ms;

        result.timings.s2_score_ms =
            ws.events.s2A_score.elapsedMs() + ws.events.s2B_score.elapsedMs();
        result.timings.s2_nms_ms =
            ws.events.s2A_nms.elapsedMs() + ws.events.s2B_nms.elapsedMs();
        result.timings.s2_topk_ms =
            ws.events.s2A_topk.elapsedMs() + ws.events.s2B_topk.elapsedMs();
        result.timings.stage2_fast_ms =
            result.timings.s2_score_ms + result.timings.s2_nms_ms + result.timings.s2_topk_ms;
        result.timings.s2_transfer_ms =
            ws.events.s2A_count_d2h.elapsedMs() + ws.events.s2B_count_d2h.elapsedMs();

        result.timings.s3_pattern_ms = init_pattern_ms;
        result.timings.s3_border_check_ms = 0.0;
        result.timings.s3_descriptor_ms =
            ws.events.s3A_desc.elapsedMs() + ws.events.s3B_desc.elapsedMs();
        result.timings.stage3_brief_ms =
            result.timings.s3_pattern_ms + result.timings.s3_descriptor_ms;
        result.timings.s3_transfer_ms =
            ws.events.s3A_valid_d2h.elapsedMs() + ws.events.s3B_valid_d2h.elapsedMs();

        result.timings.s4_validation_ms = 0.0;
        result.timings.s4_hamming_ms = ws.events.s4_hamming.elapsedMs();
        result.timings.s4_search_ms = 0.0;
        result.timings.s4_filtering_ms = ws.events.s4_filter_gpu.elapsedMs() + s4_host_filter_ms;
        result.timings.stage4_matching_ms =
            result.timings.s4_hamming_ms + result.timings.s4_filtering_ms;
        result.timings.s4_transfer_ms = ws.events.s4_d2h.elapsedMs();

        result.timings.s5_sampling_ms = s5_sampling_ms;
        result.timings.s5_dlt_solve_ms = ws.events.s5_dlt.elapsedMs();
        result.timings.s5_evaluation_ms = ws.events.s5_eval.elapsedMs();
        result.timings.stage5_homography_ms =
            result.timings.s5_sampling_ms + result.timings.s5_dlt_solve_ms + result.timings.s5_evaluation_ms;
        result.timings.s5_transfer_ms =
            ws.events.s5_h2d.elapsedMs() + ws.events.s5_d2h_meta.elapsedMs() + ws.events.s5_d2h_H.elapsedMs();

        result.timings.s6_canvas_ms = canvas.canvas_ms;
        {
            // Use exact non-double-counted GPU wall span for concurrent 2-stream Stage 6
            const double s6_gpu_wall_ms = ws.events.s6_wall.elapsedMs();
            const double s6_blend_only_ms = ws.events.s6_blend.elapsedMs();
            const double s6_parallel_wall_ms = std::max(0.0, s6_gpu_wall_ms - s6_blend_only_ms);
            const double raw_warp_ms = ws.events.s6_warpA.elapsedMs() + ws.events.s6_warpB.elapsedMs();
            const double raw_dt_ms = ws.events.s6_dtA.elapsedMs() + ws.events.s6_dtB.elapsedMs();
            const double raw_parallel_sum = raw_warp_ms + raw_dt_ms;
            if (raw_parallel_sum > 0.0) {
                result.timings.s6_warping_ms = s6_parallel_wall_ms * (raw_warp_ms / raw_parallel_sum);
                result.timings.s6_blending_ms =
                    s6_parallel_wall_ms * (raw_dt_ms / raw_parallel_sum) + s6_blend_only_ms;
            } else {
                result.timings.s6_warping_ms = 0.0;
                result.timings.s6_blending_ms = s6_blend_only_ms;
            }
            result.timings.stage6_warping_ms =
                result.timings.s6_canvas_ms + result.timings.s6_warping_ms + result.timings.s6_blending_ms;
        }
        result.timings.s6_transfer_ms = ws.events.s6_d2h.elapsedMs();

        result.timings.host_device_transfer_ms =
            result.timings.s1_transfer_ms +
            result.timings.s2_transfer_ms +
            result.timings.s3_transfer_ms +
            result.timings.s4_transfer_ms +
            result.timings.s5_transfer_ms +
            result.timings.s6_transfer_ms;

        const double accounted_ms =
            result.timings.stage1_prep_ms +
            result.timings.stage2_fast_ms +
            result.timings.stage3_brief_ms +
            result.timings.stage4_matching_ms +
            result.timings.stage5_homography_ms +
            result.timings.stage6_warping_ms +
            result.timings.host_device_transfer_ms;

        result.timings.host_overhead_ms = std::max(0.0, wall_pipeline_ms - accounted_ms);
        result.timings.total_kernel_ms = wall_pipeline_ms;
        result.success = true;
    }
    catch (const std::exception& e) {
        result.success = false;
        result.error_message = e.what();
    }
    catch (...) {
        result.success = false;
        result.error_message = "Unknown exception encountered in V2PipelineRunner.";
    }

    return result;
}
