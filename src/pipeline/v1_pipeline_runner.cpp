/**
 * @file v1_pipeline_runner.cpp
 * @brief Basic CUDA V1 pipeline runner chaining all 6 GPU stages with identical parameters to V0.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-02
 */

#include "v1_pipeline_runner.hpp"

#include "cuda_device_types.hpp"

#if HAVE_CUDA
#include "V1-preprocessing.hpp"
#include "V1-FAST.hpp"
#include "V1-BRIEF.hpp"
#include "V1-matching.hpp"
#include "V1-homography.hpp"
#include "V1-warping-blending.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <exception>

V1PipelineRunner::V1PipelineRunner() {
    // Identical parameters to V0PipelineRunner for fair V0 vs V1 comparison
    // Stage 2: FAST configuration
    m_fastConfig.threshold = 20;
    m_fastConfig.consecutive_pixels = 9;
    m_fastConfig.use_nms = true;
    m_fastConfig.max_keypoints = 5000;

    // Stage 3: BRIEF configuration
    m_briefConfig.descriptor_bits = 256;
    m_briefConfig.patch_radius = 15;
    m_briefConfig.pattern_seed = 0x42524945u;

    // Stage 4: Matching configuration
    m_matchingConfig.ratio_threshold = 0.75f;
    m_matchingConfig.max_hamming_distance = 256;
    m_matchingConfig.cross_check = false;

    // Stage 5: Homography configuration
    m_homoConfig.max_iterations = 1000;
    m_homoConfig.inlier_threshold = 3.0;
    m_homoConfig.seed = 42;

    // Stage 6: Warping & Blending configuration
    m_warpConfig.max_canvas_pixels = 200000000ULL;
}

PipelineRunResult V1PipelineRunner::run(const ColorImage& imgA, const ColorImage& imgB) {
    PipelineRunResult result;
    result.gpu_name = getActiveGpuDeviceName();

#if !HAVE_CUDA
    (void)imgA;
    (void)imgB;
    result.success = false;
    result.error_message = "V1 (Basic CUDA) was built without CUDA support (HAVE_CUDA=0).";
    return result;
#else
    if (!cudaIsAvailable()) {
        result.success = false;
        result.error_message = "No CUDA-capable GPU device is available for V1 execution.";
        return result;
    }

    auto pipeline_start = std::chrono::high_resolution_clock::now();

    try {
        // ---------------------------------------------------------------------
        // Stage 1: Preprocessing (Grayscale + Gaussian Blur 5x5 on GPU, A & B)
        // ---------------------------------------------------------------------
        V1PreprocessingController prepCtrl;
        Stage1Output s1A = prepCtrl.V1_grayscaleThenBlur(Stage1Input(imgA, "A"));
        Stage1Output s1B = prepCtrl.V1_grayscaleThenBlur(Stage1Input(imgB, "B"));
        {
            const PreprocessingTiming& t = prepCtrl.getTiming();
            result.timings.s1_grayscale_ms = t.grayscale_time_ms;
            result.timings.s1_blur_ms = t.blur_time_ms;
            result.timings.stage1_prep_ms = t.grayscale_time_ms + t.blur_time_ms;
            result.timings.s1_transfer_ms = prepCtrl.getTransferTime();
        }

        // ---------------------------------------------------------------------
        // Stage 2: Keypoint Detection (FAST-9 + NMS + Bitonic Sort on GPU, A & B)
        // ---------------------------------------------------------------------
        V1FASTController fastCtrl(m_fastConfig);
        Stage2Output s2A = fastCtrl.V1_keypoint_detection_FAST(Stage2Input(s1A));
        Stage2Output s2B = fastCtrl.V1_keypoint_detection_FAST(Stage2Input(s1B));
        {
            const FASTTiming& t = fastCtrl.getTiming();
            result.timings.s2_candidate_filter_ms = t.candidate_filter_time_ms;
            result.timings.s2_circle_test_ms = t.circle_test_time_ms;
            result.timings.s2_score_ms = t.score_calculation_time_ms;
            result.timings.s2_nms_ms = t.nms_time_ms;
            result.timings.s2_topk_ms = t.topk_selection_time_ms;
            result.timings.stage2_fast_ms = t.stage_total_time_ms;
            result.timings.s2_transfer_ms = fastCtrl.getTransferTime();
        }

        result.keypoints_left = static_cast<int>(s2A.getKeypointCount());
        result.keypoints_right = static_cast<int>(s2B.getKeypointCount());

        // ---------------------------------------------------------------------
        // Stage 3: Feature Description (BRIEF-256 on GPU, A & B)
        // ---------------------------------------------------------------------
        double s3_transfer_ms = 0.0;
        Stage3Output s3A = V1_description_BRIEF(Stage3Input(s2A), m_briefConfig, &s3_transfer_ms);
        Stage3Output s3B = V1_description_BRIEF(Stage3Input(s2B), m_briefConfig, &s3_transfer_ms);
        {
            result.timings.s3_pattern_ms = s3A.timing.pattern_ms + s3B.timing.pattern_ms;
            result.timings.s3_border_check_ms = s3A.timing.border_check_ms + s3B.timing.border_check_ms;
            result.timings.s3_descriptor_ms = s3A.timing.descriptor_ms + s3B.timing.descriptor_ms;
            result.timings.stage3_brief_ms = s3A.timing.stage_total_time_ms + s3B.timing.stage_total_time_ms;
            result.timings.s3_transfer_ms = s3_transfer_ms;
        }

        // ---------------------------------------------------------------------
        // Stage 4: Feature Matching (Brute-Force Hamming + Lowe's Ratio on GPU)
        // ---------------------------------------------------------------------
        double s4_transfer_ms = 0.0;
        Stage4Input s4In(s3A, s3B);
        Stage4Output s4Out = V1_match(s4In, m_matchingConfig, &s4_transfer_ms);
        {
            result.timings.s4_validation_ms = s4Out.timing.validation_ms;
            result.timings.s4_hamming_ms = s4Out.timing.hamming_ms;
            result.timings.s4_search_ms = s4Out.timing.search_ms;
            result.timings.s4_filtering_ms = s4Out.timing.filtering_ms;
            result.timings.stage4_matching_ms = s4Out.timing.total_ms;
            result.timings.s4_transfer_ms = s4_transfer_ms;
        }

        result.raw_matches = static_cast<int>(s4Out.getMatchCount());

        // ---------------------------------------------------------------------
        // Stage 5: Homography Estimation (RANSAC 4-Point Normalized DLT on GPU)
        // ---------------------------------------------------------------------
        double s5_transfer_ms = 0.0;
        HomographyConfig homoCfg = m_homoConfig;
        homoCfg.inlier_threshold =
            m_homoConfig.inlier_threshold * std::max(1.0, static_cast<double>(imgA.getWidth()) / 1280.0);
        Stage5Input s5In(s4In, s4Out);
        Stage5Output s5Out = V1_estimate_homography(s5In, homoCfg, &s5_transfer_ms);
        {
            result.timings.s5_sampling_ms = s5Out.timing.sampling_ms;
            result.timings.s5_dlt_solve_ms = s5Out.timing.dlt_solve_ms;
            result.timings.s5_evaluation_ms = s5Out.timing.evaluation_ms;
            result.timings.stage5_homography_ms = s5Out.timing.total_ms;
            result.timings.s5_transfer_ms = s5_transfer_ms;
        }

        result.inliers = s5Out.inlier_count;
        result.avg_inlier_error = s5Out.avg_inlier_error;
        result.homography = s5Out.homography.data;

        // ---------------------------------------------------------------------
        // Stage 6: Warping & Blending (Inverse Bilinear + Separable L1 DT on GPU)
        // ---------------------------------------------------------------------
        double s6_transfer_ms = 0.0;
        Stage6Input s6In(imgA, imgB, s5Out);
        Stage6Output s6Out = V1_warping_blending(s6In, m_warpConfig, &s6_transfer_ms, false);
        result.output_image = std::move(s6Out.panorama);
        {
            result.timings.s6_canvas_ms = s6Out.timing.canvas_ms;
            result.timings.s6_warping_ms = s6Out.timing.warping_ms;
            result.timings.s6_blending_ms = s6Out.timing.blending_ms;
            result.timings.stage6_warping_ms = s6Out.timing.total_ms;
            result.timings.s6_transfer_ms = s6_transfer_ms;
        }

        // Aggregate transfer time, wall pipeline time, and host glue overhead
        auto pipeline_end = std::chrono::high_resolution_clock::now();
        const double wall_pipeline_ms =
            std::chrono::duration<double, std::milli>(pipeline_end - pipeline_start).count();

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
        result.error_message = "Unknown exception encountered in V1PipelineRunner.";
    }

    return result;
#endif
}
