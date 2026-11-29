/**
 * @file v0_pipeline_runner.cpp
 * @brief Sequential V0 CPU pipeline runner chaining all 6 stages.
 * @authors Hoàng Ngọc (23120146), Lê Đức Thành (23120165)
 * @date 2026-10-26
 */

#include "v0_pipeline_runner.hpp"

#include <chrono>
#include <iostream>

V0PipelineRunner::V0PipelineRunner() {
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

PipelineRunResult V0PipelineRunner::run(const ColorImage& imgA, const ColorImage& imgB) {
    PipelineRunResult result;
    result.gpu_name = "CPU Only (V0 Sequential)";
    auto pipeline_start = std::chrono::high_resolution_clock::now();

    try {
        // ---------------------------------------------------------------------
        // Stage 1: Preprocessing (Grayscale + Gaussian Blur on Image A and B)
        // ---------------------------------------------------------------------
        auto s1_start = std::chrono::high_resolution_clock::now();
        V0PreprocessingController prepCtrl;
        Stage1Output s1A = prepCtrl.V0_grayscaleThenBlur(Stage1Input(imgA, "A"));
        Stage1Output s1B = prepCtrl.V0_grayscaleThenBlur(Stage1Input(imgB, "B"));
        auto s1_end = std::chrono::high_resolution_clock::now();
        result.timings.stage1_prep_ms = std::chrono::duration<double, std::milli>(s1_end - s1_start).count();
        result.timings.s1_grayscale_ms = prepCtrl.getTiming().grayscale_time_ms;
        result.timings.s1_blur_ms = prepCtrl.getTiming().blur_time_ms;

        // ---------------------------------------------------------------------
        // Stage 2: Keypoint Detection (FAST on Image A and B)
        // ---------------------------------------------------------------------
        auto s2_start = std::chrono::high_resolution_clock::now();
        V0FASTController fastCtrl(m_fastConfig);
        Stage2Output s2A = fastCtrl.V0_keypoint_detection_FAST(Stage2Input(s1A));
        Stage2Output s2B = fastCtrl.V0_keypoint_detection_FAST(Stage2Input(s1B));
        auto s2_end = std::chrono::high_resolution_clock::now();
        result.timings.stage2_fast_ms = std::chrono::duration<double, std::milli>(s2_end - s2_start).count();
        {
            const FASTTiming& t = fastCtrl.getTiming();
            result.timings.s2_candidate_filter_ms = t.candidate_filter_time_ms;
            result.timings.s2_circle_test_ms = t.circle_test_time_ms;
            result.timings.s2_score_ms = t.score_calculation_time_ms;
            result.timings.s2_nms_ms = t.nms_time_ms;
            result.timings.s2_topk_ms = t.topk_selection_time_ms;
        }

        result.keypoints_left = s2A.getKeypointCount();
        result.keypoints_right = s2B.getKeypointCount();

        // ---------------------------------------------------------------------
        // Stage 3: Feature Description (BRIEF-256 on Image A and B)
        // ---------------------------------------------------------------------
        auto s3_start = std::chrono::high_resolution_clock::now();
        V0BriefController briefCtrl(m_briefConfig);
        Stage3Output s3A = briefCtrl.V0_description_BRIEF(Stage3Input(s2A));
        Stage3Output s3B = briefCtrl.V0_description_BRIEF(Stage3Input(s2B));
        auto s3_end = std::chrono::high_resolution_clock::now();
        result.timings.stage3_brief_ms = std::chrono::duration<double, std::milli>(s3_end - s3_start).count();
        {
            const Stage3Timing& t = briefCtrl.getTiming();
            result.timings.s3_pattern_ms = t.pattern_ms;
            result.timings.s3_border_check_ms = t.border_check_ms;
            result.timings.s3_descriptor_ms = t.descriptor_ms;
        }

        // ---------------------------------------------------------------------
        // Stage 4: Feature Matching (Brute-Force Hamming + Lowe's Ratio Test)
        // ---------------------------------------------------------------------
        auto s4_start = std::chrono::high_resolution_clock::now();
        V0BruteMatchingController matchCtrl(m_matchingConfig);
        Stage4Input s4In(s3A, s3B);
        Stage4Output s4Out = matchCtrl.V0_match(s4In);
        auto s4_end = std::chrono::high_resolution_clock::now();
        result.timings.stage4_matching_ms = std::chrono::duration<double, std::milli>(s4_end - s4_start).count();
        {
            const Stage4Timing& t = matchCtrl.getTiming();
            result.timings.s4_validation_ms = t.validation_ms;
            result.timings.s4_hamming_ms = t.hamming_ms;
            result.timings.s4_search_ms = t.search_ms;
            result.timings.s4_filtering_ms = t.filtering_ms;
        }

        result.raw_matches = s4Out.getMatchCount();

        // ---------------------------------------------------------------------
        // Stage 5: Homography Estimation (RANSAC 4-point DLT)
        // ---------------------------------------------------------------------
        auto s5_start = std::chrono::high_resolution_clock::now();
        HomographyConfig homoCfg = m_homoConfig;
        homoCfg.inlier_threshold = m_homoConfig.inlier_threshold * std::max(1.0, static_cast<double>(imgA.getWidth()) / 1280.0);
        V0HomographyController homoCtrl(homoCfg);
        Stage5Input s5In(s4In, s4Out);
        Stage5Output s5Out = homoCtrl.V0_estimate_homography(s5In);
        auto s5_end = std::chrono::high_resolution_clock::now();
        result.timings.stage5_homography_ms = std::chrono::duration<double, std::milli>(s5_end - s5_start).count();
        {
            const Stage5Timing& t = homoCtrl.getTiming();
            result.timings.s5_sampling_ms = t.sampling_ms;
            result.timings.s5_dlt_solve_ms = t.dlt_solve_ms;
            result.timings.s5_evaluation_ms = t.evaluation_ms;
        }

        result.inliers = s5Out.inlier_count;
        result.avg_inlier_error = s5Out.avg_inlier_error;
        result.homography = s5Out.homography.data;

        // ---------------------------------------------------------------------
        // Stage 6: Warping & Blending (Inverse Bilinear Warping + Feathering)
        // ---------------------------------------------------------------------
        auto s6_start = std::chrono::high_resolution_clock::now();
        V0WarpingBlendingController warpCtrl(m_warpConfig);
        Stage6Input s6In(imgA, imgB, s5Out);
        Stage6Output s6Out = warpCtrl.V0_warping_blending(s6In);
        result.output_image = s6Out.panorama;
        auto s6_end = std::chrono::high_resolution_clock::now();
        result.timings.stage6_warping_ms = std::chrono::duration<double, std::milli>(s6_end - s6_start).count();
        {
            const Stage6Timing& t = warpCtrl.getTiming();
            result.timings.s6_canvas_ms = t.canvas_ms;
            result.timings.s6_warping_ms = t.warping_ms;
            result.timings.s6_blending_ms = t.blending_ms;
        }

        // Total processing time (pure CPU kernel time)
        auto pipeline_end = std::chrono::high_resolution_clock::now();
        result.timings.total_kernel_ms = std::chrono::duration<double, std::milli>(pipeline_end - pipeline_start).count();
        result.timings.host_device_transfer_ms = 0.0; // Sequential CPU has no PCIe transfers

        result.success = true;
    }
    catch (const std::exception& e) {
        result.success = false;
        result.error_message = e.what();
    }
    catch (...) {
        result.success = false;
        result.error_message = "Unknown exception encountered in V0PipelineRunner.";
    }

    return result;
}
