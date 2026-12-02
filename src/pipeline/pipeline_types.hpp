/**
 * @file pipeline_types.hpp
 * @brief Common pipeline data types, timing structures, and execution results.
 * @authors Hoàng Ngọc (23120146), Lê Đức Thành (23120165)
 * @date 2026-10-26
 */

#pragma once

#include "image.hpp"

#include <array>
#include <string>
#include <vector>

/**
 * @struct StageTimings
 * @brief Execution time breakdown for individual stages in a single pipeline execution.
 * All values are in milliseconds (ms).
 */
struct StageTimings {
    double stage1_prep_ms = 0.0;        ///< Grayscale + Gaussian blur on A & B
    double stage2_fast_ms = 0.0;        ///< FAST keypoint detection on A & B
    double stage3_brief_ms = 0.0;       ///< BRIEF feature description on A & B
    double stage4_matching_ms = 0.0;    ///< Brute-force Hamming + Ratio test
    double stage5_homography_ms = 0.0;  ///< RANSAC Homography estimation
    double stage6_warping_ms = 0.0;     ///< Warping & blending

    // Sub-step breakdown taken from each stage controller's timing struct
    // (summed over images A & B when the stage processes both images).
    // Stage 1 - PreprocessingTiming
    double s1_grayscale_ms = 0.0;
    double s1_blur_ms = 0.0;
    // Stage 2 - FASTTiming
    double s2_candidate_filter_ms = 0.0;
    double s2_circle_test_ms = 0.0;
    double s2_score_ms = 0.0;
    double s2_nms_ms = 0.0;
    double s2_topk_ms = 0.0;
    // Stage 3 - Stage3Timing
    double s3_pattern_ms = 0.0;
    double s3_border_check_ms = 0.0;
    double s3_descriptor_ms = 0.0;
    // Stage 4 - Stage4Timing
    double s4_validation_ms = 0.0;
    double s4_hamming_ms = 0.0;
    double s4_search_ms = 0.0;
    double s4_filtering_ms = 0.0;
    // Stage 5 - Stage5Timing
    double s5_sampling_ms = 0.0;
    double s5_dlt_solve_ms = 0.0;
    double s5_evaluation_ms = 0.0;
    // Stage 6 - Stage6Timing
    double s6_canvas_ms = 0.0;
    double s6_warping_ms = 0.0;
    double s6_blending_ms = 0.0;

    // Memory transfer metrics (for GPU versions, 0.0 for CPU V0)
    double host_device_transfer_ms = 0.0;
    double s1_transfer_ms = 0.0;
    double s2_transfer_ms = 0.0;
    double s3_transfer_ms = 0.0;
    double s4_transfer_ms = 0.0;
    double s5_transfer_ms = 0.0;
    double s6_transfer_ms = 0.0;

    // Host-side glue overhead outside CUDA kernel/transfer timers (flatten/unflatten, cudaMalloc/Free, host repacking)
    double host_overhead_ms = 0.0;

    // Total pure processing / pipeline time (excluding disk I/O)
    double total_kernel_ms = 0.0;

    /**
     * @brief Sum of all stage compute times, transfers, and host glue overhead.
     */
    double sumStages() const {
        return stage1_prep_ms + stage2_fast_ms + stage3_brief_ms +
               stage4_matching_ms + stage5_homography_ms + stage6_warping_ms +
               host_device_transfer_ms + host_overhead_ms;
    }
};

/**
 * @struct TimingField
 * @brief Describes one StageTimings member so that aggregation, printing and
 *        JSON export iterate over all metrics instead of repeating code.
 *        level 0 = stage total, level 1 = sub-step of the preceding stage.
 */
struct TimingField {
    const char* key;
    const char* label;
    int level;
    double StageTimings::* member;
};

inline const std::vector<TimingField>& stageTimingFields() {
    static const std::vector<TimingField> fields = {
        {"stage1_prep_ms",          "Stage 1: Preprocessing (Grayscale + Blur)",   0, &StageTimings::stage1_prep_ms},
        {"s1_grayscale_ms",         "Grayscale conversion",                        1, &StageTimings::s1_grayscale_ms},
        {"s1_blur_ms",              "Gaussian blur 5x5",                           1, &StageTimings::s1_blur_ms},
        {"stage2_fast_ms",          "Stage 2: Keypoint Detection (FAST)",          0, &StageTimings::stage2_fast_ms},
        {"s2_candidate_filter_ms",  "Candidate filter (4 pixels)",                 1, &StageTimings::s2_candidate_filter_ms},
        {"s2_circle_test_ms",       "Circle test (16 pixels)",                     1, &StageTimings::s2_circle_test_ms},
        {"s2_score_ms",             "Score calculation",                           1, &StageTimings::s2_score_ms},
        {"s2_nms_ms",               "Non-maximum suppression",                     1, &StageTimings::s2_nms_ms},
        {"s2_topk_ms",              "Top-K selection",                             1, &StageTimings::s2_topk_ms},
        {"stage3_brief_ms",         "Stage 3: Feature Description (BRIEF-256)",    0, &StageTimings::stage3_brief_ms},
        {"s3_pattern_ms",           "Sampling pattern generation",                 1, &StageTimings::s3_pattern_ms},
        {"s3_border_check_ms",      "Border check",                                1, &StageTimings::s3_border_check_ms},
        {"s3_descriptor_ms",        "Descriptor packing",                          1, &StageTimings::s3_descriptor_ms},
        {"stage4_matching_ms",      "Stage 4: Feature Matching (Brute-Force)",     0, &StageTimings::stage4_matching_ms},
        {"s4_validation_ms",        "Input validation",                            1, &StageTimings::s4_validation_ms},
        {"s4_hamming_ms",           "Hamming distance",                            1, &StageTimings::s4_hamming_ms},
        {"s4_search_ms",            "Nearest-neighbour search",                    1, &StageTimings::s4_search_ms},
        {"s4_filtering_ms",         "Ratio test & filtering",                      1, &StageTimings::s4_filtering_ms},
        {"stage5_homography_ms",    "Stage 5: Homography Estimation (RANSAC DLT)", 0, &StageTimings::stage5_homography_ms},
        {"s5_sampling_ms",          "Random sampling",                             1, &StageTimings::s5_sampling_ms},
        {"s5_dlt_solve_ms",         "DLT solve 8x8",                               1, &StageTimings::s5_dlt_solve_ms},
        {"s5_evaluation_ms",        "Reprojection & inlier count",                 1, &StageTimings::s5_evaluation_ms},
        {"stage6_warping_ms",       "Stage 6: Warping & Blending (Feathering)",    0, &StageTimings::stage6_warping_ms},
        {"s6_canvas_ms",            "Canvas computation",                          1, &StageTimings::s6_canvas_ms},
        {"s6_warping_ms",           "Inverse bilinear warping",                    1, &StageTimings::s6_warping_ms},
        {"s6_blending_ms",          "Feather blending",                            1, &StageTimings::s6_blending_ms},
        {"host_device_transfer_ms", "Host-Device Transfer (CUDA)",                 0, &StageTimings::host_device_transfer_ms},
        {"s1_transfer_ms",          "Stage 1 transfer (H2D+D2H)",                  1, &StageTimings::s1_transfer_ms},
        {"s2_transfer_ms",          "Stage 2 transfer (H2D+D2H)",                  1, &StageTimings::s2_transfer_ms},
        {"s3_transfer_ms",          "Stage 3 transfer (H2D+D2H)",                  1, &StageTimings::s3_transfer_ms},
        {"s4_transfer_ms",          "Stage 4 transfer (H2D+D2H)",                  1, &StageTimings::s4_transfer_ms},
        {"s5_transfer_ms",          "Stage 5 transfer (H2D+D2H)",                  1, &StageTimings::s5_transfer_ms},
        {"s6_transfer_ms",          "Stage 6 transfer (H2D+D2H)",                  1, &StageTimings::s6_transfer_ms},
        {"host_overhead_ms",        "Host Glue Overhead (flatten/alloc)",          0, &StageTimings::host_overhead_ms},
        {"total_kernel_ms",         "Total Processing Time",                       0, &StageTimings::total_kernel_ms},
    };
    return fields;
}

/**
 * @struct PipelineRunResult
 * @brief Output and telemetry from one execution of the stitching pipeline.
 */
struct PipelineRunResult {
    bool success = false;
    std::string error_message;
    std::string gpu_name = "CPU Only";
    StageTimings timings;
    ColorImage output_image;
    int keypoints_left = 0;
    int keypoints_right = 0;
    int raw_matches = 0;
    int inliers = 0;
    double avg_inlier_error = 0.0;
    std::array<double, 9> homography = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
};

/**
 * @struct BenchmarkStats
 * @brief Aggregated benchmark statistics across multiple timed repetitions.
 */
struct BenchmarkStats {
    int runs_count = 0;
    std::string gpu_name = "CPU Only";
    StageTimings avg;
    StageTimings min;
    StageTimings max;

    // I/O timings (measured outside the processing pipeline)
    double io_read_ms = 0.0;
    double io_write_ms = 0.0;

    // End-to-end wall clock time (I/O read + Warmup + N Timed Runs + I/O write)
    double end_to_end_ms = 0.0;

    // Pipeline telemetry
    int keypoints_left = 0;
    int keypoints_right = 0;
    int raw_matches = 0;
    int inliers = 0;
    double avg_inlier_error = 0.0;
    std::array<double, 9> homography = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
};
