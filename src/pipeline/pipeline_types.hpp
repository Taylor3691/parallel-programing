#pragma once

#include "image.hpp"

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

    // Memory transfer metrics (for GPU versions, 0.0 for CPU V0)
    double host_device_transfer_ms = 0.0;

    // Total pure processing / kernel time (excluding disk I/O)
    double total_kernel_ms = 0.0;

    /**
     * @brief Sum of all stage times.
     */
    double sumStages() const {
        return stage1_prep_ms + stage2_fast_ms + stage3_brief_ms +
               stage4_matching_ms + stage5_homography_ms + stage6_warping_ms +
               host_device_transfer_ms;
    }
};

/**
 * @struct PipelineRunResult
 * @brief Output and telemetry from one execution of the stitching pipeline.
 */
struct PipelineRunResult {
    bool success = false;
    std::string error_message;
    StageTimings timings;
    ColorImage output_image;
    int keypoints_left = 0;
    int keypoints_right = 0;
    int raw_matches = 0;
    int inliers = 0;
};

/**
 * @struct BenchmarkStats
 * @brief Aggregated benchmark statistics across multiple timed repetitions.
 */
struct BenchmarkStats {
    int runs_count = 0;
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
};
