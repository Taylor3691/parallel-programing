/**
 * @file V1-FAST.hpp
 * @brief Khai báo giao diện Stage 2 V1 (Basic CUDA): phát hiện góc FAST-9, NMS 7x7 và Bitonic Sort Top-K.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-01
 */

#pragma once

#include "V0-FAST.hpp"

#include <string>

// =========================================================================
// 1. TOP-LEVEL V1 (BASIC CUDA) FREE FUNCTIONS (MATCHING V1 STAGES 3-6)
// =========================================================================

/**
 * @brief Top-level V1 (Basic CUDA) execution function for Stage 2 FAST-9 keypoint detection.
 *
 * Implements a 100% custom CUDA pipeline (zero Thrust/CUB/NPP dependencies):
 *   1. v1_fast_score_kernel (2D 16x16 grid): 4-point compass filter -> 16-point Bresenham circle
 *      test -> exact V0 FAST response score written to flat 1D score map.
 *   2. v1_fast_nms_compact_kernel (2D 16x16 grid): optional (2*nms_radius+1)^2 NMS with exact
 *      V0 tie-breaking (ny < y || (ny == y && nx < x)) and global atomicAdd compaction.
 *   3. v1_bitonic_sort_step_kernel (1D grid): custom Parallel Bitonic Sort over next power-of-two
 *      capacity by (response DESC, y ASC, x ASC) for 100% deterministic Top-K selection.
 *
 * Timing convention:
 *   - out_timing records pure GPU kernel times via CudaEventTimer (excluding H2D/D2H transfers).
 *   - out_transfer_ms accumulates H2D + D2H transfer times via CudaEventTimer.
 *
 * @param input Stage 2 input containing grayscale/blurred image and imageId.
 * @param config FAST configuration (identical parameters to V0).
 * @param out_timing Optional pointer to receive per-step GPU kernel timings (ms).
 * @param out_transfer_ms Optional pointer to accumulate H2D + D2H transfer time (ms).
 * @return Stage2Output Detected keypoints (deterministically ordered), source image, and imageId.
 */
Stage2Output V1_keypoint_detection_FAST(
    const Stage2Input& input,
    const FASTConfig& config = FASTConfig{},
    FASTTiming* out_timing = nullptr,
    double* out_transfer_ms = nullptr
);

/**
 * @brief Compatibility overload accepting Stage1Output directly from Stage 1.
 */
Stage2Output V1_keypoint_detection_FAST(
    const Stage1Output& stage1Output,
    const FASTConfig& config = FASTConfig{},
    FASTTiming* out_timing = nullptr,
    double* out_transfer_ms = nullptr
);

// =========================================================================
// 2. SERVICE CONTROLLER CLASS FOR STAGE 2 V1 (V1FASTController)
// =========================================================================

/**
 * @class V1FASTController
 * @brief Service controller orchestrating Stage 2 V1 (Basic CUDA) FAST-9 detection.
 */
class V1FASTController : public Service {
public:
    V1FASTController();
    explicit V1FASTController(const FASTConfig& config);
    ~V1FASTController() override;

    const FASTConfig& getConfig() const;
    void setConfig(const FASTConfig& config);
    void setThreshold(int threshold);
    void setConsecutivePixels(int consecutivePixels);
    void setUseNMS(bool useNms);
    void setMaxKeypoints(int maxKeypoints);

    const FASTTiming& getTiming() const;
    void setTiming(const FASTTiming& timing);
    double getStageTotalTime() const;
    double getAlgorithmTime() const;
    double getScoreCalculationTime() const;
    double getNmsTime() const;
    double getTopKSelectionTime() const;
    double getTransferTime() const;
    void resetTiming();

    Output* execute(const Input* input) const override;
    std::string getName() const override;
    double getExecutionTime() const override;

    Stage2Output V1_keypoint_detection_FAST(const Stage2Input& input);
    Stage2Output V1_keypoint_detection_FAST(const Stage2Input& input, const FASTConfig& config);

private:
    FASTConfig m_config;
    mutable FASTTiming m_timing;
    mutable double m_transfer_time_ms;
};
