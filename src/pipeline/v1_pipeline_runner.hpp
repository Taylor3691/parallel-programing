/**
 * @file v1_pipeline_runner.hpp
 * @brief Declarations for V1 Basic CUDA pipeline runner chaining all 6 GPU stages.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-02
 */

#pragma once

#include "ipipeline_runner.hpp"
#include "V0-preprocessing.hpp"
#include "V0-FAST.hpp"
#include "V0-BRIEF.hpp"
#include "V0-mactching.hpp"
#include "V0-homography.hpp"
#include "V0-warping-blending.hpp"

/**
 * @class V1PipelineRunner
 * @brief Basic CUDA implementation (V1) chaining all 6 GPU stages sequentially.
 *
 * Uses identical algorithm parameters and thresholds as V0PipelineRunner so that
 * speedup and correctness comparisons against V0 are strictly fair.
 * Each stage runs its basic CUDA kernels and reports GPU kernel timings via
 * CudaEventTimer alongside per-stage H2D+D2H transfer times and host glue overhead.
 */
class V1PipelineRunner : public IPipelineRunner {
public:
    V1PipelineRunner();
    ~V1PipelineRunner() override = default;

    std::string getVersionName() const override {
        return "V1 - Basic CUDA (6-stage GPU kernels)";
    }

    int getVersionId() const override {
        return 1;
    }

    PipelineRunResult run(const ColorImage& imgA, const ColorImage& imgB) override;

private:
    FASTConfig m_fastConfig;
    BriefConfig m_briefConfig;
    MatchingConfig m_matchingConfig;
    HomographyConfig m_homoConfig;
    WarpingBlendingConfig m_warpConfig;
};
