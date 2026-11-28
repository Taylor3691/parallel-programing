/**
 * @file v0_pipeline_runner.hpp
 * @brief Declarations for V0 sequential pipeline runner.
 * @authors Hoàng Ngọc (23120146), Lê Đức Thành (23120165)
 * @date 2026-10-26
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
 * @class V0PipelineRunner
 * @brief Reference Sequential CPU implementation (V0).
 *
 * Sequentially chains Stage 1 through Stage 6 using single-threaded C++ controllers.
 */
class V0PipelineRunner : public IPipelineRunner {
public:
    V0PipelineRunner();
    ~V0PipelineRunner() override = default;

    std::string getVersionName() const override {
        return "V0 - Sequential CPU (Single-thread reference)";
    }

    int getVersionId() const override {
        return 0;
    }

    PipelineRunResult run(const ColorImage& imgA, const ColorImage& imgB) override;

private:
    FASTConfig m_fastConfig;
    BriefConfig m_briefConfig;
    MatchingConfig m_matchingConfig;
    HomographyConfig m_homoConfig;
    WarpingBlendingConfig m_warpConfig;
};
