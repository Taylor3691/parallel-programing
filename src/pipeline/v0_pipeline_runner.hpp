#pragma once

#include "ipipeline_runner.hpp"
#include "V0-preprocessing.hpp"
#include "V0-FAST.hpp"
#include "V0-BRIEF.hpp"
#include "V0-mactching.hpp"
#include "V0-homography.hpp"

/**
 * @class V0PipelineRunner
 * @brief Reference Sequential CPU implementation (V0).
 *
 * Sequentially chains Stage 1 through Stage 5 using single-threaded C++ controllers,
 * with an inline placeholder for Stage 6 (Warping & Blending) until integrated.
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
};
