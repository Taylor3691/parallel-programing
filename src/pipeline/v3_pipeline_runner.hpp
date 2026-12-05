/**
 * @file v3_pipeline_runner.hpp
 * @brief Pure C++17 declarations for V3 Memory-Optimized CUDA pipeline runner
 *        (V2 infrastructure + SMEM tiling + coalesced access + __constant__ memory in Stages 1, 3, 4, 6).
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-12-05
 */

#pragma once

#include "ipipeline_runner.hpp"
#include "V0-BRIEF.hpp"
#include "V0-FAST.hpp"
#include "V0-homography.hpp"
#include "V0-mactching.hpp"
#include "V0-preprocessing.hpp"
#include "V0-warping-blending.hpp"

#include <memory>
#include <string>

class GpuPipelineWorkspace;

/**
 * @class V3PipelineRunner
 * @brief Memory-hierarchy-optimized CUDA implementation (V3).
 *
 * Runs on the same infrastructure as V2 (persistent GpuPipelineWorkspace, pinned buffers, two
 * non-blocking streams, 4-chunk async panorama D2H). Stages 1, 3, 4 and 6 use the V3 launchers
 * (shared-memory tiling, coalesced access, __constant__ memory); Stages 2 and 5 reuse V2.
 */
class V3PipelineRunner : public IPipelineRunner {
public:
    V3PipelineRunner();
    ~V3PipelineRunner() override;

    V3PipelineRunner(const V3PipelineRunner&) = delete;
    V3PipelineRunner& operator=(const V3PipelineRunner&) = delete;

    std::string getVersionName() const override;
    int getVersionId() const override;
    PipelineRunResult run(const ColorImage& imgA, const ColorImage& imgB) override;

private:
    FASTConfig m_fastConfig;
    BriefConfig m_briefConfig;
    MatchingConfig m_matchingConfig;
    HomographyConfig m_homoConfig;
    WarpingBlendingConfig m_warpConfig;
    std::unique_ptr<GpuPipelineWorkspace> m_workspace;
};
