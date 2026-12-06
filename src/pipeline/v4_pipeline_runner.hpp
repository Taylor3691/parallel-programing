/**
 * @file v4_pipeline_runner.hpp
 * @brief Pure C++17 declarations for V4 Algorithmic CUDA pipeline runner
 *        (Stage 2 SMEM Halo FAST-9 + GPU 1-Bit Radix Sort via Blelloch Scan `noOneBefore`).
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-06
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
 * @class V4PipelineRunner
 * @brief Algorithmic CUDA optimization (V4) built on top of V3's memory-hierarchy &
 *        kernel-fusion infrastructure, replacing Stage 2 with SMEM-tiled FAST-9 and
 *        1-bit GPU Radix Sort (Counting Sort 0/1 with `noOneBefore` via Blelloch Exclusive Scan).
 */
class V4PipelineRunner : public IPipelineRunner {
public:
    V4PipelineRunner();
    ~V4PipelineRunner() override;

    V4PipelineRunner(const V4PipelineRunner&) = delete;
    V4PipelineRunner& operator=(const V4PipelineRunner&) = delete;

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
