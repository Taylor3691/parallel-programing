/**
 * @file v2_pipeline_runner.hpp
 * @brief Pure C++17 declarations for V2 Optimized CUDA pipeline runner
 *        (Device-Resident VRAM Workspace + Pinned Host Memory + 2 Non-Blocking CUDA Streams).
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-02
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
 * @class V2PipelineRunner
 * @brief System/Pipeline-optimized CUDA implementation (V2 — Lecture 07).
 *
 * Keeps all intermediate data device-resident from Stage 1 through Stage 6, reuses VRAM and
 * page-locked (pinned) host buffers across runs via a persistent GpuPipelineWorkspace, executes
 * Image A and Image B concurrently on two cudaStreamNonBlocking streams joined via GPU-side
 * cudaStreamWaitEvent, hides output ColorImage row allocation behind GPU Stage 6 compute, and
 * pipelines final panorama D2H in 4 chunks overlapped with host row copies.
 */
class V2PipelineRunner : public IPipelineRunner {
public:
    V2PipelineRunner();
    ~V2PipelineRunner() override;

    V2PipelineRunner(const V2PipelineRunner&) = delete;
    V2PipelineRunner& operator=(const V2PipelineRunner&) = delete;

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
