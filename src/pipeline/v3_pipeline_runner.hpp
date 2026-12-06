/**
 * @file v3_pipeline_runner.hpp
 * @brief Pure C++17 declarations for V3 Memory-Optimized CUDA pipeline runner
 *        (SMEM Tiling + Coalesced Transposed DT + Constant Memory + Kernel Fusion).
 * @authors Hoàng Ngọc (23120146)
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
 * @brief Memory-hierarchy & kernel-fusion optimized CUDA implementation (V3 — Lectures 02, 03, 06)
 *        built on top of the V2 2-stream, pinned-memory, device-resident infrastructure.
 *
 * Replaces Stage 1 (fused Grayscale + separable SMEM halo blur + __constant__ weights),
 * Stage 3 (__constant__ BRIEF pattern + __ldg() + uint4 vectorized stores),
 * Stage 4 (SMEM tiled brute-force Hamming matching + 64-bit __popcll), and
 * Stage 6 (analytical Image A + SMEM-transposed coalesced Distance Transform + fused warp-B/blend,
 * 13 bytes/pixel canvas VRAM) while reusing V2 Stage 2 (FAST) and V2 Stage 5 (RANSAC DLT).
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
