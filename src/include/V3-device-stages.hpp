/**
 * @file V3-device-stages.hpp
 * @brief Prototype declarations for V3 memory-optimized device-resident CUDA stage launchers.
 * @date 2026-12-02
 */

#pragma once

#include "cuda_pipeline_workspace.cuh"

/**
 * @brief Initializes Stage 1 1D separable Gaussian filter weights in __constant__ memory once.
 */
void V3_init_stage1_constants();

/**
 * @brief Stage 1 V3: Launches fused RGB->Grayscale + horizontal 5-tap blur (to br.d_scores)
 *        followed by vertical 5-tap blur (to br.d_blur) using SMEM halo tiling & __constant__ weights.
 */
void V3_stage1_launch(
    V2BranchWorkspace& br,
    int width,
    int height,
    cudaStream_t stream,
    V2EventPair& ev_gray_h,
    V2EventPair& ev_blur_v
);
