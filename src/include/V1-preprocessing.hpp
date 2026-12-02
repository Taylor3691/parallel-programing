/**
 * @file V1-preprocessing.hpp
 * @brief Header declarations for Stage 1 V1 (Basic CUDA) Preprocessing (Grayscale & Gaussian Blur 5x5).
 * @authors Nguyễn Tấn Hùng (23122007)
 * @date 2026-12-01
 */

#pragma once

#include "V0-preprocessing.hpp"

#include <string>

// =========================================================================
// 1. TOP-LEVEL V1 (BASIC CUDA) FREE FUNCTIONS
// =========================================================================

/**
 * @brief Converts an RGB Stage1Input to grayscale on the GPU using ITU-R BT.601.
 *
 * Uses a 1D CUDA grid (block = 256, 1 thread per pixel) reading flattened RGB bytes
 * from global memory and rounding with llround(0.299*R + 0.587*G + 0.114*B).
 *
 * @param input Stage 1 input containing ColorImage and imageId.
 * @param out_timing Optional pointer to accumulate kernel execution time (ms).
 * @param out_transfer_ms Optional pointer to accumulate H2D + D2H transfer time (ms).
 * @return Stage1Output Grayscale image and preserved imageId.
 */
Stage1Output V1_grayscale(
    const Stage1Input& input,
    PreprocessingTiming* out_timing = nullptr,
    double* out_transfer_ms = nullptr
);

/**
 * @brief Applies 5x5 Gaussian blur (sigma = 1.0, BORDER_REFLECT_101) to a grayscale Stage1Output on GPU.
 *
 * Uses a 2D CUDA grid (16x16, 1 thread per pixel) reading grayscale pixels and 25 float weights
 * directly from global memory.
 */
Stage1Output V1_blur(
    const Stage1Output& input,
    PreprocessingTiming* out_timing = nullptr,
    double* out_transfer_ms = nullptr
);

/**
 * @brief Applies 5x5 Gaussian blur to an RGB Stage1Input on GPU, then converts to grayscale on GPU.
 */
Stage1Output V1_blur(
    const Stage1Input& input,
    PreprocessingTiming* out_timing = nullptr,
    double* out_transfer_ms = nullptr
);

/**
 * @brief Standard Stage 1 V1 pipeline: Grayscale -> 5x5 Gaussian Blur on GPU.
 *
 * Keeps intermediate d_gray resident in VRAM between the two kernels, measuring
 * grayscale_time_ms and blur_time_ms separately via CudaEventTimer.
 */
Stage1Output V1_grayscaleThenBlur(
    const Stage1Input& input,
    PreprocessingTiming* out_timing = nullptr,
    double* out_transfer_ms = nullptr
);

/**
 * @brief Alternative Stage 1 V1 pipeline: 5x5 Color Gaussian Blur -> Grayscale on GPU.
 */
Stage1Output V1_blurThenGrayscale(
    const Stage1Input& input,
    PreprocessingTiming* out_timing = nullptr,
    double* out_transfer_ms = nullptr
);

// =========================================================================
// 2. SERVICE CONTROLLER CLASS FOR STAGE 1 V1 (V1PreprocessingController)
// =========================================================================

/**
 * @class V1PreprocessingController
 * @brief Service controller orchestrating Stage 1 V1 (Basic CUDA) preprocessing.
 */
class V1PreprocessingController : public Service {
public:
    V1PreprocessingController();
    ~V1PreprocessingController() override;

    const PreprocessingTiming& getTiming() const;
    void setTiming(const PreprocessingTiming& timing);
    double getGrayscaleTime() const;
    double getBlurTime() const;
    double getTotalTime() const;
    double getTransferTime() const;
    void resetTiming();

    Output* execute(const Input* input) const override;
    std::string getName() const override;
    double getExecutionTime() const override;

    Stage1Output V1_grayscale(const Stage1Input& input);
    Stage1Output V1_blur(const Stage1Output& input);
    Stage1Output V1_blur(const Stage1Input& input);
    Stage1Output V1_grayscaleThenBlur(const Stage1Input& input);
    Stage1Output V1_blurThenGrayscale(const Stage1Input& input);

private:
    mutable PreprocessingTiming m_timing;
    mutable double m_transfer_time_ms = 0.0;
};
