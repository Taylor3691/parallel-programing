/**
 * @file ipipeline_runner.hpp
 * @brief Abstract pipeline runner interface for multi-version execution (V0-V3).
 * @authors Lê Đức Thành (23120165)
 * @date 2026-10-25
 */

#pragma once

#include "pipeline_types.hpp"

#include <string>

/**
 * @class IPipelineRunner
 * @brief Common interface for executing an image stitching pipeline version.
 *
 * Designed to seamlessly support:
 *   - V0: Sequential CPU Reference
 *   - V1: Basic CUDA Implementation
 *   - V2+: Optimized CUDA Implementations
 */
class IPipelineRunner {
public:
    virtual ~IPipelineRunner() = default;

    /**
     * @brief Descriptive title of the implementation (e.g. "V0 - Sequential CPU").
     */
    virtual std::string getVersionName() const = 0;

    /**
     * @brief Numeric ID of the version (0, 1, 2, ...).
     */
    virtual int getVersionId() const = 0;

    /**
     * @brief Execute one full pipeline run on the pair of input images.
     * @param imgA Reference left image (Image A)
     * @param imgB Right image to warp onto A (Image B)
     * @return PipelineRunResult containing timing breakdown, telemetry, and output panorama.
     */
    virtual PipelineRunResult run(const ColorImage& imgA, const ColorImage& imgB) = 0;
};
