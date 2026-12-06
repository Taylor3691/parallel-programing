/**
 * @file v4_pipeline_runner_stub.cpp
 * @brief CPU-only stub for V4PipelineRunner when built without CUDA support (HAVE_CUDA=0).
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-06
 */

#include "v4_pipeline_runner.hpp"

#include "cuda_device_types.hpp"

class GpuPipelineWorkspace {};

V4PipelineRunner::V4PipelineRunner() = default;
V4PipelineRunner::~V4PipelineRunner() = default;

std::string V4PipelineRunner::getVersionName() const {
    return "V4 - Algorithmic CUDA (Stage 2 SMEM FAST-9 + Scan Radix Sort)";
}

int V4PipelineRunner::getVersionId() const {
    return 4;
}

PipelineRunResult V4PipelineRunner::run(const ColorImage& imgA, const ColorImage& imgB) {
    (void)imgA;
    (void)imgB;
    PipelineRunResult result;
    result.gpu_name = getActiveGpuDeviceName();
    result.success = false;
    result.error_message = "V4 (Algorithmic CUDA) was built without CUDA support (HAVE_CUDA=0).";
    return result;
}
