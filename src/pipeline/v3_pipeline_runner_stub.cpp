/**
 * @file v3_pipeline_runner_stub.cpp
 * @brief CPU-only stub for V3PipelineRunner when built without CUDA support (HAVE_CUDA=0).
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-12-05
 */

#include "v3_pipeline_runner.hpp"

#include "cuda_device_types.hpp"

class GpuPipelineWorkspace {};

V3PipelineRunner::V3PipelineRunner() = default;
V3PipelineRunner::~V3PipelineRunner() = default;

std::string V3PipelineRunner::getVersionName() const {
    return "V3 - Memory-Optimized CUDA (SMEM + Coalesced + Constant)";
}

int V3PipelineRunner::getVersionId() const {
    return 3;
}

PipelineRunResult V3PipelineRunner::run(const ColorImage& imgA, const ColorImage& imgB) {
    (void)imgA;
    (void)imgB;
    PipelineRunResult result;
    result.gpu_name = getActiveGpuDeviceName();
    result.success = false;
    result.error_message = "V3 (Memory-Optimized CUDA) was built without CUDA support (HAVE_CUDA=0).";
    return result;
}
