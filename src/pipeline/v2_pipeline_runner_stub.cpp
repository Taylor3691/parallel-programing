/**
 * @file v2_pipeline_runner_stub.cpp
 * @brief CPU-only stub for V2PipelineRunner when built without CUDA support (HAVE_CUDA=0).
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-02
 */

#include "v2_pipeline_runner.hpp"

#include "cuda_device_types.hpp"

class GpuPipelineWorkspace {};

V2PipelineRunner::V2PipelineRunner() = default;
V2PipelineRunner::~V2PipelineRunner() = default;

std::string V2PipelineRunner::getVersionName() const {
    return "V2 - Device-Resident CUDA (Pinned + 2 Streams)";
}

int V2PipelineRunner::getVersionId() const {
    return 2;
}

PipelineRunResult V2PipelineRunner::run(const ColorImage& imgA, const ColorImage& imgB) {
    (void)imgA;
    (void)imgB;
    PipelineRunResult result;
    result.gpu_name = getActiveGpuDeviceName();
    result.success = false;
    result.error_message = "V2 (Device-Resident CUDA) was built without CUDA support (HAVE_CUDA=0).";
    return result;
}
