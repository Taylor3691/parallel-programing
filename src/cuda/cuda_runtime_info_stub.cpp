/**
 * @file cuda_runtime_info_stub.cpp
 * @brief CPU-only fallback for GPU runtime queries (compiled when HAVE_CUDA=0).
 * @date 2026-11-29
 */

#include "cuda_device_types.hpp"

bool cudaIsAvailable() {
    return false;
}

std::string getActiveGpuDeviceName() {
    return "CPU Only (CUDA unavailable)";
}
