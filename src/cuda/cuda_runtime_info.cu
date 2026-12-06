/**
 * @file cuda_runtime_info.cu
 * @brief CUDA runtime device query implementation (compiled when HAVE_CUDA=1).
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-11-29
 */

#include "cuda_device_types.hpp"

#include <cuda_runtime.h>

#include <iomanip>
#include <sstream>

bool cudaIsAvailable() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0);
}

std::string getActiveGpuDeviceName() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return "CPU Only (No CUDA device detected)";
    }

    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        device = 0;
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        return "CUDA GPU (Unknown device)";
    }

    const double vramGb = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
    std::ostringstream oss;
    oss << prop.name << " (" << std::fixed << std::setprecision(1) << vramGb
        << " GB, sm_" << prop.major << prop.minor << ")";
    return oss.str();
}
