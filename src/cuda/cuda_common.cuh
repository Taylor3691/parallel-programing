/**
 * @file cuda_common.cuh
 * @brief Macro kiểm tra lỗi CUDA, hàm tính kích thước grid và bộ đo thời gian RAII CudaEventTimer.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-11-29
 */

#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        const cudaError_t cuda_err__ = (call);                                                    \
        if (cuda_err__ != cudaSuccess) {                                                          \
            std::ostringstream cuda_oss__;                                                        \
            cuda_oss__ << "CUDA error at " << __FILE__ << ":" << __LINE__ << " (" << #call << "): " \
                       << cudaGetErrorString(cuda_err__);                                         \
            throw std::runtime_error(cuda_oss__.str());                                           \
        }                                                                                         \
    } while (0)

#define CUDA_CHECK_LAST_KERNEL()                                                                  \
    do {                                                                                          \
        const cudaError_t cuda_err__ = cudaGetLastError();                                        \
        if (cuda_err__ != cudaSuccess) {                                                          \
            std::ostringstream cuda_oss__;                                                        \
            cuda_oss__ << "CUDA kernel launch error at " << __FILE__ << ":" << __LINE__ << ": "   \
                       << cudaGetErrorString(cuda_err__);                                         \
            throw std::runtime_error(cuda_oss__.str());                                           \
        }                                                                                         \
    } while (0)

inline int cudaDivUp(int n, int blockSize) {
    return (n + blockSize - 1) / blockSize;
}

/**
 * @class CudaEventTimer
 * @brief RAII GPU event timer compliant with Final.pdf Section 4.2
 *        (uses cudaEventRecord + cudaEventSynchronize + cudaEventElapsedTime).
 */
class CudaEventTimer {
public:
    CudaEventTimer() {
        CUDA_CHECK(cudaEventCreate(&m_start));
        CUDA_CHECK(cudaEventCreate(&m_stop));
    }

    ~CudaEventTimer() {
        if (m_start != nullptr) {
            cudaEventDestroy(m_start);
            m_start = nullptr;
        }
        if (m_stop != nullptr) {
            cudaEventDestroy(m_stop);
            m_stop = nullptr;
        }
    }

    CudaEventTimer(const CudaEventTimer&) = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;

    void start(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(m_start, stream));
    }

    double stopMs(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(m_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(m_stop));
        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, m_start, m_stop));
        return static_cast<double>(elapsed_ms);
    }

private:
    cudaEvent_t m_start = nullptr;
    cudaEvent_t m_stop = nullptr;
};
