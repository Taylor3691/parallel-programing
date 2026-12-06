/**
 * @file cuda_buffer.cuh
 * @brief RAII 1D GPU global memory buffer (DeviceBuffer<T>) integrated with FlatImage and CudaEventTimer.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-11-29
 */

#pragma once

#include "cuda_common.cuh"
#include "flat_image.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

/**
 * @class DeviceBuffer
 * @brief RAII owner for a contiguous 1D GPU buffer (cudaMalloc / cudaFree).
 *        Automatically releases VRAM on scope exit to prevent OOM during repeated benchmarks.
 */
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(std::size_t count) {
        allocate(count);
    }

    ~DeviceBuffer() {
        release();
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : m_ptr(other.m_ptr), m_count(other.m_count), m_capacity(other.m_capacity) {
        other.m_ptr = nullptr;
        other.m_count = 0;
        other.m_capacity = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            m_ptr = other.m_ptr;
            m_count = other.m_count;
            m_capacity = other.m_capacity;
            other.m_ptr = nullptr;
            other.m_count = 0;
            other.m_capacity = 0;
        }
        return *this;
    }

    void allocate(std::size_t count) {
        if (count == m_count && count == m_capacity && (count == 0 || m_ptr != nullptr)) {
            return;
        }
        release();
        if (count == 0) {
            return;
        }
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&m_ptr), count * sizeof(T)));
        m_count = count;
        m_capacity = count;
    }

    /**
     * @brief Ensures device buffer holds at least `count` elements without reallocating when capacity suffices.
     *        Eliminates repeated cudaMalloc/cudaFree overhead across benchmark repetitions (V2+).
     */
    void reserve(std::size_t count) {
        if (count <= m_capacity && (count == 0 || m_ptr != nullptr)) {
            m_count = count;
            return;
        }
        release();
        if (count == 0) {
            return;
        }
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&m_ptr), count * sizeof(T)));
        m_count = count;
        m_capacity = count;
    }

    void release() noexcept {
        if (m_ptr != nullptr) {
            cudaFree(m_ptr);
            m_ptr = nullptr;
            m_count = 0;
            m_capacity = 0;
        }
    }

    void zero(cudaStream_t stream = 0) {
        if (m_count == 0 || m_ptr == nullptr) {
            return;
        }
        CUDA_CHECK(cudaMemsetAsync(m_ptr, 0, m_count * sizeof(T), stream));
    }

    void copyFromHost(const T* hostPtr, std::size_t count, double& transferMsAcc, cudaStream_t stream = 0) {
        if (count == 0) {
            return;
        }
        if (hostPtr == nullptr) {
            throw std::invalid_argument("DeviceBuffer::copyFromHost received null hostPtr");
        }
        if (count > m_count) {
            allocate(count);
        }
        CudaEventTimer timer;
        timer.start(stream);
        CUDA_CHECK(cudaMemcpyAsync(m_ptr, hostPtr, count * sizeof(T), cudaMemcpyHostToDevice, stream));
        transferMsAcc += timer.stopMs(stream);
    }

    void copyToHost(T* hostPtr, std::size_t count, double& transferMsAcc, cudaStream_t stream = 0) const {
        if (count == 0) {
            return;
        }
        if (hostPtr == nullptr) {
            throw std::invalid_argument("DeviceBuffer::copyToHost received null hostPtr");
        }
        if (count > m_count) {
            throw std::out_of_range("DeviceBuffer::copyToHost count exceeds allocated size");
        }
        CudaEventTimer timer;
        timer.start(stream);
        CUDA_CHECK(cudaMemcpyAsync(hostPtr, m_ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
        transferMsAcc += timer.stopMs(stream);
    }

    /**
     * @brief Non-blocking async H2D copy on the given CUDA stream (no event creation or host sync).
     */
    void copyFromHostAsync(const T* hostPtr, std::size_t count, cudaStream_t stream = 0) {
        if (count == 0) {
            m_count = 0;
            return;
        }
        if (hostPtr == nullptr) {
            throw std::invalid_argument("DeviceBuffer::copyFromHostAsync received null hostPtr");
        }
        reserve(count);
        CUDA_CHECK(cudaMemcpyAsync(m_ptr, hostPtr, count * sizeof(T), cudaMemcpyHostToDevice, stream));
    }

    /**
     * @brief Non-blocking async D2H copy on the given CUDA stream (no event creation or host sync).
     */
    void copyToHostAsync(T* hostPtr, std::size_t count, cudaStream_t stream = 0) const {
        if (count == 0) {
            return;
        }
        if (hostPtr == nullptr) {
            throw std::invalid_argument("DeviceBuffer::copyToHostAsync received null hostPtr");
        }
        if (count > m_capacity) {
            throw std::out_of_range("DeviceBuffer::copyToHostAsync count exceeds allocated capacity");
        }
        CUDA_CHECK(cudaMemcpyAsync(hostPtr, m_ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }

    T* data() noexcept { return m_ptr; }
    const T* data() const noexcept { return m_ptr; }
    std::size_t size() const noexcept { return m_count; }
    std::size_t capacity() const noexcept { return m_capacity; }
    std::size_t byteSize() const noexcept { return m_count * sizeof(T); }
    bool empty() const noexcept { return m_count == 0 || m_ptr == nullptr; }

private:
    T* m_ptr = nullptr;
    std::size_t m_count = 0;
    std::size_t m_capacity = 0;
};

// =========================================================================
// FlatImage <-> DeviceBuffer<uint8_t> convenience helpers
// =========================================================================

inline void uploadFlatImage(
    const FlatImage& src,
    DeviceBuffer<std::uint8_t>& dst,
    double& transferMsAcc,
    cudaStream_t stream = 0
) {
    if (src.empty()) {
        dst.release();
        return;
    }
    dst.copyFromHost(src.rawData(), src.byteSize(), transferMsAcc, stream);
}

inline FlatImage downloadToFlatImage(
    const DeviceBuffer<std::uint8_t>& src,
    int width,
    int height,
    int channels,
    double& transferMsAcc,
    cudaStream_t stream = 0
) {
    FlatImage out(width, height, channels);
    if (out.empty()) {
        return out;
    }
    src.copyToHost(out.rawData(), out.byteSize(), transferMsAcc, stream);
    return out;
}
