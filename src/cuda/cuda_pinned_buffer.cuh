/**
 * @file cuda_pinned_buffer.cuh
 * @brief Bộ đệm RAII trên bộ nhớ host khóa trang (PinnedBuffer<T>) phục vụ DMA bất đồng bộ băng thông cao.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-02
 */

#pragma once

#include "cuda_common.cuh"
#include "image.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

/**
 * @class PinnedBuffer
 * @brief RAII owner for page-locked host memory allocated via cudaHostAlloc / freed via cudaFreeHost.
 *
 * Implements capacity-preserving reserve() to avoid repeated cudaHostAlloc/cudaFreeHost overhead
 * across benchmark repetitions while enabling true non-blocking cudaMemcpyAsync transfers.
 */
template <typename T>
class PinnedBuffer {
public:
    PinnedBuffer() = default;

    explicit PinnedBuffer(std::size_t count) {
        reserve(count);
    }

    ~PinnedBuffer() {
        release();
    }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    PinnedBuffer(PinnedBuffer&& other) noexcept
        : m_ptr(other.m_ptr), m_count(other.m_count), m_capacity(other.m_capacity) {
        other.m_ptr = nullptr;
        other.m_count = 0;
        other.m_capacity = 0;
    }

    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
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

    void reserve(std::size_t count) {
        if (count <= m_capacity && (count == 0 || m_ptr != nullptr)) {
            m_count = count;
            return;
        }
        release();
        if (count == 0) {
            return;
        }
        CUDA_CHECK(cudaHostAlloc(
            reinterpret_cast<void**>(&m_ptr),
            count * sizeof(T),
            cudaHostAllocDefault
        ));
        m_count = count;
        m_capacity = count;
    }

    void release() noexcept {
        if (m_ptr != nullptr) {
            cudaFreeHost(m_ptr);
            m_ptr = nullptr;
            m_count = 0;
            m_capacity = 0;
        }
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

/**
 * @brief Validates a 3-channel ColorImage and packs its rows directly into a reusable PinnedBuffer.
 *        Eliminates intermediate pageable FlatImage allocation and extra CPU memcpy.
 */
inline void packColorImageToPinned(
    const ColorImage& src,
    PinnedBuffer<std::uint8_t>& dst
) {
    if (src.empty()) {
        dst.reserve(0);
        return;
    }
    if (src.channels != 3) {
        throw std::invalid_argument("ColorImage phai co dung 3 kenh RGB");
    }
    if (src.data.size() != static_cast<std::size_t>(src.height)) {
        throw std::invalid_argument("So hang cua ColorImage khong khop chieu cao");
    }

    const std::size_t row_bytes = static_cast<std::size_t>(src.width) * 3u;
    const std::size_t total_bytes = row_bytes * static_cast<std::size_t>(src.height);
    dst.reserve(total_bytes);

    std::uint8_t* out_ptr = dst.data();
    for (int y = 0; y < src.height; ++y) {
        if (src.data[static_cast<std::size_t>(y)].size() != row_bytes) {
            throw std::invalid_argument("Kich thuoc hang cua ColorImage khong dong nhat");
        }
        std::memcpy(
            out_ptr + static_cast<std::size_t>(y) * row_bytes,
            src.data[static_cast<std::size_t>(y)].data(),
            row_bytes
        );
    }
}

/**
 * @brief Pre-allocates row vectors of a ColorImage without the redundant per-pixel zeroing loop
 *        performed by ColorImage::resize(). Designed to run on CPU concurrently with GPU Stage 6.
 */
inline void prepareColorImageRows(
    ColorImage& dst,
    int width,
    int height
) {
    if (width <= 0 || height <= 0) {
        dst.clear();
        return;
    }
    dst.width = width;
    dst.height = height;
    dst.channels = 3;
    dst.filePath.clear();
    const std::size_t row_bytes = static_cast<std::size_t>(width) * 3u;
    dst.data.resize(static_cast<std::size_t>(height));
    for (int y = 0; y < height; ++y) {
        dst.data[static_cast<std::size_t>(y)].resize(row_bytes);
    }
}

/**
 * @brief Copies a contiguous horizontal range of rows [y_begin, y_end) from a pinned flat RGB
 *        buffer into a pre-allocated ColorImage.
 */
inline void copyPinnedRowsToColorImage(
    const std::uint8_t* pinned_rgb,
    int width,
    int y_begin,
    int y_end,
    ColorImage& dst
) {
    if (pinned_rgb == nullptr || y_begin >= y_end) {
        return;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(width) * 3u;
    for (int y = y_begin; y < y_end; ++y) {
        std::memcpy(
            dst.data[static_cast<std::size_t>(y)].data(),
            pinned_rgb + static_cast<std::size_t>(y) * row_bytes,
            row_bytes
        );
    }
}
