/**
 * @file cuda_device_types.hpp
 * @brief Các struct POD dùng chung host/device và prototype truy vấn thông tin GPU runtime (an toàn C++17 & CUDA).
 * @authors Hoàng Ngọc (23120146), Lê Đức Thành (23120165)
 * @date 2026-12-03
 * @history
 *   - 2026-11-29 | Hoàng Ngọc (23120146): Khởi tạo POD struct dùng chung host/device và prototype truy vấn GPU runtime.
 *   - 2026-12-03 | Lê Đức Thành (23120165): Mở rộng struct hỗ trợ Stage 3 V3 BRIEF-256 (`__constant__`, `__ldg()`, `uint4`).
 */

#pragma once

#include <cstdint>
#include <string>

/**
 * @struct DeviceKeypoint
 * @brief Contiguous POD keypoint layout for Stage 2 -> Stage 3 GPU buffers (12 bytes).
 */
struct DeviceKeypoint {
    float x;
    float y;
    float response;
};

/**
 * @struct DeviceBriefPair
 * @brief One BRIEF binary comparison offset pair (p1, p2) in patch coordinates (16 bytes).
 */
struct DeviceBriefPair {
    int x1;
    int y1;
    int x2;
    int y2;
};

/**
 * @struct DeviceDescriptor
 * @brief Contiguous 256-bit binary BRIEF descriptor packed into 8 uint32_t words (32 bytes).
 */
struct alignas(16) DeviceDescriptor {
    std::uint32_t words[8];
};

/**
 * @struct DeviceMatch
 * @brief Contiguous match output from Stage 4 GPU brute-force matching.
 */
struct DeviceMatch {
    int index_a;
    int index_b;
    int distance;
    float ratio;
    std::uint8_t valid;
};

/**
 * @struct DeviceCorrespondence
 * @brief Matched 2D point pair (pt_a, pt_b) for Stage 5 GPU RANSAC evaluation (16 bytes).
 */
struct DeviceCorrespondence {
    float ax;
    float ay;
    float bx;
    float by;
};

/**
 * @brief Returns true if CUDA runtime support was compiled in and at least one CUDA GPU is detected.
 */
bool cudaIsAvailable();

/**
 * @brief Returns formatted active GPU description, e.g.
 *        "NVIDIA GeForce RTX 4050 Laptop GPU (6.0 GB, sm_89)" or "CPU Only (CUDA unavailable)".
 */
std::string getActiveGpuDeviceName();
