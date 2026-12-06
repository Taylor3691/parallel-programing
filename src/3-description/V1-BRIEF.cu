/**
 * @file V1-BRIEF.cu
 * @brief Triển khai Stage 3 V1 (Basic CUDA): trích xuất vector mô tả nhị phân BRIEF-256 (global memory).
 * @authors Lê Đức Thành (23120165)
 * @date 2026-11-30
 */

#include "V1-BRIEF.hpp"

#include "cuda_buffer.cuh"
#include "cuda_common.cuh"
#include "cuda_device_types.hpp"
#include "flat_image.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int kBriefBlockSize = 256;

/**
 * @brief Kernel CUDA cơ bản trích xuất BRIEF-256 (1 thread/keypoint, block 1D 256).
 *
 * Mỗi thread kiểm tra tọa độ hữu hạn và biên ảnh cho mọi cặp điểm mẫu, đọc cường độ
 * ảnh xám từ global memory, rồi đóng gói 256 phép so sánh nhị phân thành 8 từ uint32_t
 * trên thanh ghi trước khi ghi ra global memory.
 */
__global__ void v1_brief_describe_kernel(
    const std::uint8_t* __restrict__ d_gray,
    int width,
    int height,
    const DeviceKeypoint* __restrict__ d_keypoints,
    const float* __restrict__ d_angles,
    int num_keypoints,
    const DeviceBriefPair* __restrict__ d_pattern,
    int num_tests,
    bool use_keypoint_angle,
    bool reject_border,
    DeviceDescriptor* __restrict__ d_descriptors,
    std::uint8_t* __restrict__ d_valid
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keypoints) {
        return;
    }

    DeviceKeypoint kp = d_keypoints[idx];
    if (!isfinite(kp.x) || !isfinite(kp.y)) {
        d_valid[idx] = 0;
        return;
    }

    int kx = static_cast<int>(roundf(kp.x));
    int ky = static_cast<int>(roundf(kp.y));

    bool apply_rotation = false;
    float c = 1.0f;
    float s = 0.0f;
    if (use_keypoint_angle && d_angles != nullptr) {
        float angle = d_angles[idx];
        if (fabsf(angle) > 1e-6f) {
            apply_rotation = true;
            c = cosf(angle);
            s = sinf(angle);
        }
    }

    std::uint32_t words[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

    for (int i = 0; i < num_tests; ++i) {
        DeviceBriefPair pair = d_pattern[i];

        int p1_x = 0;
        int p1_y = 0;
        int p2_x = 0;
        int p2_y = 0;

        if (apply_rotation) {
            p1_x = kx + static_cast<int>(roundf(c * static_cast<float>(pair.x1) - s * static_cast<float>(pair.y1)));
            p1_y = ky + static_cast<int>(roundf(s * static_cast<float>(pair.x1) + c * static_cast<float>(pair.y1)));
            p2_x = kx + static_cast<int>(roundf(c * static_cast<float>(pair.x2) - s * static_cast<float>(pair.y2)));
            p2_y = ky + static_cast<int>(roundf(s * static_cast<float>(pair.x2) + c * static_cast<float>(pair.y2)));
        } else {
            p1_x = kx + pair.x1;
            p1_y = ky + pair.y1;
            p2_x = kx + pair.x2;
            p2_y = ky + pair.y2;
        }

        if (reject_border) {
            if (p1_x < 0 || p1_x >= width || p1_y < 0 || p1_y >= height ||
                p2_x < 0 || p2_x >= width || p2_y < 0 || p2_y >= height) {
                d_valid[idx] = 0;
                return;
            }
        }

        std::uint8_t val1 = d_gray[p1_y * width + p1_x];
        std::uint8_t val2 = d_gray[p2_y * width + p2_x];

        if (val1 < val2 && i < 256) {
            words[i >> 5] |= (1u << (i & 31));
        }
    }

    for (int w = 0; w < 8; ++w) {
        d_descriptors[idx].words[w] = words[w];
    }
    d_valid[idx] = 1;
}

} // namespace

// Hàm điều phối Stage 3 V1: sinh mẫu cặp điểm cố định theo seed, chép H2D, chạy kernel BRIEF-256 và lọc biên.
Stage3Output V1_description_BRIEF(
    const Stage3Input& input,
    const BriefConfig& config,
    double* out_transfer_ms
) {
    Stage3Output output;
    if (input.image.empty() || input.keypoints.empty()) {
        return output;
    }

    // 1. Sinh mẫu cặp điểm tất định trên host (giống hệt V0)
    auto p_start = std::chrono::high_resolution_clock::now();
    BriefPattern pattern = V0__description_generate_pattern(config);
    auto p_end = std::chrono::high_resolution_clock::now();
    output.timing.pattern_ms =
        std::chrono::duration<double, std::milli>(p_end - p_start).count();

    std::size_t num_keypoints = input.keypoints.size();
    std::size_t num_tests = pattern.tests.size();

    // 2. Chuẩn bị các buffer phẳng trên host
    const FlatImage flat_gray = flattenGrayImage(input.image);

    std::vector<DeviceKeypoint> h_keypoints(num_keypoints);
    std::vector<float> h_angles;
    if (config.use_keypoint_angle) {
        h_angles.resize(num_keypoints);
    }

    for (std::size_t i = 0; i < num_keypoints; ++i) {
        const Keypoint& kp = input.keypoints[i];
        h_keypoints[i] = DeviceKeypoint{ kp.x, kp.y, kp.response };
        if (config.use_keypoint_angle) {
            h_angles[i] = kp.angle;
        }
    }

    std::vector<DeviceBriefPair> h_pattern(num_tests);
    for (std::size_t i = 0; i < num_tests; ++i) {
        const BriefTestPair& pair = pattern.tests[i];
        h_pattern[i] = DeviceBriefPair{
            pair.first.x, pair.first.y,
            pair.second.x, pair.second.y
        };
    }

    // 3. Đẩy dữ liệu đầu vào lên global memory GPU (RAII DeviceBuffer, đo bằng CudaEventTimer)
    double transfer_ms = 0.0;

    DeviceBuffer<std::uint8_t> d_gray;
    uploadFlatImage(flat_gray, d_gray, transfer_ms);

    DeviceBuffer<DeviceKeypoint> d_keypoints;
    d_keypoints.copyFromHost(h_keypoints.data(), h_keypoints.size(), transfer_ms);

    DeviceBuffer<float> d_angles;
    if (config.use_keypoint_angle && !h_angles.empty()) {
        d_angles.copyFromHost(h_angles.data(), h_angles.size(), transfer_ms);
    }

    DeviceBuffer<DeviceBriefPair> d_pattern;
    d_pattern.copyFromHost(h_pattern.data(), h_pattern.size(), transfer_ms);

    DeviceBuffer<DeviceDescriptor> d_descriptors(num_keypoints);
    DeviceBuffer<std::uint8_t> d_valid(num_keypoints);

    // 4. Chạy kernel CUDA 1D cơ bản (1 thread/keypoint)
    int num_keypoints_i32 = static_cast<int>(num_keypoints);
    int num_tests_i32 = static_cast<int>(num_tests);
    int grid_size = cudaDivUp(num_keypoints_i32, kBriefBlockSize);
    bool reject_border = (config.border_mode == BriefBorderMode::Reject);

    CudaEventTimer kernel_timer;
    kernel_timer.start();
    v1_brief_describe_kernel<<<grid_size, kBriefBlockSize>>>(
        d_gray.data(),
        flat_gray.width,
        flat_gray.height,
        d_keypoints.data(),
        config.use_keypoint_angle ? d_angles.data() : nullptr,
        num_keypoints_i32,
        d_pattern.data(),
        num_tests_i32,
        config.use_keypoint_angle,
        reject_border,
        d_descriptors.data(),
        d_valid.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    double kernel_ms = kernel_timer.stopMs();

    // 5. Tải descriptor và cờ hợp lệ về host
    std::vector<DeviceDescriptor> h_descriptors(num_keypoints);
    std::vector<std::uint8_t> h_valid(num_keypoints, 0);

    d_descriptors.copyToHost(h_descriptors.data(), h_descriptors.size(), transfer_ms);
    d_valid.copyToHost(h_valid.data(), h_valid.size(), transfer_ms);

    if (out_transfer_ms != nullptr) {
        *out_transfer_ms += transfer_ms;
    }

    // 6. Nén các keypoint hợp lệ giữ nguyên thứ tự gốc và đếm số điểm bị loại ở biên
    output.descriptors.reserve(num_keypoints);
    std::size_t skipped = 0;

    for (std::size_t i = 0; i < num_keypoints; ++i) {
        if (h_valid[i] == 0) {
            ++skipped;
            continue;
        }
        BriefDescriptor desc{};
        const DeviceDescriptor& dev_desc = h_descriptors[i];
        for (std::size_t w = 0; w < BriefDescriptor::kWordCount; ++w) {
            desc.words[w] = dev_desc.words[w];
        }
        output.descriptors.push_back(
            DescribedKeypoint{ input.keypoints[i], desc }
        );
    }

    output.skipped_border_keypoints = skipped;
    output.timing.border_check_ms = 0.0; // Đã gộp vào v1_brief_describe_kernel
    output.timing.descriptor_ms = kernel_ms;
    output.timing.brief_algorithm_time_ms = output.timing.pattern_ms + kernel_ms;
    output.timing.stage_total_time_ms = output.timing.brief_algorithm_time_ms;
    output.timing.total_ms = output.timing.brief_algorithm_time_ms;

    return output;
}

// Hàm điều phối Stage 3 V1: sinh mẫu cặp điểm cố định theo seed, chép H2D, chạy kernel BRIEF-256 và lọc biên.
Stage3Output V1_description_BRIEF(
    const Stage2Output& stage2Output,
    const BriefConfig& config,
    double* out_transfer_ms
) {
    Stage3Input s3Input(stage2Output);
    return V1_description_BRIEF(s3Input, config, out_transfer_ms);
}
