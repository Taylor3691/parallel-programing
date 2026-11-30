/**
 * @file V1-BRIEF.cu
 * @brief Stage 3 V1 (Basic CUDA) BRIEF-256 keypoint descriptor computation.
 * @authors Lê Đức Thành (23120165)
 * @date 2026-11-29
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
 * @brief Basic CUDA kernel for BRIEF-256 description (1 thread per keypoint).
 *
 * Each thread validates keypoint finiteness and image boundaries for all pattern pairs,
 * samples grayscale intensities from global memory, and packs 256 binary tests into
 * 8 uint32_t words in registers before writing to global memory.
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
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keypoints) {
        return;
    }

    const DeviceKeypoint kp = d_keypoints[idx];
    if (!isfinite(kp.x) || !isfinite(kp.y)) {
        d_valid[idx] = 0;
        return;
    }

    const int kx = static_cast<int>(roundf(kp.x));
    const int ky = static_cast<int>(roundf(kp.y));

    bool apply_rotation = false;
    float c = 1.0f;
    float s = 0.0f;
    if (use_keypoint_angle && d_angles != nullptr) {
        const float angle = d_angles[idx];
        if (fabsf(angle) > 1e-6f) {
            apply_rotation = true;
            c = cosf(angle);
            s = sinf(angle);
        }
    }

    std::uint32_t words[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

    for (int i = 0; i < num_tests; ++i) {
        const DeviceBriefPair pair = d_pattern[i];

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

        const std::uint8_t val1 = d_gray[p1_y * width + p1_x];
        const std::uint8_t val2 = d_gray[p2_y * width + p2_x];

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

Stage3Output V1_description_BRIEF(
    const Stage3Input& input,
    const BriefConfig& config,
    double* out_transfer_ms
) {
    Stage3Output output;
    if (input.image.empty() || input.keypoints.empty()) {
        return output;
    }

    // 1. Generate deterministic sampling pattern on Host (identical to V0)
    const auto p_start = std::chrono::high_resolution_clock::now();
    const BriefPattern pattern = V0__description_generate_pattern(config);
    const auto p_end = std::chrono::high_resolution_clock::now();
    output.timing.pattern_ms =
        std::chrono::duration<double, std::milli>(p_end - p_start).count();

    const int num_keypoints = static_cast<int>(input.keypoints.size());
    const int num_tests = static_cast<int>(pattern.tests.size());

    // 2. Prepare flat host buffers
    const FlatImage flat_gray = flattenGrayImage(input.image);

    std::vector<DeviceKeypoint> h_keypoints(static_cast<std::size_t>(num_keypoints));
    std::vector<float> h_angles;
    if (config.use_keypoint_angle) {
        h_angles.resize(static_cast<std::size_t>(num_keypoints));
    }

    for (int i = 0; i < num_keypoints; ++i) {
        const Keypoint& kp = input.keypoints[static_cast<std::size_t>(i)];
        h_keypoints[static_cast<std::size_t>(i)] = DeviceKeypoint{ kp.x, kp.y, kp.response };
        if (config.use_keypoint_angle) {
            h_angles[static_cast<std::size_t>(i)] = kp.angle;
        }
    }

    std::vector<DeviceBriefPair> h_pattern(static_cast<std::size_t>(num_tests));
    for (int i = 0; i < num_tests; ++i) {
        const BriefTestPair& pair = pattern.tests[static_cast<std::size_t>(i)];
        h_pattern[static_cast<std::size_t>(i)] = DeviceBriefPair{
            pair.first.x, pair.first.y,
            pair.second.x, pair.second.y
        };
    }

    // 3. Upload inputs to GPU global memory (RAII DeviceBuffer, timed via CudaEventTimer)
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

    DeviceBuffer<DeviceDescriptor> d_descriptors(static_cast<std::size_t>(num_keypoints));
    DeviceBuffer<std::uint8_t> d_valid(static_cast<std::size_t>(num_keypoints));

    // 4. Launch 1D Basic CUDA kernel (1 thread per keypoint)
    const int grid_size = cudaDivUp(num_keypoints, kBriefBlockSize);
    const bool reject_border = (config.border_mode == BriefBorderMode::Reject);

    CudaEventTimer kernel_timer;
    kernel_timer.start();
    v1_brief_describe_kernel<<<grid_size, kBriefBlockSize>>>(
        d_gray.data(),
        flat_gray.width,
        flat_gray.height,
        d_keypoints.data(),
        config.use_keypoint_angle ? d_angles.data() : nullptr,
        num_keypoints,
        d_pattern.data(),
        num_tests,
        config.use_keypoint_angle,
        reject_border,
        d_descriptors.data(),
        d_valid.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    const double kernel_ms = kernel_timer.stopMs();

    // 5. Download descriptors and validity flags to Host
    std::vector<DeviceDescriptor> h_descriptors(static_cast<std::size_t>(num_keypoints));
    std::vector<std::uint8_t> h_valid(static_cast<std::size_t>(num_keypoints), 0);

    d_descriptors.copyToHost(h_descriptors.data(), h_descriptors.size(), transfer_ms);
    d_valid.copyToHost(h_valid.data(), h_valid.size(), transfer_ms);

    if (out_transfer_ms != nullptr) {
        *out_transfer_ms += transfer_ms;
    }

    // 6. Compact valid keypoints in original order and count border rejections
    output.descriptors.reserve(static_cast<std::size_t>(num_keypoints));
    std::size_t skipped = 0;

    for (int i = 0; i < num_keypoints; ++i) {
        if (h_valid[static_cast<std::size_t>(i)] == 0) {
            ++skipped;
            continue;
        }
        BriefDescriptor desc{};
        const DeviceDescriptor& dev_desc = h_descriptors[static_cast<std::size_t>(i)];
        for (std::size_t w = 0; w < BriefDescriptor::kWordCount; ++w) {
            desc.words[w] = dev_desc.words[w];
        }
        output.descriptors.push_back(
            DescribedKeypoint{ input.keypoints[static_cast<std::size_t>(i)], desc }
        );
    }

    output.skipped_border_keypoints = skipped;
    output.timing.border_check_ms = 0.0; // Fused into v1_brief_describe_kernel
    output.timing.descriptor_ms = kernel_ms;
    output.timing.brief_algorithm_time_ms = output.timing.pattern_ms + kernel_ms;
    output.timing.stage_total_time_ms = output.timing.brief_algorithm_time_ms;
    output.timing.total_ms = output.timing.brief_algorithm_time_ms;

    return output;
}

Stage3Output V1_description_BRIEF(
    const Stage2Output& stage2Output,
    const BriefConfig& config,
    double* out_transfer_ms
) {
    Stage3Input s3Input(stage2Output);
    return V1_description_BRIEF(s3Input, config, out_transfer_ms);
}
