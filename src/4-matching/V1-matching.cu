/**
 * @file V1-matching.cu
 * @brief Stage 4 V1 (Basic CUDA) brute-force Hamming matching with Lowe's ratio test.
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-11-30
 */

#include "V1-matching.hpp"

#include "cuda_buffer.cuh"
#include "cuda_common.cuh"
#include "cuda_device_types.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

constexpr int kMatchBlockSize = 256;
constexpr int kInfDistance = 999999;  // Same sentinel as V0 (best / second-best start value)

/**
 * @brief Hamming distance between two 256-bit descriptors (8 x 32-bit words).
 *
 * XOR marks the differing bits, __popc counts them (one hardware instruction per word).
 */
__device__ __forceinline__ int v1_matching_hamming(
    const std::uint32_t (&a)[8],
    const DeviceDescriptor& b
) {
    int d = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        d += __popc(a[w] ^ b.words[w]);
    }
    return d;
}

/**
 * @brief Basic CUDA brute-force matching kernel (1 thread per query descriptor of A).
 *
 * Fuses Hamming distance computation and nearest-neighbour search: the thread keeps the
 * query descriptor in registers, scans all B descriptors from global memory and tracks the
 * best and second-best candidate with strict '<' (so the lowest index wins ties, as in V0).
 * It then applies the absolute distance threshold and Lowe's ratio test and writes one
 * DeviceMatch per query (valid = 1 if the match survives the filters).
 */
__global__ void v1_matching_bruteforce_kernel(
    const DeviceDescriptor* __restrict__ d_a,
    const DeviceDescriptor* __restrict__ d_b,
    int num_a,
    int num_b,
    int max_hamming_distance,
    float ratio_threshold,
    DeviceMatch* __restrict__ d_matches
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_a) {
        return;
    }

    // Query descriptor A[i] stays in registers for the whole scan.
    std::uint32_t qa[8];
    for (int w = 0; w < 8; ++w) {
        qa[w] = d_a[i].words[w];
    }

    int best_index = 0;
    int best_distance = kInfDistance;
    int second_distance = kInfDistance;

    for (int j = 0; j < num_b; ++j) {
        int d = v1_matching_hamming(qa, d_b[j]);
        // Same update rule as V0__matching_update_best_candidates (strict '<').
        if (d < best_distance) {
            second_distance = best_distance;
            best_distance = d;
            best_index = j;
        } else if (d < second_distance) {
            second_distance = d;
        }
    }

    // Absolute distance threshold.
    bool pass = (best_distance <= max_hamming_distance);

    // Lowe's ratio test (skipped when B has a single candidate, as in V0).
    if (pass && num_b > 1) {
        if (second_distance <= 0) {
            pass = (best_distance == 0);
        } else {
            float r = static_cast<float>(best_distance) / static_cast<float>(second_distance);
            pass = (r <= ratio_threshold);
        }
    }

    // Ratio stored in the match, same rule as V0__matching_create_match.
    float ratio;
    if (second_distance > 0) {
        ratio = static_cast<float>(best_distance) / static_cast<float>(second_distance);
    } else {
        ratio = (best_distance == 0) ? 0.0f : 1.0f;
    }

    DeviceMatch m;
    m.index_a = i;
    m.index_b = best_index;
    m.distance = best_distance;
    m.ratio = ratio;
    m.valid = pass ? 1 : 0;
    d_matches[i] = m;
}

/**
 * @brief Mutual nearest-neighbour check (1 thread per query descriptor of A).
 *
 * For every still-valid match (i -> j), scans all A descriptors for the nearest neighbour of
 * B[j]. If that reverse neighbour is not i (strict '<', lowest k wins ties) the match is invalidated.
 */
__global__ void v1_matching_crosscheck_kernel(
    const DeviceDescriptor* __restrict__ d_a,
    const DeviceDescriptor* __restrict__ d_b,
    int num_a,
    DeviceMatch* d_matches
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_a) {
        return;
    }
    if (d_matches[i].valid == 0) {
        return;
    }

    // Descriptor B[best_index] in registers.
    std::uint32_t qb[8];
    int j = d_matches[i].index_b;
    for (int w = 0; w < 8; ++w) {
        qb[w] = d_b[j].words[w];
    }

    int reverse_best_index = 0;
    int reverse_best_distance = kInfDistance;
    for (int k = 0; k < num_a; ++k) {
        int d = v1_matching_hamming(qb, d_a[k]);
        if (d < reverse_best_distance) {
            reverse_best_distance = d;
            reverse_best_index = k;
        }
    }

    if (reverse_best_index != i) {
        d_matches[i].valid = 0;
    }
}

static_assert(BriefDescriptor::kWordCount == 8,
              "DeviceDescriptor::words and the V1 kernels hardcode 8 words (256 bits)");

/// @brief Copies BRIEF descriptors into the flat DeviceDescriptor layout used by the GPU.
std::vector<DeviceDescriptor> V1_matching_to_device_descriptors(const std::vector<DescribedKeypoint>& src) {
    std::vector<DeviceDescriptor> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        for (std::size_t w = 0; w < BriefDescriptor::kWordCount; ++w) {
            out[i].words[w] = src[i].descriptor.words[w];
        }
    }
    return out;
}

} // namespace

Stage4Output V1_match(
    const Stage4Input& input,
    const MatchingConfig& config,
    double* out_transfer_ms
) {
    Stage4Output output;
    output.query_count = input.descriptors_a.size();
    output.candidate_count = input.descriptors_b.size();

    // 1. Validation (same behaviour as V0: empty input -> no matches, no rejections)
    auto val_start = std::chrono::high_resolution_clock::now();
    const bool is_empty = input.empty();
    auto val_end = std::chrono::high_resolution_clock::now();
    output.timing.validation_ms =
        std::chrono::duration<double, std::milli>(val_end - val_start).count();
    if (is_empty) {
        output.timing.total_ms = output.timing.validation_ms;
        return output;
    }

    const std::size_t num_a = input.descriptors_a.size();
    const std::size_t num_b = input.descriptors_b.size();

    if (num_a > static_cast<std::size_t>(INT_MAX) || num_b > static_cast<std::size_t>(INT_MAX)) {
        throw std::length_error("V1_match: descriptor count exceeds INT_MAX");
    }

    // 2. Flatten descriptors on host and upload to GPU global memory
    const std::vector<DeviceDescriptor> h_a = V1_matching_to_device_descriptors(input.descriptors_a);
    const std::vector<DeviceDescriptor> h_b = V1_matching_to_device_descriptors(input.descriptors_b);

    double transfer_ms = 0.0;
    DeviceBuffer<DeviceDescriptor> d_a;
    d_a.copyFromHost(h_a.data(), h_a.size(), transfer_ms);
    DeviceBuffer<DeviceDescriptor> d_b;
    d_b.copyFromHost(h_b.data(), h_b.size(), transfer_ms);
    DeviceBuffer<DeviceMatch> d_matches(num_a);

    // 3. Main kernel: Hamming + nearest-neighbour search + threshold + ratio test
    const int num_a_i32 = static_cast<int>(num_a);
    const int num_b_i32 = static_cast<int>(num_b);
    const int grid_size = cudaDivUp(num_a_i32, kMatchBlockSize);

    CudaEventTimer kernel_timer;
    kernel_timer.start();
    v1_matching_bruteforce_kernel<<<grid_size, kMatchBlockSize>>>(
        d_a.data(),
        d_b.data(),
        num_a_i32,
        num_b_i32,
        config.max_hamming_distance,
        config.ratio_threshold,
        d_matches.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    const double hamming_kernel_ms = kernel_timer.stopMs();

    // 4. Optional cross-check kernel
    double crosscheck_ms = 0.0;
    if (config.cross_check) {
        CudaEventTimer cc_timer;
        cc_timer.start();
        v1_matching_crosscheck_kernel<<<grid_size, kMatchBlockSize>>>(
            d_a.data(),
            d_b.data(),
            num_a_i32,
            d_matches.data()
        );
        CUDA_CHECK_LAST_KERNEL();
        crosscheck_ms = cc_timer.stopMs();
    }

    // 5. Download results
    std::vector<DeviceMatch> h_matches(num_a);
    d_matches.copyToHost(h_matches.data(), h_matches.size(), transfer_ms);
    if (out_transfer_ms != nullptr) {
        *out_transfer_ms += transfer_ms;
    }

    // 6. Host compaction in query order (same order V0 pushes matches)
    auto f_start = std::chrono::high_resolution_clock::now();
    std::vector<Match> matches;
    matches.reserve(num_a);
    for (std::size_t i = 0; i < num_a; ++i) {
        const DeviceMatch& dm = h_matches[i];
        if (dm.valid != 0) {
            Match m;
            m.index_a = static_cast<std::size_t>(dm.index_a);
            m.index_b = static_cast<std::size_t>(dm.index_b);
            m.distance = dm.distance;
            m.ratio = dm.ratio;
            if (V0__matching_validate_match(m, input)) {
                matches.push_back(m);
            } else {
                output.rejected_count++;
            }
        } else {
            output.rejected_count++;
        }
    }

    // 7. Optional sort, identical comparator to V0 (same input order -> same tie order)
    if (config.sort_by_distance && !matches.empty()) {
        std::sort(matches.begin(), matches.end(), [](const Match& a, const Match& b) {
            return a.distance < b.distance;
        });
    }
    auto f_end = std::chrono::high_resolution_clock::now();
    const double host_filter_ms = std::chrono::duration<double, std::milli>(f_end - f_start).count();

    output.matches = std::move(matches);
    output.timing.hamming_ms = hamming_kernel_ms;
    output.timing.search_ms = 0.0; // Fused into v1_matching_bruteforce_kernel
    output.timing.filtering_ms = crosscheck_ms + host_filter_ms;
    output.timing.total_ms = output.timing.validation_ms + output.timing.hamming_ms +
                             output.timing.search_ms + output.timing.filtering_ms;
    return output;
}
