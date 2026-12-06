/**
 * @file v2_stages_1to5.cu
 * @brief Triển khai các CUDA kernel & launcher chạy trực tiếp trên VRAM (non-blocking streams) cho Stages 1–5 (V2).
 *        Giữ nguyên toán học và quy tắc phá vỡ hòa của V1 để bảo toàn kết quả bit-exact 100%,
 *        chỉ cô lập tối ưu hệ thống (Device-Resident VRAM, Pinned Memory, Reusable Workspace, 2 CUDA Streams).
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-02
 */

#include "V2-device-stages.hpp"

#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kV2GrayBlockSize = 256;
constexpr int kV2BlurBlockDim = 16;
constexpr int kV2GaussianKernelSize = 5;
constexpr int kV2GaussianRadius = 2;
constexpr double kV2GaussianSigma = 1.0;

constexpr int kV2FastBlockX = 16;
constexpr int kV2FastBlockY = 16;
constexpr int kV2BitonicBlockSize = 256;
constexpr int kV2BriefBlockSize = 256;
constexpr int kV2CompactBlockSize = 256;
constexpr int kV2MatchBlockSize = 256;
constexpr int kV2InfDistance = 999999;
constexpr int kV2RansacBlockSize = 128;

// =========================================================================
// STAGE 1: TIỀN XỬ LÝ (GRAYSCALE BT.601 + GAUSSIAN BLUR 2D 5x5)
// =========================================================================

__device__ __forceinline__ int v2_prep_reflect101(int p, int len) {
    if (len <= 1) {
        return 0;
    }
    while (p < 0 || p >= len) {
        if (p < 0) {
            p = -p;
        } else if (p >= len) {
            p = 2 * len - 2 - p;
        }
    }
    return p;
}

__device__ __forceinline__ std::uint8_t v2_prep_clamp_u8(long long val) {
    if (val < 0) {
        return 0u;
    }
    if (val > 255) {
        return 255u;
    }
    return static_cast<std::uint8_t>(val);
}

std::vector<float> v2_prep_create_gaussian_kernel_5x5(double sigma = kV2GaussianSigma) {
    std::vector<double> weights(kV2GaussianKernelSize * kV2GaussianKernelSize);
    double sum = 0.0;
    for (int y = -kV2GaussianRadius; y <= kV2GaussianRadius; ++y) {
        for (int x = -kV2GaussianRadius; x <= kV2GaussianRadius; ++x) {
            const double w = std::exp(-(x * x + y * y) / (2.0 * sigma * sigma));
            weights[static_cast<std::size_t>((y + kV2GaussianRadius) * kV2GaussianKernelSize +
                                             (x + kV2GaussianRadius))] = w;
            sum += w;
        }
    }
    std::vector<float> out(weights.size());
    for (std::size_t i = 0; i < weights.size(); ++i) {
        out[i] = static_cast<float>(weights[i] / sum);
    }
    return out;
}

// [Stage 1 V2] Chuyển ảnh RGB sang Grayscale BT.601 trên stream bất đồng bộ (1 thread/pixel).
__global__ void v2_grayscale_kernel(
    const std::uint8_t* __restrict__ d_rgb,
    std::uint8_t* __restrict__ d_gray,
    int total_pixels
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pixels) {
        return;
    }
    const std::size_t base = static_cast<std::size_t>(idx) * 3u;
    const double r = static_cast<double>(d_rgb[base + 0u]);
    const double g = static_cast<double>(d_rgb[base + 1u]);
    const double b = static_cast<double>(d_rgb[base + 2u]);
    const long long rounded = llround(0.299 * r + 0.587 * g + 0.114 * b);
    d_gray[idx] = v2_prep_clamp_u8(rounded);
}

// [Stage 1 V2] Lọc Gaussian 2D 5x5 trên ảnh xám (biên reflect-101, đọc từ global memory).
__global__ void v2_gaussian_blur_2d_kernel(
    const std::uint8_t* __restrict__ d_gray,
    std::uint8_t* __restrict__ d_out,
    const float* __restrict__ d_kernel25,
    int width,
    int height
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    float sum = 0.0f;
    for (int ky = -kV2GaussianRadius; ky <= kV2GaussianRadius; ++ky) {
        const int py = v2_prep_reflect101(y + ky, height);
        const std::size_t row_offset = static_cast<std::size_t>(py) * static_cast<std::size_t>(width);
        const int k_row = (ky + kV2GaussianRadius) * kV2GaussianKernelSize;
        for (int kx = -kV2GaussianRadius; kx <= kV2GaussianRadius; ++kx) {
            const int px = v2_prep_reflect101(x + kx, width);
            const float w = d_kernel25[k_row + (kx + kV2GaussianRadius)];
            sum += static_cast<float>(d_gray[row_offset + static_cast<std::size_t>(px)]) * w;
        }
    }

    const std::size_t out_idx =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
    d_out[out_idx] = v2_prep_clamp_u8(llroundf(sum));
}

// =========================================================================
// STAGE 2: PHÁT HIỆN GÓC FAST-9, NMS & BITONIC SORT TOP-K
// =========================================================================

__device__ __forceinline__ bool v2_fast_check_continuous_arc(
    const int diffs[16],
    int threshold,
    int consecutive_pixels
) {
    int extended[32];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        extended[i] = diffs[i];
        extended[i + 16] = diffs[i];
    }

    const int scan_len = 16 + consecutive_pixels - 1;

    int count_bright = 0;
    for (int i = 0; i < scan_len; ++i) {
        if (extended[i] > threshold) {
            ++count_bright;
            if (count_bright >= consecutive_pixels) {
                return true;
            }
        } else {
            count_bright = 0;
        }
    }

    int count_dark = 0;
    for (int i = 0; i < scan_len; ++i) {
        if (extended[i] < -threshold) {
            ++count_dark;
            if (count_dark >= consecutive_pixels) {
                return true;
            }
        } else {
            count_dark = 0;
        }
    }

    return false;
}

__device__ __forceinline__ float v2_fast_calculate_corner_score(
    const int diffs[16],
    int threshold,
    int consecutive_pixels
) {
    int extended[32];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        extended[i] = diffs[i];
        extended[i + 16] = diffs[i];
    }

    float max_score = 0.0f;

    for (int start = 0; start < 16; ++start) {
        bool valid = true;
        float current_score = 0.0f;
        for (int k = 0; k < consecutive_pixels; ++k) {
            const int d = extended[start + k];
            if (d <= threshold) {
                valid = false;
                break;
            }
            current_score += static_cast<float>(d - threshold);
        }
        if (valid && current_score > max_score) {
            max_score = current_score;
        }
    }

    for (int start = 0; start < 16; ++start) {
        bool valid = true;
        float current_score = 0.0f;
        for (int k = 0; k < consecutive_pixels; ++k) {
            const int d = extended[start + k];
            if (d >= -threshold) {
                valid = false;
                break;
            }
            current_score += static_cast<float>(-d - threshold);
        }
        if (valid && current_score > max_score) {
            max_score = current_score;
        }
    }

    return max_score;
}

// [Stage 2 V2] Tính điểm góc FAST-9 (kiểm tra nhanh 4 điểm + vòng tròn 16 điểm) trên ảnh đã làm mượt.
__global__ void v2_fast_score_kernel(
    const std::uint8_t* __restrict__ d_gray,
    int width,
    int height,
    int threshold,
    int consecutive_pixels,
    float* __restrict__ d_scores
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const int idx = y * width + x;
    if (x < 3 || x >= width - 3 || y < 3 || y >= height - 3) {
        d_scores[idx] = 0.0f;
        return;
    }

    const int center = static_cast<int>(d_gray[idx]);
    const int d1  = static_cast<int>(d_gray[(y - 3) * width + x]) - center;
    const int d9  = static_cast<int>(d_gray[(y + 3) * width + x]) - center;
    const int d5  = static_cast<int>(d_gray[y * width + (x + 3)]) - center;
    const int d13 = static_cast<int>(d_gray[y * width + (x - 3)]) - center;

    const int count_bright = (d1 > threshold) + (d9 > threshold) + (d5 > threshold) + (d13 > threshold);
    const int count_dark   = (d1 < -threshold) + (d9 < -threshold) + (d5 < -threshold) + (d13 < -threshold);

    if (count_bright < 3 && count_dark < 3) {
        d_scores[idx] = 0.0f;
        return;
    }

    constexpr int kCircleDx[16] = {
        0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1
    };
    constexpr int kCircleDy[16] = {
        -3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3
    };
    int diffs[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int cx = x + kCircleDx[i];
        const int cy = y + kCircleDy[i];
        diffs[i] = static_cast<int>(d_gray[cy * width + cx]) - center;
    }

    if (!v2_fast_check_continuous_arc(diffs, threshold, consecutive_pixels)) {
        d_scores[idx] = 0.0f;
        return;
    }

    d_scores[idx] = v2_fast_calculate_corner_score(diffs, threshold, consecutive_pixels);
}

// [Stage 2 V2] Lọc cực đại địa phương NMS 7x7 và nén các keypoint vượt cực đại bằng atomicAdd.
__global__ void v2_fast_nms_compact_kernel(
    const float* __restrict__ d_scores,
    int width,
    int height,
    bool use_nms,
    int nms_radius,
    int max_capacity,
    DeviceKeypoint* __restrict__ d_keypoints,
    int* __restrict__ d_count
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const float current_score = d_scores[y * width + x];
    if (current_score <= 0.0f) {
        return;
    }

    if (use_nms) {
        const int r = (nms_radius > 0) ? nms_radius : 1;
        const int y_min = (y - r > 0) ? (y - r) : 0;
        const int y_max = (y + r < height - 1) ? (y + r) : (height - 1);
        const int x_min = (x - r > 0) ? (x - r) : 0;
        const int x_max = (x + r < width - 1) ? (x + r) : (width - 1);

        for (int ny = y_min; ny <= y_max; ++ny) {
            const int row_off = ny * width;
            for (int nx = x_min; nx <= x_max; ++nx) {
                if (nx == x && ny == y) {
                    continue;
                }
                const float neighbor_score = d_scores[row_off + nx];
                if (neighbor_score > current_score) {
                    return;
                }
                if (neighbor_score == current_score && neighbor_score > 0.0f) {
                    if (ny < y || (ny == y && nx < x)) {
                        return;
                    }
                }
            }
        }
    }

    const int pos = atomicAdd(d_count, 1);
    if (pos < max_capacity) {
        d_keypoints[pos] = DeviceKeypoint{
            static_cast<float>(x),
            static_cast<float>(y),
            current_score
        };
    }
}

__device__ __forceinline__ bool v2_fast_kp_comes_before(
    const DeviceKeypoint& a,
    const DeviceKeypoint& b
) {
    if (a.response != b.response) {
        return a.response > b.response;
    }
    if (a.y != b.y) {
        return a.y < b.y;
    }
    return a.x < b.x;
}

// [Stage 2 V2] Đệm mảng keypoint lên lũy thừa của 2 bằng phần tử sentinel (score = -1) cho Bitonic Sort.
__global__ void v2_fast_pad_keypoints_kernel(
    DeviceKeypoint* __restrict__ d_keypoints,
    int count,
    int padded_n
) {
    const int idx = count + blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < padded_n) {
        d_keypoints[idx] = DeviceKeypoint{ 0.0f, 0.0f, -1.0f };
    }
}

// [Stage 2 V2] Một bước so sánh-hoán đổi của Parallel Bitonic Sort Top-K (giảm dần score, hòa theo y rồi x).
__global__ void v2_bitonic_sort_step_kernel(
    DeviceKeypoint* __restrict__ d_data,
    int n,
    int j,
    int k
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }

    const int ixj = i ^ j;
    if (ixj > i) {
        const bool ascending = ((i & k) == 0);
        const DeviceKeypoint a = d_data[i];
        const DeviceKeypoint b = d_data[ixj];
        const bool should_swap = ascending
            ? v2_fast_kp_comes_before(b, a)
            : v2_fast_kp_comes_before(a, b);
        if (should_swap) {
            d_data[i] = b;
            d_data[ixj] = a;
        }
    }
}

int v2_fast_next_power_of_two(int n) {
    if (n <= 1) {
        return 1;
    }
    if (n > (1 << 29)) {
        throw std::length_error("V2 Stage 2: keypoint count exceeds Bitonic Sort capacity");
    }
    int p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

// =========================================================================
// STAGE 3: BRIEF-256 + NÉN MẢNG BẢO TOÀN THỨ TỰ TRÊN GPU
// =========================================================================

// [Stage 3 V2] Trích xuất vector mô tả nhị phân BRIEF-256 (1 thread/keypoint) và đánh dấu hợp lệ theo biên patch.
__global__ void v2_brief_describe_kernel(
    const std::uint8_t* __restrict__ d_gray,
    int width,
    int height,
    const DeviceKeypoint* __restrict__ d_keypoints,
    int num_keypoints,
    const DeviceBriefPair* __restrict__ d_pattern,
    int num_tests,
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

    std::uint32_t words[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

    for (int i = 0; i < num_tests; ++i) {
        const DeviceBriefPair pair = d_pattern[i];
        const int p1_x = kx + pair.x1;
        const int p1_y = ky + pair.y1;
        const int p2_x = kx + pair.x2;
        const int p2_y = ky + pair.y2;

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

#pragma unroll
    for (int w = 0; w < 8; ++w) {
        d_descriptors[idx].words[w] = words[w];
    }
    d_valid[idx] = 1;
}

/**
 * @brief [Stage 3 V2] Nén danh sách keypoint + descriptor hợp lệ bảo toàn thứ tự trên GPU (n <= 5000).
 *        Dùng Kogge-Stone inclusive scan theo chunk trong SMEM (1 block, không dùng Thrust/CUB).
 */
__global__ void v2_compact_brief_kernel(
    const DeviceKeypoint* __restrict__ d_kps_in,
    const DeviceDescriptor* __restrict__ d_desc_in,
    const std::uint8_t* __restrict__ d_valid,
    int n,
    DeviceKeypoint* __restrict__ d_kps_out,
    DeviceDescriptor* __restrict__ d_desc_out,
    int* __restrict__ d_out_count
) {
    __shared__ int s_scan[kV2CompactBlockSize];
    const int tid = threadIdx.x;
    int running_offset = 0;

    for (int base = 0; base < n; base += kV2CompactBlockSize) {
        const int idx = base + tid;
        const int flag = (idx < n && d_valid[idx] != 0) ? 1 : 0;
        s_scan[tid] = flag;
        __syncthreads();

        for (int stride = 1; stride < kV2CompactBlockSize; stride <<= 1) {
            const int val = (tid >= stride) ? s_scan[tid - stride] : 0;
            __syncthreads();
            s_scan[tid] += val;
            __syncthreads();
        }

        const int chunk_total = s_scan[kV2CompactBlockSize - 1];
        if (flag != 0) {
            const int dst = running_offset + s_scan[tid] - 1;
            d_kps_out[dst] = d_kps_in[idx];
            d_desc_out[dst] = d_desc_in[idx];
        }
        running_offset += chunk_total;
        __syncthreads();
    }

    if (tid == 0) {
        *d_out_count = running_offset;
    }
}

// =========================================================================
// STAGE 4: SO KHỚP HAMMING VÉT CẠN + NÉN MẢNG BẢO TOÀN THỨ TỰ TRÊN GPU
// =========================================================================

__device__ __forceinline__ int v2_matching_hamming(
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

// [Stage 4 V2] So khớp vét cạn khoảng cách Hamming bằng __popc, tìm 1NN/2NN và lọc theo Lowe's Ratio Test.
__global__ void v2_matching_bruteforce_kernel(
    const DeviceDescriptor* __restrict__ d_a,
    const DeviceDescriptor* __restrict__ d_b,
    int num_a,
    int num_b,
    int max_hamming_distance,
    float ratio_threshold,
    DeviceMatch* __restrict__ d_matches
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_a) {
        return;
    }

    std::uint32_t qa[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        qa[w] = d_a[i].words[w];
    }

    int best_index = 0;
    int best_distance = kV2InfDistance;
    int second_distance = kV2InfDistance;

    for (int j = 0; j < num_b; ++j) {
        const int d = v2_matching_hamming(qa, d_b[j]);
        if (d < best_distance) {
            second_distance = best_distance;
            best_distance = d;
            best_index = j;
        } else if (d < second_distance) {
            second_distance = d;
        }
    }

    bool pass = (best_distance <= max_hamming_distance);
    if (pass && num_b > 1) {
        if (second_distance <= 0) {
            pass = (best_distance == 0);
        } else {
            const float r = static_cast<float>(best_distance) / static_cast<float>(second_distance);
            pass = (r <= ratio_threshold);
        }
    }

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

// [Stage 4 V2] Kiểm tra đối xứng hai chiều (cross-check) khi cấu hình bật cross_check.
__global__ void v2_matching_crosscheck_kernel(
    const DeviceDescriptor* __restrict__ d_a,
    const DeviceDescriptor* __restrict__ d_b,
    int num_a,
    DeviceMatch* __restrict__ d_matches
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_a || d_matches[i].valid == 0) {
        return;
    }

    std::uint32_t qb[8];
    const int j = d_matches[i].index_b;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        qb[w] = d_b[j].words[w];
    }

    int reverse_best_index = 0;
    int reverse_best_distance = kV2InfDistance;
    for (int k = 0; k < num_a; ++k) {
        const int d = v2_matching_hamming(qb, d_a[k]);
        if (d < reverse_best_distance) {
            reverse_best_distance = d;
            reverse_best_index = k;
        }
    }

    if (reverse_best_index != i) {
        d_matches[i].valid = 0;
    }
}

// [Stage 4 V2] Nén danh sách cặp khớp hợp lệ vào mảng liên tục trên VRAM.
__global__ void v2_compact_matches_kernel(
    const DeviceMatch* __restrict__ d_matches_in,
    int num_a,
    int num_b,
    DeviceMatch* __restrict__ d_matches_out,
    int* __restrict__ d_out_count
) {
    __shared__ int s_scan[kV2CompactBlockSize];
    const int tid = threadIdx.x;
    int running_offset = 0;

    for (int base = 0; base < num_a; base += kV2CompactBlockSize) {
        const int idx = base + tid;
        int flag = 0;
        DeviceMatch m{};
        if (idx < num_a) {
            m = d_matches_in[idx];
            if (m.valid != 0 &&
                m.index_a >= 0 && m.index_a < num_a &&
                m.index_b >= 0 && m.index_b < num_b &&
                m.distance >= 0 && m.distance <= 256) {
                flag = 1;
            }
        }
        s_scan[tid] = flag;
        __syncthreads();

        for (int stride = 1; stride < kV2CompactBlockSize; stride <<= 1) {
            const int val = (tid >= stride) ? s_scan[tid - stride] : 0;
            __syncthreads();
            s_scan[tid] += val;
            __syncthreads();
        }

        const int chunk_total = s_scan[kV2CompactBlockSize - 1];
        if (flag != 0) {
            const int dst = running_offset + s_scan[tid] - 1;
            d_matches_out[dst] = m;
        }
        running_offset += chunk_total;
        __syncthreads();
    }

    if (tid == 0) {
        *d_out_count = running_offset;
    }
}

// =========================================================================
// STAGE 5: GOM CẶP TƯƠNG ỨNG TRÊN GPU + RANSAC 4-ĐIỂM NORMALIZED DLT
// =========================================================================

// [Stage 5 V2] Xây dựng mảng cặp tọa độ tương ứng (src B -> dst A) trực tiếp trên GPU từ kết quả Stage 4.
__global__ void v2_build_correspondences_kernel(
    const V2MatchPair* __restrict__ d_pairs,
    int num_corrs,
    const DeviceKeypoint* __restrict__ d_kp_a,
    const DeviceKeypoint* __restrict__ d_kp_b,
    DeviceCorrespondence* __restrict__ d_corrs
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_corrs) {
        return;
    }
    const V2MatchPair pair = d_pairs[idx];
    const DeviceKeypoint ka = d_kp_a[pair.index_a];
    const DeviceKeypoint kb = d_kp_b[pair.index_b];
    d_corrs[idx] = DeviceCorrespondence{ ka.x, ka.y, kb.x, kb.y };
}

__device__ bool v2_ransac_check_collinear(
    float x1, float y1,
    float x2, float y2,
    float x3, float y3
) {
    const double cross = static_cast<double>(x2 - x1) * static_cast<double>(y3 - y1) -
                         static_cast<double>(x3 - x1) * static_cast<double>(y2 - y1);
    return fabs(cross) < 1e-4;
}

__device__ bool v2_ransac_compute_normalization(
    const float xs[4],
    const float ys[4],
    double T[9],
    double inv_T[9]
) {
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (int i = 0; i < 4; ++i) {
        sum_x += xs[i];
        sum_y += ys[i];
    }
    const double mean_x = sum_x * 0.25;
    const double mean_y = sum_y * 0.25;

    double dist_sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        const double dx = static_cast<double>(xs[i]) - mean_x;
        const double dy = static_cast<double>(ys[i]) - mean_y;
        dist_sum += sqrt(dx * dx + dy * dy);
    }
    const double avg_dist = dist_sum * 0.25;
    if (avg_dist < 1e-12) {
        return false;
    }

    const double s = sqrt(2.0) / avg_dist;

    T[0] = s;   T[1] = 0.0; T[2] = -s * mean_x;
    T[3] = 0.0; T[4] = s;   T[5] = -s * mean_y;
    T[6] = 0.0; T[7] = 0.0; T[8] = 1.0;

    inv_T[0] = 1.0 / s; inv_T[1] = 0.0;     inv_T[2] = mean_x;
    inv_T[3] = 0.0;     inv_T[4] = 1.0 / s; inv_T[5] = mean_y;
    inv_T[6] = 0.0;     inv_T[7] = 0.0;     inv_T[8] = 1.0;

    return true;
}

__device__ void v2_ransac_matmul3x3(const double A[9], const double B[9], double C[9]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                           A[r * 3 + 1] * B[1 * 3 + c] +
                           A[r * 3 + 2] * B[2 * 3 + c];
        }
    }
}

// [Stage 5 V2] Giải 1000 giả thuyết RANSAC song song (1 thread/giả thuyết): chuẩn hóa Hartley + khử Gauss 8x8 FP64.
__global__ void v2_ransac_dlt_kernel(
    const DeviceCorrespondence* __restrict__ d_corrs,
    const int* __restrict__ d_samples,
    int max_iterations,
    double* __restrict__ d_H,
    std::uint8_t* __restrict__ d_valid
) {
    const int iter = blockIdx.x * blockDim.x + threadIdx.x;
    if (iter >= max_iterations) {
        return;
    }

    const int base = iter * 4;
    float ax[4];
    float ay[4];
    float bx[4];
    float by[4];
    for (int i = 0; i < 4; ++i) {
        const DeviceCorrespondence c = d_corrs[d_samples[base + i]];
        ax[i] = c.ax;
        ay[i] = c.ay;
        bx[i] = c.bx;
        by[i] = c.by;
    }

    if (v2_ransac_check_collinear(ax[0], ay[0], ax[1], ay[1], ax[2], ay[2]) ||
        v2_ransac_check_collinear(ax[0], ay[0], ax[1], ay[1], ax[3], ay[3]) ||
        v2_ransac_check_collinear(ax[0], ay[0], ax[2], ay[2], ax[3], ay[3]) ||
        v2_ransac_check_collinear(ax[1], ay[1], ax[2], ay[2], ax[3], ay[3]) ||
        v2_ransac_check_collinear(bx[0], by[0], bx[1], by[1], bx[2], by[2]) ||
        v2_ransac_check_collinear(bx[0], by[0], bx[1], by[1], bx[3], by[3]) ||
        v2_ransac_check_collinear(bx[0], by[0], bx[2], by[2], bx[3], by[3]) ||
        v2_ransac_check_collinear(bx[1], by[1], bx[2], by[2], bx[3], by[3])) {
        d_valid[iter] = 0;
        return;
    }

    double T_b[9];
    double inv_T_b[9];
    double T_a[9];
    double inv_T_a[9];
    if (!v2_ransac_compute_normalization(bx, by, T_b, inv_T_b) ||
        !v2_ransac_compute_normalization(ax, ay, T_a, inv_T_a)) {
        d_valid[iter] = 0;
        return;
    }

    double M[8][8];
    double rhs[8];
    for (int i = 0; i < 4; ++i) {
        const double x = T_b[0] * bx[i] + T_b[2];
        const double y = T_b[4] * by[i] + T_b[5];
        const double u = T_a[0] * ax[i] + T_a[2];
        const double v = T_a[4] * ay[i] + T_a[5];

        const int row1 = 2 * i;
        const int row2 = 2 * i + 1;

        M[row1][0] = x;    M[row1][1] = y;    M[row1][2] = 1.0;
        M[row1][3] = 0.0;  M[row1][4] = 0.0;  M[row1][5] = 0.0;
        M[row1][6] = -u * x; M[row1][7] = -u * y;
        rhs[row1] = u;

        M[row2][0] = 0.0;  M[row2][1] = 0.0;  M[row2][2] = 0.0;
        M[row2][3] = x;    M[row2][4] = y;    M[row2][5] = 1.0;
        M[row2][6] = -v * x; M[row2][7] = -v * y;
        rhs[row2] = v;
    }

    for (int col = 0; col < 8; ++col) {
        int max_row = col;
        double max_val = fabs(M[col][col]);
        for (int r = col + 1; r < 8; ++r) {
            const double val = fabs(M[r][col]);
            if (val > max_val) {
                max_val = val;
                max_row = r;
            }
        }

        if (max_val < 1e-12) {
            d_valid[iter] = 0;
            return;
        }

        if (max_row != col) {
            for (int c = 0; c < 8; ++c) {
                const double tmp = M[col][c];
                M[col][c] = M[max_row][c];
                M[max_row][c] = tmp;
            }
            const double tmp_b = rhs[col];
            rhs[col] = rhs[max_row];
            rhs[max_row] = tmp_b;
        }

        for (int r = col + 1; r < 8; ++r) {
            const double factor = M[r][col] / M[col][col];
            rhs[r] -= factor * rhs[col];
            for (int c = col; c < 8; ++c) {
                M[r][c] -= factor * M[col][c];
            }
        }
    }

    double H_norm[9];
    H_norm[8] = 1.0;
    for (int r = 7; r >= 0; --r) {
        double sum = rhs[r];
        for (int c = r + 1; c < 8; ++c) {
            sum -= M[r][c] * H_norm[c];
        }
        H_norm[r] = sum / M[r][r];
        if (!isfinite(H_norm[r])) {
            d_valid[iter] = 0;
            return;
        }
    }

    double tmp[9];
    double H[9];
    v2_ransac_matmul3x3(inv_T_a, H_norm, tmp);
    v2_ransac_matmul3x3(tmp, T_b, H);

    if (fabs(H[8]) > 1e-12) {
        const double s = 1.0 / H[8];
        for (int k = 0; k < 9; ++k) {
            H[k] *= s;
        }
    }

    const int h_base = iter * 9;
    for (int k = 0; k < 9; ++k) {
        d_H[h_base + k] = H[k];
    }
    d_valid[iter] = 1;
}

// [Stage 5 V2] Đánh giá số lượng inlier và tổng sai số tái chiếu cho từng giả thuyết Homography.
__global__ void v2_ransac_eval_kernel(
    const DeviceCorrespondence* __restrict__ d_corrs,
    int num_corrs,
    const double* __restrict__ d_H,
    const std::uint8_t* __restrict__ d_valid,
    int max_iterations,
    double inlier_threshold,
    int* __restrict__ d_counts,
    double* __restrict__ d_avg_err
) {
    const int iter = blockIdx.x * blockDim.x + threadIdx.x;
    if (iter >= max_iterations) {
        return;
    }

    if (d_valid[iter] == 0) {
        d_counts[iter] = 0;
        d_avg_err[iter] = 1e9;
        return;
    }

    const int h_base = iter * 9;
    double h[9];
    for (int k = 0; k < 9; ++k) {
        h[k] = d_H[h_base + k];
    }

    int count = 0;
    double total_err = 0.0;

    for (int i = 0; i < num_corrs; ++i) {
        const DeviceCorrespondence c = d_corrs[i];
        const double wx = h[0] * c.bx + h[1] * c.by + h[2];
        const double wy = h[3] * c.bx + h[4] * c.by + h[5];
        const double w  = h[6] * c.bx + h[7] * c.by + h[8];

        const float proj_x = (fabs(w) < 1e-12) ? 0.0f : static_cast<float>(wx / w);
        const float proj_y = (fabs(w) < 1e-12) ? 0.0f : static_cast<float>(wy / w);

        const double dx = static_cast<double>(c.ax - proj_x);
        const double dy = static_cast<double>(c.ay - proj_y);
        const double err = sqrt(dx * dx + dy * dy);

        if (err <= inlier_threshold) {
            ++count;
            total_err += err;
        }
    }

    d_counts[iter] = count;
    d_avg_err[iter] = (count > 0) ? (total_err / count) : 0.0;
}

} // namespace

// =========================================================================
// CÁC LAUNCHER CÔNG KHAI STAGE 1..5 (V2)
// =========================================================================

// Khởi tạo 1 lần các bảng hằng (kernel Gaussian 5x5 và 256 cặp BRIEF) vào workspace VRAM dùng chung.
void V2_init_cached_tables(
    GpuPipelineWorkspace& ws,
    const BriefConfig& brief_cfg,
    double& out_pattern_ms,
    double& out_transfer_ms
) {
    out_pattern_ms = 0.0;
    out_transfer_ms = 0.0;

    if (!ws.kernel25_ready) {
        const std::vector<float> h_kernel = v2_prep_create_gaussian_kernel_5x5();
        ws.d_kernel25.copyFromHost(h_kernel.data(), h_kernel.size(), out_transfer_ms, ws.streamA);
        ws.kernel25_ready = true;
    }

    const bool pattern_changed =
        !ws.brief_pattern_ready ||
        ws.cached_brief_bits != brief_cfg.descriptor_bits ||
        ws.cached_brief_radius != brief_cfg.patch_radius ||
        ws.cached_brief_seed != brief_cfg.pattern_seed;

    if (pattern_changed) {
        const auto p_start = std::chrono::high_resolution_clock::now();
        const BriefPattern pattern = V0__description_generate_pattern(brief_cfg);
        const auto p_end = std::chrono::high_resolution_clock::now();
        out_pattern_ms = std::chrono::duration<double, std::milli>(p_end - p_start).count();

        std::vector<DeviceBriefPair> h_pattern(pattern.tests.size());
        for (std::size_t i = 0; i < pattern.tests.size(); ++i) {
            const BriefTestPair& pair = pattern.tests[i];
            h_pattern[i] = DeviceBriefPair{
                pair.first.x, pair.first.y,
                pair.second.x, pair.second.y
            };
        }

        ws.d_brief_pattern.copyFromHost(h_pattern.data(), h_pattern.size(), out_transfer_ms, ws.streamA);
        ws.cached_brief_bits = brief_cfg.descriptor_bits;
        ws.cached_brief_radius = brief_cfg.patch_radius;
        ws.cached_brief_seed = brief_cfg.pattern_seed;
        ws.cached_brief_num_tests = static_cast<int>(h_pattern.size());
        ws.brief_pattern_ready = true;
    }
}

// Launcher bất đồng bộ Stage 1 V2 trên stream: Grayscale -> Gaussian Blur 2D 5x5.
void V2_stage1_launch(
    V2BranchWorkspace& br,
    const DeviceBuffer<float>& d_kernel25,
    int width,
    int height,
    cudaStream_t stream,
    V2EventPair& ev_gray,
    V2EventPair& ev_blur
) {
    const int pixel_count = width * height;
    ev_gray.recordStart(stream);
    v2_grayscale_kernel<<<cudaDivUp(pixel_count, kV2GrayBlockSize), kV2GrayBlockSize, 0, stream>>>(
        br.d_rgb.data(),
        br.d_gray.data(),
        pixel_count
    );
    CUDA_CHECK_LAST_KERNEL();
    ev_gray.recordStop(stream);

    const dim3 block(kV2BlurBlockDim, kV2BlurBlockDim);
    const dim3 grid(
        static_cast<unsigned int>(cudaDivUp(width, kV2BlurBlockDim)),
        static_cast<unsigned int>(cudaDivUp(height, kV2BlurBlockDim))
    );
    ev_blur.recordStart(stream);
    v2_gaussian_blur_2d_kernel<<<grid, block, 0, stream>>>(
        br.d_gray.data(),
        br.d_blur.data(),
        d_kernel25.data(),
        width,
        height
    );
    CUDA_CHECK_LAST_KERNEL();
    ev_blur.recordStop(stream);
}

// Launcher bất đồng bộ Stage 2 V2 trên stream: FAST-9 -> NMS compaction -> Bitonic Sort Top-K.
void V2_stage2_detect_launch(
    V2BranchWorkspace& br,
    int width,
    int height,
    const FASTConfig& cfg,
    cudaStream_t stream,
    V2EventPair& ev_score,
    V2EventPair& ev_nms,
    V2EventPair& ev_count_d2h,
    V2SyncEvent& ev_count_ready
) {
    const int consecutive = (cfg.consecutive_pixels > 0) ? cfg.consecutive_pixels : 9;
    if (width < 7 || height < 7 || consecutive > 16) {
        br.h_kp_count.data()[0] = 0;
        ev_count_ready.record(stream);
        return;
    }

    const int total_pixels = width * height;
    const dim3 block2d(kV2FastBlockX, kV2FastBlockY);
    const dim3 grid2d(
        static_cast<unsigned int>(cudaDivUp(width, kV2FastBlockX)),
        static_cast<unsigned int>(cudaDivUp(height, kV2FastBlockY))
    );

    br.d_kp_count.zero(stream);

    ev_score.recordStart(stream);
    v2_fast_score_kernel<<<grid2d, block2d, 0, stream>>>(
        br.d_blur.data(),
        width,
        height,
        cfg.threshold,
        consecutive,
        br.d_scores.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    ev_score.recordStop(stream);

    ev_nms.recordStart(stream);
    v2_fast_nms_compact_kernel<<<grid2d, block2d, 0, stream>>>(
        br.d_scores.data(),
        width,
        height,
        cfg.use_nms,
        cfg.nms_radius,
        total_pixels,
        br.d_keypoints.data(),
        br.d_kp_count.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    ev_nms.recordStop(stream);

    ev_count_d2h.recordStart(stream);
    br.d_kp_count.copyToHostAsync(br.h_kp_count.data(), 1, stream);
    ev_count_d2h.recordStop(stream);
    ev_count_ready.record(stream);
}

int V2_stage2_sort_launch(
    V2BranchWorkspace& br,
    int raw_count,
    int total_pixels,
    const FASTConfig& cfg,
    cudaStream_t stream,
    V2EventPair& ev_topk
) {
    int count = raw_count;
    if (count < 0) {
        count = 0;
    }
    if (count > total_pixels) {
        count = total_pixels;
    }
    if (count == 0) {
        br.active_sorted_kps = br.d_keypoints.data();
        return 0;
    }

    const int padded_n = v2_fast_next_power_of_two(count);
    DeviceKeypoint* sort_ptr = br.d_keypoints.data();
    if (padded_n > total_pixels) {
        br.d_sort_overflow.reserve(static_cast<std::size_t>(padded_n));
        CUDA_CHECK(cudaMemcpyAsync(
            br.d_sort_overflow.data(),
            br.d_keypoints.data(),
            static_cast<std::size_t>(count) * sizeof(DeviceKeypoint),
            cudaMemcpyDeviceToDevice,
            stream
        ));
        sort_ptr = br.d_sort_overflow.data();
    }
    br.active_sorted_kps = sort_ptr;

    ev_topk.recordStart(stream);
    if (padded_n > count) {
        const int pad_count = padded_n - count;
        const int pad_grid = cudaDivUp(pad_count, kV2BitonicBlockSize);
        v2_fast_pad_keypoints_kernel<<<pad_grid, kV2BitonicBlockSize, 0, stream>>>(
            sort_ptr,
            count,
            padded_n
        );
        CUDA_CHECK_LAST_KERNEL();
    }

    const int sort_grid = cudaDivUp(padded_n, kV2BitonicBlockSize);
    for (int k = 2; k <= padded_n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            v2_bitonic_sort_step_kernel<<<sort_grid, kV2BitonicBlockSize, 0, stream>>>(
                sort_ptr,
                padded_n,
                j,
                k
            );
            CUDA_CHECK_LAST_KERNEL();
        }
    }
    ev_topk.recordStop(stream);

    return (cfg.max_keypoints > 0 && count > cfg.max_keypoints) ? cfg.max_keypoints : count;
}

// Launcher bất đồng bộ Stage 3 V2 trên stream: BRIEF-256 -> nén danh sách hợp lệ.
void V2_stage3_launch(
    V2BranchWorkspace& br,
    int width,
    int height,
    int keep_count,
    const DeviceBuffer<DeviceBriefPair>& d_pattern,
    int num_tests,
    const BriefConfig& cfg,
    cudaStream_t stream,
    V2EventPair& ev_desc,
    V2EventPair& ev_valid_d2h,
    V2SyncEvent& ev_s3_done
) {
    if (keep_count <= 0) {
        br.h_valid_desc_count.data()[0] = 0;
        ev_s3_done.record(stream);
        return;
    }

    br.ensureStage3Capacity(keep_count);
    const int grid_size = cudaDivUp(keep_count, kV2BriefBlockSize);
    const bool reject_border = (cfg.border_mode == BriefBorderMode::Reject);

    ev_desc.recordStart(stream);
    v2_brief_describe_kernel<<<grid_size, kV2BriefBlockSize, 0, stream>>>(
        br.d_blur.data(),
        width,
        height,
        br.active_sorted_kps,
        keep_count,
        d_pattern.data(),
        num_tests,
        reject_border,
        br.d_descriptors.data(),
        br.d_valid_desc.data()
    );
    CUDA_CHECK_LAST_KERNEL();

    v2_compact_brief_kernel<<<1, kV2CompactBlockSize, 0, stream>>>(
        br.active_sorted_kps,
        br.d_descriptors.data(),
        br.d_valid_desc.data(),
        keep_count,
        br.d_compact_kp.data(),
        br.d_compact_desc.data(),
        br.d_valid_desc_count.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    ev_desc.recordStop(stream);

    ev_valid_d2h.recordStart(stream);
    br.d_valid_desc_count.copyToHostAsync(br.h_valid_desc_count.data(), 1, stream);
    ev_valid_d2h.recordStop(stream);
    ev_s3_done.record(stream);
}

// Launcher Stage 4 V2 sau Stream Join: Brute-Force Hamming + Ratio Test (+ optional cross-check) + compaction.
void V2_stage4_launch(
    GpuPipelineWorkspace& ws,
    int num_a,
    int num_b,
    const MatchingConfig& cfg,
    cudaStream_t stream,
    V2EventPair& ev_hamming,
    V2EventPair& ev_filter_gpu,
    V2EventPair& ev_d2h,
    V2SyncEvent& ev_matches_ready
) {
    if (num_a <= 0 || num_b <= 0) {
        ws.h_match_count.data()[0] = 0;
        ev_matches_ready.record(stream);
        return;
    }

    ws.ensureStage4Capacity(num_a);
    const int grid_size = cudaDivUp(num_a, kV2MatchBlockSize);

    ev_hamming.recordStart(stream);
    v2_matching_bruteforce_kernel<<<grid_size, kV2MatchBlockSize, 0, stream>>>(
        ws.branchA.d_compact_desc.data(),
        ws.branchB.d_compact_desc.data(),
        num_a,
        num_b,
        cfg.max_hamming_distance,
        cfg.ratio_threshold,
        ws.d_matches.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    ev_hamming.recordStop(stream);

    ev_filter_gpu.recordStart(stream);
    if (cfg.cross_check) {
        v2_matching_crosscheck_kernel<<<grid_size, kV2MatchBlockSize, 0, stream>>>(
            ws.branchA.d_compact_desc.data(),
            ws.branchB.d_compact_desc.data(),
            num_a,
            ws.d_matches.data()
        );
        CUDA_CHECK_LAST_KERNEL();
    }

    v2_compact_matches_kernel<<<1, kV2CompactBlockSize, 0, stream>>>(
        ws.d_matches.data(),
        num_a,
        num_b,
        ws.d_compact_matches.data(),
        ws.d_match_count.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    ev_filter_gpu.recordStop(stream);

    // Gom chung 1 lượt async D2H: 4 byte đếm + buffer matches đã nén (<= 100 KB) -> chỉ cần 1 lần sync thay vì 2
    ev_d2h.recordStart(stream);
    ws.d_match_count.copyToHostAsync(ws.h_match_count.data(), 1, stream);
    ws.d_compact_matches.copyToHostAsync(ws.h_compact_matches.data(), static_cast<std::size_t>(num_a), stream);
    ev_d2h.recordStop(stream);
    ev_matches_ready.record(stream);
}

// Launcher Stage 5 V2: dựng cặp tương ứng -> RANSAC 4-pt Normalized DLT + Eval -> chọn H tốt nhất trên host.
void V2_stage5_launch(
    GpuPipelineWorkspace& ws,
    int num_corrs,
    const HomographyConfig& cfg,
    cudaStream_t stream,
    V2EventPair& ev_h2d,
    V2EventPair& ev_dlt,
    V2EventPair& ev_eval,
    V2EventPair& ev_d2h_meta,
    V2SyncEvent& ev_meta_ready
) {
    const int max_iters = cfg.max_iterations;
    const std::size_t num_corrs_sz = static_cast<std::size_t>(num_corrs);
    const std::size_t max_iters_sz = static_cast<std::size_t>(max_iters);

    ev_h2d.recordStart(stream);
    ws.d_match_pairs.copyFromHostAsync(ws.h_match_pairs.data(), num_corrs_sz, stream);
    ws.d_samples.copyFromHostAsync(ws.h_samples.data(), max_iters_sz * 4u, stream);
    ev_h2d.recordStop(stream);

    ev_dlt.recordStart(stream);
    v2_build_correspondences_kernel<<<cudaDivUp(num_corrs, kV2CompactBlockSize), kV2CompactBlockSize, 0, stream>>>(
        ws.d_match_pairs.data(),
        num_corrs,
        ws.branchA.d_compact_kp.data(),
        ws.branchB.d_compact_kp.data(),
        ws.d_corrs.data()
    );
    CUDA_CHECK_LAST_KERNEL();

    const int grid_size = cudaDivUp(max_iters, kV2RansacBlockSize);
    v2_ransac_dlt_kernel<<<grid_size, kV2RansacBlockSize, 0, stream>>>(
        ws.d_corrs.data(),
        ws.d_samples.data(),
        max_iters,
        ws.d_H.data(),
        ws.d_ransac_valid.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    ev_dlt.recordStop(stream);

    ev_eval.recordStart(stream);
    v2_ransac_eval_kernel<<<grid_size, kV2RansacBlockSize, 0, stream>>>(
        ws.d_corrs.data(),
        num_corrs,
        ws.d_H.data(),
        ws.d_ransac_valid.data(),
        max_iters,
        cfg.inlier_threshold,
        ws.d_ransac_counts.data(),
        ws.d_ransac_avg_err.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    ev_eval.recordStop(stream);

    // Chỉ tải về 13 KB metadata tóm tắt (không tải mảng d_H 72 KB)
    ev_d2h_meta.recordStart(stream);
    ws.d_ransac_valid.copyToHostAsync(ws.h_ransac_valid.data(), max_iters_sz, stream);
    ws.d_ransac_counts.copyToHostAsync(ws.h_ransac_counts.data(), max_iters_sz, stream);
    ws.d_ransac_avg_err.copyToHostAsync(ws.h_ransac_avg_err.data(), max_iters_sz, stream);
    ev_d2h_meta.recordStop(stream);
    ev_meta_ready.record(stream);
}
