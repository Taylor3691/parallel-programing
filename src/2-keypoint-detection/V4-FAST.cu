/**
 * @file V4-FAST.cu
 * @brief Triển khai Stage 2 V4 (Tối ưu thuật toán & Shared Memory):
 *        - Kernel tính điểm FAST-9 dùng Shared-Memory Tile 22x22 (kèm halo 3 px)
 *        - Lọc cực đại địa phương NMS 7x7 & nén danh sách bằng atomicAdd
 *        - Sắp xếp Top-K bằng 1-Bit GPU Radix Sort (Counting Sort 0/1 + mảng noOneBefore
 *          tính qua Brent-Kung Parallel Scan 512 phần tử, an toàn 2 streams, không dùng Thrust/CUB,
 *          khớp bit-exact 100% với V0–V3).
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-06
 */

#include "V4-device-stages.hpp"
#include "cuda_common.cuh"

#include <algorithm>
#include <cstdint>

namespace {

constexpr int kV4FastBlockX = 16;
constexpr int kV4FastBlockY = 16;
constexpr int kV4FastRadius = 3;
constexpr int kV4FastTileW = kV4FastBlockX + 2 * kV4FastRadius; // 22
constexpr int kV4FastTileH = kV4FastBlockY + 2 * kV4FastRadius; // 22

constexpr int kV4RadixBlockSize = 256;
constexpr int kV4RadixElemsPerBlock = kV4RadixBlockSize * 2; // 512

// Kiểm tra tồn tại cung liên tiếp >= consecutive_pixels điểm sáng hơn hoặc tối hơn tâm trên vòng tròn 16 điểm.
__device__ __forceinline__ bool v4_fast_check_continuous_arc(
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

// Tính điểm góc FAST (corner score) bằng tổng độ lệch tuyệt đối so với tâm của các điểm vượt ngưỡng.
__device__ __forceinline__ float v4_fast_calculate_corner_score(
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

// Kernel tính điểm FAST-9 dùng Shared Memory tile 22x22 (block 16x16 + halo 3 px) đọc qua __ldg(),
// áp dụng kiểm tra nhanh 4 điểm trước khi xét đủ vòng tròn 16 điểm.
__global__ void v4_fast_score_smem_kernel(
    const std::uint8_t* __restrict__ d_gray,
    int width,
    int height,
    int threshold,
    int consecutive_pixels,
    float* __restrict__ d_scores
) {
    __shared__ std::uint8_t s_tile[kV4FastTileH][kV4FastTileW];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kV4FastBlockX + tx;
    const int tile_x0 = blockIdx.x * kV4FastBlockX - kV4FastRadius;
    const int tile_y0 = blockIdx.y * kV4FastBlockY - kV4FastRadius;

    // Nạp coalesced tile 22x22 vào SMEM (block 16x16 + halo 3 px ở cả 4 cạnh)
    for (int i = tid; i < kV4FastTileH * kV4FastTileW; i += kV4FastBlockX * kV4FastBlockY) {
        const int sy = i / kV4FastTileW;
        const int sx = i - sy * kV4FastTileW;
        const int gx = tile_x0 + sx;
        const int gy = tile_y0 + sy;
        const int cx = (gx < 0) ? 0 : ((gx >= width) ? (width - 1) : gx);
        const int cy = (gy < 0) ? 0 : ((gy >= height) ? (height - 1) : gy);
        s_tile[sy][sx] = __ldg(&d_gray[cy * width + cx]);
    }
    __syncthreads();

    const int x = blockIdx.x * kV4FastBlockX + tx;
    const int y = blockIdx.y * kV4FastBlockY + ty;
    if (x >= width || y >= height) {
        return;
    }

    const int idx = y * width + x;
    if (x < 3 || x >= width - 3 || y < 3 || y >= height - 3) {
        d_scores[idx] = 0.0f;
        return;
    }

    const int sx = tx + kV4FastRadius;
    const int sy = ty + kV4FastRadius;
    const int center = static_cast<int>(s_tile[sy][sx]);

    const int d1  = static_cast<int>(s_tile[sy - 3][sx]) - center;
    const int d9  = static_cast<int>(s_tile[sy + 3][sx]) - center;
    const int d5  = static_cast<int>(s_tile[sy][sx + 3]) - center;
    const int d13 = static_cast<int>(s_tile[sy][sx - 3]) - center;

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
        diffs[i] = static_cast<int>(s_tile[sy + kCircleDy[i]][sx + kCircleDx[i]]) - center;
    }

    if (!v4_fast_check_continuous_arc(diffs, threshold, consecutive_pixels)) {
        d_scores[idx] = 0.0f;
        return;
    }

    d_scores[idx] = v4_fast_calculate_corner_score(diffs, threshold, consecutive_pixels);
}

// Kernel lọc cực đại địa phương NMS 7x7 và nén các keypoint vượt cực đại vào mảng phẳng bằng atomicAdd.
__global__ void v4_fast_nms_compact_kernel(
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

// =========================================================================
// KERNEL 1-BIT RADIX SORT (Counting Sort bit 0/1 + Brent-Kung Scan)
// Luồng xử lý:
//   1. Pack (score, y, x) -> uint64_t (đảo score để sort giảm dần, giữ thứ tự y->x)
//   2. Tách từng bit + Brent-Kung scan trong từng block 512 phần tử -> local noOneBefore & block_sums
//   3. Scan mảng block_sums (1-2 tầng, an toàn khi chạy 2 CUDA streams song song)
//   4. Scatter bit 0 về đầu (i - noOneBefore), bit 1 về sau (nZeros + noOneBefore)
//   5. Unpack Top-K uint64_t -> DeviceKeypoint
// =========================================================================

// Đóng gói khóa 64-bit: (inv_score << (x_bits + y_bits)) | (y << x_bits) | x để sắp giảm dần theo score, hòa theo (y, x).
__global__ void v4_radix_pack_keys_kernel(
    const DeviceKeypoint* __restrict__ d_keypoints,
    std::uint64_t* __restrict__ d_keys,
    int n,
    int x_bits,
    int y_bits,
    std::uint32_t max_score_val
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const DeviceKeypoint kp = d_keypoints[i];
    long long s = llroundf(kp.response);
    if (s < 0) {
        s = 0;
    } else if (s > static_cast<long long>(max_score_val)) {
        s = static_cast<long long>(max_score_val);
    }
    // Dùng (max_score_val - s) để Radix Sort tăng dần cho ra score giảm dần
    const std::uint64_t inv_score = static_cast<std::uint64_t>(max_score_val - static_cast<std::uint32_t>(s));
    const std::uint64_t y = static_cast<std::uint64_t>(llroundf(kp.y));
    const std::uint64_t x = static_cast<std::uint64_t>(llroundf(kp.x));
    d_keys[i] = (inv_score << (x_bits + y_bits)) | (y << x_bits) | x;
}

/**
 * @brief Brent-Kung work-efficient inclusive scan trên shared memory 512 phần tử (giống HW4.cu).
 *        Sau khi chạy xong, s_data[i] chứa tổng tiền tố bao gồm cả phần tử i,
 *        và out_block_sum chứa tổng của cả block 512 phần tử.
 */
// Thuật toán Brent-Kung Work-Efficient Inclusive Scan trong Shared Memory cho 512 phần tử (2 phần tử/thread).
__device__ __forceinline__ void v4_brent_kung_inclusive_scan_512(
    int* s_data,
    int tid,
    int& out_block_sum
) {
    // Pha 1 (Reduction / Up-sweep): gom tổng theo cây nhị phân
    for (int stride = 1; stride < kV4RadixElemsPerBlock; stride *= 2) {
        const int s_idx = (tid + 1) * 2 * stride - 1;
        if (s_idx < kV4RadixElemsPerBlock) {
            s_data[s_idx] += s_data[s_idx - stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_block_sum = s_data[kV4RadixElemsPerBlock - 1];
    }

    // Pha 2 (Post-reduction / Down-sweep): phân phối tổng tiền tố xuống các phần tử còn lại
    for (int stride = kV4RadixBlockSize / 2; stride > 0; stride /= 2) {
        const int s_idx = (tid + 1) * 2 * stride - 1 + stride;
        if (s_idx < kV4RadixElemsPerBlock) {
            s_data[s_idx] += s_data[s_idx - stride];
        }
        __syncthreads();
    }
}

/**
 * @brief Tách bit `bit` của mỗi khóa 64-bit và chạy Brent-Kung scan trong từng block 512 phần tử
 *        để tính local `noOneBefore[i]` và tổng số bit 1 của block `d_block_sums[blockIdx.x]`.
 */
// Quét tiền tố (exclusive scan) số bit 1 trong từng block 512 phần tử để tính noOneBefore cục bộ và xuất tổng block.
__global__ void v4_radix_bit_scan_block_kernel(
    const std::uint64_t* __restrict__ d_keys,
    int* __restrict__ d_noOneBefore,
    int* __restrict__ d_block_sums,
    int n,
    int bit
) {
    __shared__ int s_data[kV4RadixElemsPerBlock];
    __shared__ int s_block_sum;

    const int tid = threadIdx.x;
    const int i1 = blockIdx.x * kV4RadixElemsPerBlock + tid;
    const int i2 = i1 + kV4RadixBlockSize;

    // Nạp coalesced: mỗi thread nạp 2 phần tử cách nhau kV4RadixBlockSize (256)
    s_data[tid] = (i1 < n) ? static_cast<int>((d_keys[i1] >> bit) & 1ULL) : 0;
    s_data[tid + kV4RadixBlockSize] = (i2 < n) ? static_cast<int>((d_keys[i2] >> bit) & 1ULL) : 0;
    __syncthreads();

    v4_brent_kung_inclusive_scan_512(s_data, tid, s_block_sum);

    if (tid == 0) {
        d_block_sums[blockIdx.x] = s_block_sum;
    }
    // Đổi từ inclusive scan sang exclusive scan (giống HW4.cu)
    if (i1 < n) {
        d_noOneBefore[i1] = (tid == 0) ? 0 : s_data[tid - 1];
    }
    if (i2 < n) {
        d_noOneBefore[i2] = s_data[tid + kV4RadixBlockSize - 1];
    }
}

/**
 * @brief Brent-Kung exclusive scan tại chỗ trên mảng tổng các block (`d_block_sums` / `d_super_sums`).
 *        Thay cho spin-wait global trong HW4.cu để chạy an toàn trên 2 CUDA streams đồng thời.
 */
// Quét tiền tố mảng tổng block (d_block_sums) để thu offset toàn cục cho từng block và tổng số bit 1.
__global__ void v4_radix_scan_sums_kernel(
    int* __restrict__ d_sums,
    int* __restrict__ d_next_sums,
    int count
) {
    __shared__ int s_data[kV4RadixElemsPerBlock];
    __shared__ int s_block_sum;

    const int tid = threadIdx.x;
    const int i1 = blockIdx.x * kV4RadixElemsPerBlock + tid;
    const int i2 = i1 + kV4RadixBlockSize;

    s_data[tid] = (i1 < count) ? d_sums[i1] : 0;
    s_data[tid + kV4RadixBlockSize] = (i2 < count) ? d_sums[i2] : 0;
    __syncthreads();

    v4_brent_kung_inclusive_scan_512(s_data, tid, s_block_sum);

    if (tid == 0 && d_next_sums != nullptr) {
        d_next_sums[blockIdx.x] = s_block_sum;
    }
    if (i1 < count) {
        d_sums[i1] = (tid == 0) ? 0 : s_data[tid - 1];
    }
    if (i2 < count) {
        d_sums[i2] = s_data[tid + kV4RadixBlockSize - 1];
    }
}

// Cộng offset tầng super-block vào mảng d_block_sums khi số lượng block vượt quá 512.
__global__ void v4_radix_add_super_offsets_kernel(
    int* __restrict__ d_block_sums,
    const int* __restrict__ d_super_sums,
    int num_blocks
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_blocks) {
        d_block_sums[i] += d_super_sums[i / kV4RadixElemsPerBlock];
    }
}

/**
 * @brief Bước phân tán (scatter) 1-bit Counting Sort:
 *        noOneBefore(i) = local_noOneBefore(i) + block_offset
 *        nZerosTotal    = n - totalOnes
 *        nZerosBefore   = i - noOneBefore
 *        dst            = (bit == 0) ? nZerosBefore : (nZerosTotal + noOneBefore)
 */
__global__ void v4_radix_scatter_bit_kernel(
    const std::uint64_t* __restrict__ d_keys_in,
    std::uint64_t* __restrict__ d_keys_out,
    const int* __restrict__ d_noOneBefore,
    const int* __restrict__ d_block_sums,
    const int* __restrict__ d_total_ones,
    int n,
    int bit,
    bool multi_block
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }

    const std::uint64_t key = d_keys_in[i];
    const int total_ones = multi_block ? d_total_ones[0] : d_block_sums[0];
    const int block_offset = multi_block ? d_block_sums[i / kV4RadixElemsPerBlock] : 0;
    const int no_one_before = d_noOneBefore[i] + block_offset;
    const int n_zeros_total = n - total_ones;
    const int n_zeros_before = i - no_one_before;

    const int bit_val = static_cast<int>((key >> bit) & 1ULL);
    const int dst = (bit_val == 0) ? n_zeros_before : (n_zeros_total + no_one_before);
    d_keys_out[dst] = key;
}

// Giải nén Top-K khóa 64-bit đã sắp xếp trở lại mảng DeviceKeypoint đầu ra.
__global__ void v4_radix_unpack_keypoints_kernel(
    const std::uint64_t* __restrict__ d_keys,
    DeviceKeypoint* __restrict__ d_keypoints,
    int keep_count,
    int x_bits,
    int y_bits,
    std::uint32_t max_score_val
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= keep_count) {
        return;
    }

    const std::uint64_t key = d_keys[i];
    const std::uint64_t x_mask = (1ULL << x_bits) - 1ULL;
    const std::uint64_t y_mask = (1ULL << y_bits) - 1ULL;

    const std::uint32_t x = static_cast<std::uint32_t>(key & x_mask);
    const std::uint32_t y = static_cast<std::uint32_t>((key >> x_bits) & y_mask);
    const std::uint32_t inv_score = static_cast<std::uint32_t>(key >> (x_bits + y_bits));
    const float score = static_cast<float>(max_score_val - inv_score);

    d_keypoints[i] = DeviceKeypoint{
        static_cast<float>(x),
        static_cast<float>(y),
        score
    };
}

int v4_bit_width(int max_val) {
    int bits = 1;
    int cap = 2;
    while (cap <= max_val) {
        cap <<= 1;
        ++bits;
    }
    return bits;
}

} // namespace

// Launcher Stage 2 V4 bất đồng bộ trên stream: FAST-9 SMEM -> NMS compaction -> 1-Bit Scan Radix Sort -> Top-K unpack.
void V4_stage2_detect_launch(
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
    const int total_pixels = width * height;
    const dim3 block(kV4FastBlockX, kV4FastBlockY);
    const dim3 grid(
        (width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y
    );

    CUDA_CHECK(cudaMemsetAsync(br.d_kp_count.data(), 0, sizeof(int), stream));

    ev_score.recordStart(stream);
    v4_fast_score_smem_kernel<<<grid, block, 0, stream>>>(
        br.d_blur.data(),
        width,
        height,
        cfg.threshold,
        cfg.consecutive_pixels,
        br.d_scores.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    ev_score.recordStop(stream);

    ev_nms.recordStart(stream);
    v4_fast_nms_compact_kernel<<<grid, block, 0, stream>>>(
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

int V4_stage2_sort_launch(
    V2BranchWorkspace& br,
    int raw_count,
    int width,
    int height,
    int total_pixels,
    const FASTConfig& cfg,
    cudaStream_t stream,
    V2EventPair& ev_topk
) {
    const int count = std::min(std::max(0, raw_count), total_pixels);
    if (count <= 0) {
        br.active_sorted_kps = br.d_keypoints.data();
        return 0;
    }

    int keep_count = count;
    if (cfg.max_keypoints >= 0 && cfg.max_keypoints < keep_count) {
        keep_count = cfg.max_keypoints;
    }

    if (count == 1) {
        br.active_sorted_kps = br.d_keypoints.data();
        return keep_count;
    }

    br.ensureV4RadixCapacity(count, kV4RadixElemsPerBlock);

    const int x_bits = v4_bit_width(std::max(1, width - 1));
    const int y_bits = v4_bit_width(std::max(1, height - 1));
    const int max_possible_score = std::max(1, cfg.consecutive_pixels) * 255;
    const int score_bits = v4_bit_width(max_possible_score);
    const std::uint32_t max_score_val = (1u << score_bits) - 1u;
    const int total_bits = x_bits + y_bits + score_bits;

    const int num_blocks = (count + kV4RadixElemsPerBlock - 1) / kV4RadixElemsPerBlock;
    const bool multi_block = (num_blocks > 1);
    const int linear_threads = 256;
    const int linear_blocks = (count + linear_threads - 1) / linear_threads;

    std::uint64_t* d_in = br.d_radix_keys_in.data();
    std::uint64_t* d_out = br.d_radix_keys_out.data();

    ev_topk.recordStart(stream);

    v4_radix_pack_keys_kernel<<<linear_blocks, linear_threads, 0, stream>>>(
        br.d_keypoints.data(),
        d_in,
        count,
        x_bits,
        y_bits,
        max_score_val
    );
    CUDA_CHECK_LAST_KERNEL();

    for (int bit = 0; bit < total_bits; ++bit) {
        v4_radix_bit_scan_block_kernel<<<num_blocks, kV4RadixBlockSize, 0, stream>>>(
            d_in,
            br.d_noOneBefore.data(),
            br.d_radix_block_sums.data(),
            count,
            bit
        );
        CUDA_CHECK_LAST_KERNEL();

        if (multi_block) {
            if (num_blocks <= kV4RadixElemsPerBlock) {
                v4_radix_scan_sums_kernel<<<1, kV4RadixBlockSize, 0, stream>>>(
                    br.d_radix_block_sums.data(),
                    br.d_radix_total_ones.data(),
                    num_blocks
                );
                CUDA_CHECK_LAST_KERNEL();
            } else {
                const int num_super = (num_blocks + kV4RadixElemsPerBlock - 1) / kV4RadixElemsPerBlock;
                v4_radix_scan_sums_kernel<<<num_super, kV4RadixBlockSize, 0, stream>>>(
                    br.d_radix_block_sums.data(),
                    br.d_radix_super_sums.data(),
                    num_blocks
                );
                CUDA_CHECK_LAST_KERNEL();

                v4_radix_scan_sums_kernel<<<1, kV4RadixBlockSize, 0, stream>>>(
                    br.d_radix_super_sums.data(),
                    br.d_radix_total_ones.data(),
                    num_super
                );
                CUDA_CHECK_LAST_KERNEL();

                const int offset_blocks = (num_blocks + linear_threads - 1) / linear_threads;
                v4_radix_add_super_offsets_kernel<<<offset_blocks, linear_threads, 0, stream>>>(
                    br.d_radix_block_sums.data(),
                    br.d_radix_super_sums.data(),
                    num_blocks
                );
                CUDA_CHECK_LAST_KERNEL();
            }
        }

        v4_radix_scatter_bit_kernel<<<linear_blocks, linear_threads, 0, stream>>>(
            d_in,
            d_out,
            br.d_noOneBefore.data(),
            br.d_radix_block_sums.data(),
            br.d_radix_total_ones.data(),
            count,
            bit,
            multi_block
        );
        CUDA_CHECK_LAST_KERNEL();

        std::swap(d_in, d_out);
    }

    if (keep_count > 0) {
        const int unpack_blocks = (keep_count + linear_threads - 1) / linear_threads;
        v4_radix_unpack_keypoints_kernel<<<unpack_blocks, linear_threads, 0, stream>>>(
            d_in,
            br.d_keypoints.data(),
            keep_count,
            x_bits,
            y_bits,
            max_score_val
        );
        CUDA_CHECK_LAST_KERNEL();
    }

    ev_topk.recordStop(stream);

    br.active_sorted_kps = br.d_keypoints.data();
    return keep_count;
}
