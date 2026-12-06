/**
 * @file V3-matching.cu
 * @brief Triển khai Stage 4 V3 (Tối ưu CUDA): so khớp Hamming dùng Shared-Memory Tiling (tile B 256 descriptor),
 *        nạp vector uint4 và tính khoảng cách bằng 4 lệnh 64-bit __popcll (khớp bit-exact 100% với V1/V2).
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-12-04
 */

#include "V3-device-stages.hpp"
#include "V3-stage-tests.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

constexpr int kV3MatchBlock = 256;     // số thread mỗi block (1 thread = 1 descriptor truy vấn)
constexpr int kV3MatchTileB = 256;     // số descriptor nạp vào SMEM mỗi tile
constexpr int kV3InfDistance = 999999; // giá trị khởi tạo "vô cực" giống V0/V1/V2

// Mỗi thread nạp đúng 1 descriptor của tile, nên kích thước tile phải bằng kích thước block.
static_assert(kV3MatchTileB == kV3MatchBlock, "tile loading assumes one descriptor per thread");

// Mỗi descriptor gồm 8 x uint32 = 32 byte. Bộ nạp tile đọc theo dạng 2 x uint4 (mỗi cái 16 byte),
// nên struct bắt buộc phải có đúng kích thước này và không có padding.
static_assert(sizeof(DeviceDescriptor) == 32, "DeviceDescriptor must be exactly 32 bytes (2 x uint4)");

/**
 * @brief Gộp hai từ descriptor 32-bit liên tiếp thành một từ 64-bit (từ thấp đứng trước).
 *
 * Dùng cho CẢ truy vấn (đọc từ global memory) lẫn tile (đọc từ SMEM) nên phép XOR luôn so khớp
 * đúng cặp bit tương ứng. Khoảng cách Hamming chỉ là tổng số bit khác nhau, nên 4 x __popcll
 * cho kết quả bit-exact với 8 x __popc.
 */
__device__ __forceinline__ std::uint64_t v3_pack_words(std::uint32_t lo, std::uint32_t hi) {
    return (static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo);
}

/// @brief Đóng gói descriptor đọc từ global memory (words[0..7]) thành 4 x uint64.
__device__ __forceinline__ void v3_pack_descriptor(const DeviceDescriptor& d, std::uint64_t (&q)[4]) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        q[w] = v3_pack_words(d.words[2 * w], d.words[2 * w + 1]);
    }
}

/// @brief Đóng gói descriptor lưu trong SMEM dạng 2 x uint4 thành 4 x uint64 (giữ đúng thứ tự từ).
__device__ __forceinline__ void v3_pack_tile_entry(const uint4 (&s)[2], std::uint64_t (&c)[4]) {
    c[0] = v3_pack_words(s[0].x, s[0].y);
    c[1] = v3_pack_words(s[0].z, s[0].w);
    c[2] = v3_pack_words(s[1].x, s[1].y);
    c[3] = v3_pack_words(s[1].z, s[1].w);
}

/// @brief Khoảng cách Hamming giữa hai descriptor 256-bit đã đóng gói: 4 x (XOR + __popcll).
__device__ __forceinline__ int v3_hamming(const std::uint64_t (&q)[4], const std::uint64_t (&c)[4]) {
    int d = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        d += __popcll(q[w] ^ c[w]);
    }
    return d;
}

/**
 * @brief Nạp một descriptor của tile hiện tại từ global memory vào SMEM (1 thread = 1 phần tử).
 *
 * Lý do ép kiểu uint4 an toàn: (1) cudaMalloc căn lề tối thiểu 256 byte và sizeof(DeviceDescriptor) == 32
 * (đã static_assert ở trên), nên mọi descriptor đều bắt đầu tại biên 16 byte; (2) mỗi descriptor có kích thước
 * đúng bằng 2 x uint4 nên không đọc tràn biên. Hai lệnh đọc 16 byte thay thế cho tám lệnh đọc 4 byte.
 */
__device__ __forceinline__ void v3_load_tile_entry(
    const DeviceDescriptor* __restrict__ d_src,
    int index,
    uint4 (&s)[2]
) {
    const uint4* src = reinterpret_cast<const uint4*>(d_src + index);
    s[0] = src[0];
    s[1] = src[1];
}

/**
 * @brief Kernel so khớp vét cạn dùng SMEM tiling (1 thread cho mỗi descriptor truy vấn của A).
 *
 * Lợi ích của tiling: ở V2 mỗi thread tự đọc toàn bộ B từ global memory nên mỗi warp phải đọc lại
 * cả tập B (8 lệnh 4 byte mỗi ứng viên, broadcast trong warp), tức B bị yêu cầu 8 lần trên mỗi block 256 thread.
 * Ở đây 256 thread phối hợp nạp: mỗi thread nạp MỘT ứng viên của tile (2 lệnh uint4 16 byte) vào SMEM,
 * rồi cả 256 thread cùng quét tile từ SMEM. Mọi thread đọc cùng phần tử k tại cùng thời điểm nên SMEM
 * phục vụ bằng một lần broadcast (không bank conflict), giảm lưu lượng global memory xuống còn một lượt đọc coalesced qua B.
 *
 * Lý do KHÔNG return sớm: mọi thread chưa thoát trong block đều phải đi qua __syncthreads().
 * Block cuối có các thread với i >= num_a; return sớm trước barrier sẽ gây undefined behaviour
 * (có thể treo hoặc làm sai đồng bộ tile). Vì vậy thread ngoài biên vẫn tham gia nạp tile và qua cả hai barrier;
 * chỉ vòng lặp tính khoảng cách và bước ghi kết quả cuối cùng được bảo vệ bởi cờ `active`.
 *
 * Duyệt ứng viên theo chiều tăng của j với phép so sánh '<' chặt nên chỉ số nhỏ hơn thắng khi hòa, khớp V0/V1/V2.
 */
__global__ void v3_matching_tiled_kernel(
    const DeviceDescriptor* __restrict__ d_a,
    const DeviceDescriptor* __restrict__ d_b,
    int num_a,
    int num_b,
    int max_hamming_distance,
    float ratio_threshold,
    DeviceMatch* __restrict__ d_matches
) {
    __shared__ uint4 s_descB[kV3MatchTileB][2]; // 256 x 32 B = 8 KB

    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tid;
    const bool active = (i < num_a);

    // Giữ descriptor truy vấn A[i] trong thanh ghi (4 x uint64) suốt vòng quét.
    std::uint64_t qa[4] = {0u, 0u, 0u, 0u};
    if (active) {
        v3_pack_descriptor(d_a[i], qa);
    }

    int best_index = 0;
    int best_distance = kV3InfDistance;
    int second_distance = kV3InfDistance;

    for (int tile_start = 0; tile_start < num_b; tile_start += kV3MatchTileB) {
        const int tile_count = min(kV3MatchTileB, num_b - tile_start);

        // Nạp phối hợp: thread tid nạp ứng viên tile_start + tid (nếu tồn tại).
        if (tid < tile_count) {
            v3_load_tile_entry(d_b, tile_start + tid, s_descB[tid]);
        }
        __syncthreads(); // Đảm bảo nạp xong toàn bộ tile trước khi bất kỳ thread nào đọc

        if (active) {
            for (int k = 0; k < tile_count; ++k) {
                std::uint64_t qb[4];
                v3_pack_tile_entry(s_descB[k], qb);
                const int d = v3_hamming(qa, qb);
                const int j = tile_start + k;
                // Quy tắc cập nhật giống V0/V1/V2 (dùng '<' chặt, j tăng dần).
                if (d < best_distance) {
                    second_distance = best_distance;
                    best_distance = d;
                    best_index = j;
                } else if (d < second_distance) {
                    second_distance = d;
                }
            }
        }
        __syncthreads(); // Đảm bảo mọi thread đã đọc xong trước khi tile kế tiếp ghi đè SMEM
    }

    if (!active) {
        return; // An toàn ở đây: không còn barrier nào phía sau
    }

    // Ngưỡng khoảng cách tuyệt đối + Lowe's Ratio Test (giữ nguyên logic V2).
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

/**
 * @brief Kiểm tra láng giềng gần nhất hai chiều dùng SMEM tiling (1 thread cho mỗi descriptor của A).
 *
 * Với mỗi cặp khớp còn hợp lệ (i -> j), thread tìm láng giềng gần nhất của B[j] trong toàn bộ tập A
 * (các tile lúc này lấy từ A). Áp dụng cùng quy tắc barrier như kernel chính: mọi thread (kể cả không
 * hợp lệ hoặc ngoài biên) đều tham gia nạp tile và đi qua barrier; chỉ phần tính toán và ghi kết quả
 * mới có điều kiện. Chỉ số nhỏ nhất đầu tiên thắng khi hòa (dùng '<' chặt, k tăng dần).
 */
__global__ void v3_matching_crosscheck_kernel(
    const DeviceDescriptor* __restrict__ d_a,
    const DeviceDescriptor* __restrict__ d_b,
    int num_a,
    DeviceMatch* d_matches
) {
    __shared__ uint4 s_descA[kV3MatchTileB][2];

    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tid;

    // Chỉ những thread sở hữu cặp khớp còn hợp lệ mới cần tính toán (xác định một lần trước vòng lặp).
    const bool active = (i < num_a) && (d_matches[i].valid != 0);

    // Nếu cả block không có gì để kiểm tra -> bỏ qua vòng lặp tile. __syncthreads_or trả về cùng
    // giá trị cho mọi thread nên cả block thoát đồng bộ, không bỏ sót barrier.
    if (__syncthreads_or(active) == 0) {
        return;
    }

    std::uint64_t qb_query[4] = {0u, 0u, 0u, 0u};
    if (active) {
        v3_pack_descriptor(d_b[d_matches[i].index_b], qb_query);
    }

    int reverse_best_index = 0;
    int reverse_best_distance = kV3InfDistance;

    for (int tile_start = 0; tile_start < num_a; tile_start += kV3MatchTileB) {
        const int tile_count = min(kV3MatchTileB, num_a - tile_start);

        if (tid < tile_count) {
            v3_load_tile_entry(d_a, tile_start + tid, s_descA[tid]);
        }
        __syncthreads();

        if (active) {
            for (int k = 0; k < tile_count; ++k) {
                std::uint64_t qa_cand[4];
                v3_pack_tile_entry(s_descA[k], qa_cand);
                const int d = v3_hamming(qb_query, qa_cand);
                if (d < reverse_best_distance) {
                    reverse_best_distance = d;
                    reverse_best_index = tile_start + k;
                }
            }
        }
        __syncthreads();
    }

    if (active && reverse_best_index != i) {
        d_matches[i].valid = 0;
    }
}

/**
 * @brief Nén các cặp khớp hợp lệ có bảo toàn thứ tự (1 block, inclusive scan theo từng chunk).
 *
 * Giữ nguyên từ V2: không phải điểm nghẽn nên giữ đơn giản. Thứ tự đầu ra theo index_a.
 */
__global__ void v3_compact_matches_kernel(
    const DeviceMatch* __restrict__ d_matches_in,
    int num_a,
    int num_b,
    DeviceMatch* __restrict__ d_matches_out,
    int* __restrict__ d_out_count
) {
    __shared__ int s_scan[kV3MatchBlock];
    const int tid = threadIdx.x;
    int running_offset = 0;

    for (int base = 0; base < num_a; base += kV3MatchBlock) {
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

        for (int stride = 1; stride < kV3MatchBlock; stride <<= 1) {
            const int val = (tid >= stride) ? s_scan[tid - stride] : 0;
            __syncthreads();
            s_scan[tid] += val;
            __syncthreads();
        }

        const int chunk_total = s_scan[kV3MatchBlock - 1];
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

static_assert(BriefDescriptor::kWordCount == 8,
              "DeviceDescriptor::words and the V3 kernels hardcode 8 words (256 bits)");

/// @brief Chuyển đổi BRIEF descriptor sang bố cục phẳng DeviceDescriptor (giống V1).
std::vector<DeviceDescriptor> v3_matching_to_device_descriptors(const std::vector<DescribedKeypoint>& src) {
    std::vector<DeviceDescriptor> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        for (std::size_t w = 0; w < BriefDescriptor::kWordCount; ++w) {
            out[i].words[w] = src[i].descriptor.words[w];
        }
    }
    return out;
}

/// @brief Trải phẳng cả hai tập descriptor và nạp bất đồng bộ lên workspace qua streamA (bên gọi giữ h_a / h_b đến khi sync).
void v3_matching_upload(GpuPipelineWorkspace& ws, const Stage4Input& input,
                        std::vector<DeviceDescriptor>& h_a, std::vector<DeviceDescriptor>& h_b) {
    h_a = v3_matching_to_device_descriptors(input.descriptors_a);
    h_b = v3_matching_to_device_descriptors(input.descriptors_b);
    ws.branchA.d_compact_desc.copyFromHostAsync(h_a.data(), h_a.size(), ws.streamA);
    ws.branchB.d_compact_desc.copyFromHostAsync(h_b.data(), h_b.size(), ws.streamA);
}

} // namespace

void V3_stage4_launch(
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
    const int grid_size = cudaDivUp(num_a, kV3MatchBlock);

    ev_hamming.recordStart(stream);
    v3_matching_tiled_kernel<<<grid_size, kV3MatchBlock, 0, stream>>>(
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
        v3_matching_crosscheck_kernel<<<grid_size, kV3MatchBlock, 0, stream>>>(
            ws.branchA.d_compact_desc.data(),
            ws.branchB.d_compact_desc.data(),
            num_a,
            ws.d_matches.data()
        );
        CUDA_CHECK_LAST_KERNEL();
    }

    v3_compact_matches_kernel<<<1, kV3MatchBlock, 0, stream>>>(
        ws.d_matches.data(),
        num_a,
        num_b,
        ws.d_compact_matches.data(),
        ws.d_match_count.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    ev_filter_gpu.recordStop(stream);

    // Gộp D2H bất đồng bộ giống V2: đếm 4 byte + mảng match đã nén (num_a phần tử), rồi ghi 1 event.
    ev_d2h.recordStart(stream);
    ws.d_match_count.copyToHostAsync(ws.h_match_count.data(), 1, stream);
    ws.d_compact_matches.copyToHostAsync(ws.h_compact_matches.data(), static_cast<std::size_t>(num_a), stream);
    ev_d2h.recordStop(stream);
    ev_matches_ready.record(stream);
}

Stage4Output V3_test_stage4_standalone(const Stage4Input& input, const MatchingConfig& cfg) {
    Stage4Output output;
    output.query_count = input.descriptors_a.size();
    output.candidate_count = input.descriptors_b.size();

    // Kiểm tra đầu vào: giống V1/V0 (đầu vào rỗng -> không có cặp khớp, không có cặp bị loại).
    const auto val_start = std::chrono::high_resolution_clock::now();
    const bool is_empty = input.empty();
    const auto val_end = std::chrono::high_resolution_clock::now();
    output.timing.validation_ms =
        std::chrono::duration<double, std::milli>(val_end - val_start).count();
    if (is_empty) {
        output.timing.total_ms = output.timing.validation_ms;
        return output;
    }

    const std::size_t num_a = input.descriptors_a.size();
    const std::size_t num_b = input.descriptors_b.size();
    // Vòng lặp tile tăng tile_start thêm 256 theo kiểu int, nên giới hạn số lượng nhỏ hơn INT_MAX - 256.
    constexpr std::size_t kMaxCount = static_cast<std::size_t>(INT_MAX - kV3MatchTileB);
    if (num_a > kMaxCount || num_b > kMaxCount) {
        throw std::length_error("V3_test_stage4_standalone: descriptor count exceeds INT_MAX - 256");
    }

    GpuPipelineWorkspace ws;
    std::vector<DeviceDescriptor> h_a;
    std::vector<DeviceDescriptor> h_b;
    v3_matching_upload(ws, input, h_a, h_b);

    V3_stage4_launch(
        ws, static_cast<int>(num_a), static_cast<int>(num_b), cfg, ws.streamA,
        ws.events.s4_hamming, ws.events.s4_filter_gpu, ws.events.s4_d2h, ws.events.sync_s4_matches
    );
    ws.events.sync_s4_matches.syncHost(); // đồng thời đảm bảo quá trình upload h_a / h_b đã hoàn tất

    const auto f_start = std::chrono::high_resolution_clock::now();
    const std::size_t count = static_cast<std::size_t>(
        std::max(0, std::min(static_cast<int>(num_a), ws.h_match_count.data()[0])));
    std::vector<Match> matches;
    matches.reserve(count);
    for (std::size_t k = 0; k < count; ++k) {
        const DeviceMatch& dm = ws.h_compact_matches.data()[k];
        Match m;
        m.index_a = static_cast<std::size_t>(dm.index_a);
        m.index_b = static_cast<std::size_t>(dm.index_b);
        m.distance = dm.distance;
        m.ratio = dm.ratio;
        matches.push_back(m);
    }
    output.rejected_count = num_a - count;

    // Cùng hàm so sánh với V0/V1 trên cùng thứ tự đầu vào -> giữ nguyên thứ tự khi hòa.
    if (cfg.sort_by_distance && !matches.empty()) {
        std::sort(matches.begin(), matches.end(), [](const Match& a, const Match& b) {
            return a.distance < b.distance;
        });
    }
    const auto f_end = std::chrono::high_resolution_clock::now();
    const double host_filter_ms = std::chrono::duration<double, std::milli>(f_end - f_start).count();

    output.matches = std::move(matches);
    output.timing.hamming_ms = ws.events.s4_hamming.elapsedMs();
    output.timing.search_ms = 0.0; // đã gộp vào kernel tiled
    output.timing.filtering_ms = ws.events.s4_filter_gpu.elapsedMs() + host_filter_ms;
    output.timing.total_ms = output.timing.validation_ms + output.timing.hamming_ms +
                             output.timing.search_ms + output.timing.filtering_ms;
    return output;
}

V3Stage4BenchMetrics V3_bench_stage4_v2_vs_v3(
    const Stage4Input& input,
    const MatchingConfig& cfg,
    int warmup_runs,
    int timed_runs
) {
    V3Stage4BenchMetrics metrics;
    if (input.empty() || timed_runs <= 0) {
        return metrics;
    }
    const std::size_t num_a = input.descriptors_a.size();
    const std::size_t num_b = input.descriptors_b.size();
    // Vòng lặp tile tăng tile_start thêm 256 theo kiểu int, nên giới hạn số lượng nhỏ hơn INT_MAX - 256.
    constexpr std::size_t kMaxCount = static_cast<std::size_t>(INT_MAX - kV3MatchTileB);
    if (num_a > kMaxCount || num_b > kMaxCount) {
        throw std::length_error("V3_bench_stage4_v2_vs_v3: descriptor count exceeds INT_MAX - 256");
    }
    const int na = static_cast<int>(num_a);
    const int nb = static_cast<int>(num_b);

    GpuPipelineWorkspace ws;
    std::vector<DeviceDescriptor> h_a;
    std::vector<DeviceDescriptor> h_b;
    v3_matching_upload(ws, input, h_a, h_b);

    metrics.num_a = na;
    metrics.num_b = nb;

    for (int run = 0; run < warmup_runs + timed_runs; ++run) {
        // Đảo luân phiên phiên bản chạy trước để tránh một bên luôn hưởng lợi từ cache L2 nóng.
        double v2_hamming = 0.0, v2_filter = 0.0, v3_hamming = 0.0, v3_filter = 0.0, v3_d2h = 0.0;
        int v2_count = 0, v3_count = 0;
        auto run_v2 = [&]() {
            V2_stage4_launch(ws, na, nb, cfg, ws.streamA,
                             ws.events.s4_hamming, ws.events.s4_filter_gpu,
                             ws.events.s4_d2h, ws.events.sync_s4_matches);
            ws.events.sync_s4_matches.syncHost();
            v2_hamming = ws.events.s4_hamming.elapsedMs();
            v2_filter = ws.events.s4_filter_gpu.elapsedMs();
            v2_count = ws.h_match_count.data()[0];
        };
        auto run_v3 = [&]() {
            V3_stage4_launch(ws, na, nb, cfg, ws.streamA,
                             ws.events.s4_hamming, ws.events.s4_filter_gpu,
                             ws.events.s4_d2h, ws.events.sync_s4_matches);
            ws.events.sync_s4_matches.syncHost();
            v3_hamming = ws.events.s4_hamming.elapsedMs();
            v3_filter = ws.events.s4_filter_gpu.elapsedMs();
            v3_d2h = ws.events.s4_d2h.elapsedMs();
            v3_count = ws.h_match_count.data()[0];
        };
        if (run % 2 == 0) {
            run_v2();
            run_v3();
        } else {
            run_v3();
            run_v2();
        }

        if (v2_count != v3_count) {
            throw std::runtime_error("V3_bench_stage4_v2_vs_v3: V2 and V3 match counts differ");
        }

        if (run >= warmup_runs) {
            metrics.match_count = v3_count;
            metrics.v2_hamming_ms += v2_hamming;
            metrics.v2_filter_ms += v2_filter;
            metrics.v3_hamming_ms += v3_hamming;
            metrics.v3_filter_ms += v3_filter;
            metrics.d2h_ms += v3_d2h;
        }
    }

    const double inv = 1.0 / static_cast<double>(timed_runs);
    metrics.v2_hamming_ms *= inv;
    metrics.v2_filter_ms *= inv;
    metrics.v3_hamming_ms *= inv;
    metrics.v3_filter_ms *= inv;
    metrics.d2h_ms *= inv;
    return metrics;
}
