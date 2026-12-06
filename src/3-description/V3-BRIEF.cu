/**
 * @file V3-BRIEF.cu
 * @brief Triển khai Stage 3 V3 (Tối ưu bộ nhớ): phát quảng bá mẫu cặp điểm qua __constant__,
 *        đọc cường độ patch qua read-only cache __ldg(), và ghi descriptor 256-bit bằng 2 lệnh uint4 128-bit.
 * @authors Lê Đức Thành (23120165)
 * @date 2026-12-03
 */

#include "V3-device-stages.hpp"
#include "V3-stage-tests.hpp"
#include "V2-device-stages.hpp"

#include "cuda_common.cuh"
#include "flat_image.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

static_assert(
    sizeof(DeviceDescriptor) == 32 && alignof(DeviceDescriptor) >= 16,
    "DeviceDescriptor must be 32 bytes and 16-byte aligned for uint4 vectorized stores"
);

namespace {

constexpr int kV3BriefBlockSize = 256;
constexpr int kV3CompactBlockSize = 256;
constexpr int kV3MaxBriefTests = 256;

__constant__ DeviceBriefPair c_v3_brief_pattern[kV3MaxBriefTests];

bool s_v3_const_pattern_ready = false;
int s_v3_const_bits = 0;
int s_v3_const_radius = 0;
std::uint32_t s_v3_const_seed = 0;
int s_v3_const_num_tests = 0;

/**
 * @brief Kernel V3 trích xuất BRIEF-256 (khớp bit-exact 100% với V0–V2):
 *        - Phát quảng bá mẫu cặp điểm qua __constant__ c_v3_brief_pattern[i]
 *        - Đọc cường độ patch 2D qua read-only cache __ldg()
 *        - Ghi vectorized 128-bit bằng 2 lệnh uint4 (thay vì 8 lệnh scalar)
 */
__global__ void v3_brief_describe_kernel(
    const std::uint8_t* __restrict__ d_gray,
    int width,
    int height,
    const DeviceKeypoint* __restrict__ d_keypoints,
    int num_keypoints,
    int num_tests,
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

    std::uint32_t words[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

    // Mẫu cặp điểm được phát quảng bá qua __constant__ và tái sử dụng cho mọi keypoint.
    for (int i = 0; i < num_tests; ++i) {
        DeviceBriefPair pair = c_v3_brief_pattern[i];
        int p1_x = kx + pair.x1;
        int p1_y = ky + pair.y1;
        int p2_x = kx + pair.x2;
        int p2_y = ky + pair.y2;

        if (reject_border) {
            if (p1_x < 0 || p1_x >= width || p1_y < 0 || p1_y >= height ||
                p2_x < 0 || p2_x >= width || p2_y < 0 || p2_y >= height) {
                d_valid[idx] = 0;
                return;
            }
        }

        std::uint8_t val1 = __ldg(&d_gray[p1_y * width + p1_x]);
        std::uint8_t val2 = __ldg(&d_gray[p2_y * width + p2_x]);
        if (val1 < val2 && i < 256) {
            words[i >> 5] |= (1u << (i & 31));
        }
    }

    uint4* dst_vec = reinterpret_cast<uint4*>(&d_descriptors[idx]);
    dst_vec[0] = make_uint4(words[0], words[1], words[2], words[3]);
    dst_vec[1] = make_uint4(words[4], words[5], words[6], words[7]);
    d_valid[idx] = 1;
}

/**
 * @brief Nén danh sách (stream compaction) tất định giữ nguyên thứ tự trên GPU cho Stage 3.
 *        Dùng Kogge-Stone inclusive scan theo từng chunk 1 block trong SMEM (không dùng Thrust/CUB)
 *        kết hợp biến running_offset trên thanh ghi cập nhật sau __syncthreads().
 */
__global__ void v3_compact_brief_kernel(
    const DeviceKeypoint* __restrict__ d_kps_in,
    const DeviceDescriptor* __restrict__ d_desc_in,
    const std::uint8_t* __restrict__ d_valid,
    int n,
    DeviceKeypoint* __restrict__ d_kps_out,
    DeviceDescriptor* __restrict__ d_desc_out,
    int* __restrict__ d_out_count
) {
    __shared__ int s_scan[kV3CompactBlockSize];
    int tid = threadIdx.x;
    int running_offset = 0;

    for (int base = 0; base < n; base += kV3CompactBlockSize) {
        int idx = base + tid;
        int flag = (idx < n && d_valid[idx] != 0) ? 1 : 0;
        s_scan[tid] = flag;
        __syncthreads();

        for (int stride = 1; stride < kV3CompactBlockSize; stride <<= 1) {
            int val = (tid >= stride) ? s_scan[tid - stride] : 0;
            __syncthreads();
            s_scan[tid] += val;
            __syncthreads();
        }

        int chunk_total = s_scan[kV3CompactBlockSize - 1];
        if (flag != 0) {
            int dst = running_offset + s_scan[tid] - 1;
            d_kps_out[dst] = d_kps_in[idx];

            const uint4* src_vec = reinterpret_cast<const uint4*>(&d_desc_in[idx]);
            uint4* dst_vec = reinterpret_cast<uint4*>(&d_desc_out[dst]);
            dst_vec[0] = src_vec[0];
            dst_vec[1] = src_vec[1];
        }
        running_offset += chunk_total;
        __syncthreads();
    }

    if (tid == 0) {
        *d_out_count = running_offset;
    }
}

} // namespace

// Nạp 1 lần bảng 256 cặp tọa độ BRIEF-256 lên __constant__ memory theo seed cố định.
void V3_init_stage3_pattern(
    GpuPipelineWorkspace& ws,
    const BriefConfig& cfg,
    double& out_pattern_ms,
    double& out_transfer_ms
) {
    out_pattern_ms = 0.0;
    out_transfer_ms = 0.0;

    if (cfg.descriptor_bits <= 0 || cfg.descriptor_bits > kV3MaxBriefTests) {
        throw std::invalid_argument(
            "V3 Stage 3 supports 1..256 descriptor_bits in __constant__ memory"
        );
    }

    bool const_changed =
        !s_v3_const_pattern_ready ||
        s_v3_const_bits != cfg.descriptor_bits ||
        s_v3_const_radius != cfg.patch_radius ||
        s_v3_const_seed != cfg.pattern_seed;

    bool ws_changed =
        !ws.brief_pattern_ready ||
        ws.cached_brief_bits != cfg.descriptor_bits ||
        ws.cached_brief_radius != cfg.patch_radius ||
        ws.cached_brief_seed != cfg.pattern_seed;

    if (!const_changed && !ws_changed) {
        return;
    }

    auto p_start = std::chrono::high_resolution_clock::now();
    BriefPattern pattern = V0__description_generate_pattern(cfg);
    auto p_end = std::chrono::high_resolution_clock::now();
    out_pattern_ms = std::chrono::duration<double, std::milli>(p_end - p_start).count();

    if (pattern.tests.size() > static_cast<std::size_t>(kV3MaxBriefTests)) {
        throw std::runtime_error("Generated BRIEF pattern exceeds kV3MaxBriefTests");
    }

    std::vector<DeviceBriefPair> h_pattern(pattern.tests.size());
    for (std::size_t i = 0; i < pattern.tests.size(); ++i) {
        const BriefTestPair& pair = pattern.tests[i];
        h_pattern[i] = DeviceBriefPair{
            pair.first.x, pair.first.y,
            pair.second.x, pair.second.y
        };
    }

    if (const_changed) {
        CudaEventTimer timer;
        timer.start(ws.streamA);
        CUDA_CHECK(cudaMemcpyToSymbolAsync(
            c_v3_brief_pattern,
            h_pattern.data(),
            h_pattern.size() * sizeof(DeviceBriefPair),
            0,
            cudaMemcpyHostToDevice,
            ws.streamA
        ));
        out_transfer_ms += timer.stopMs(ws.streamA);

        s_v3_const_bits = cfg.descriptor_bits;
        s_v3_const_radius = cfg.patch_radius;
        s_v3_const_seed = cfg.pattern_seed;
        s_v3_const_num_tests = static_cast<int>(h_pattern.size());
        s_v3_const_pattern_ready = true;
    }

    if (ws_changed) {
        ws.cached_brief_bits = cfg.descriptor_bits;
        ws.cached_brief_radius = cfg.patch_radius;
        ws.cached_brief_seed = cfg.pattern_seed;
        ws.cached_brief_num_tests = static_cast<int>(h_pattern.size());
        ws.brief_pattern_ready = true;
    }
}

// Launcher Stage 3 V3 bất đồng bộ trên stream: trích xuất descriptor + nén danh sách hợp lệ ngay trên VRAM.
void V3_stage3_launch(
    V2BranchWorkspace& br,
    int width,
    int height,
    int keep_count,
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
    int grid_size = cudaDivUp(keep_count, kV3BriefBlockSize);
    bool reject_border = (cfg.border_mode == BriefBorderMode::Reject);

    ev_desc.recordStart(stream);
    v3_brief_describe_kernel<<<grid_size, kV3BriefBlockSize, 0, stream>>>(
        br.d_blur.data(),
        width,
        height,
        br.active_sorted_kps,
        keep_count,
        num_tests,
        reject_border,
        br.d_descriptors.data(),
        br.d_valid_desc.data()
    );
    CUDA_CHECK_LAST_KERNEL();

    v3_compact_brief_kernel<<<1, kV3CompactBlockSize, 0, stream>>>(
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

Stage3Output V3_test_stage3_standalone(
    const Stage3Input& input,
    const BriefConfig& cfg
) {
    Stage3Output output;
    if (input.image.empty() || input.keypoints.empty()) {
        return output;
    }

    GpuPipelineWorkspace ws;

    FlatImage flat_gray = flattenGrayImage(input.image);
    std::size_t num_keypoints = input.keypoints.size();
    std::size_t pixels = static_cast<std::size_t>(flat_gray.width) * static_cast<std::size_t>(flat_gray.height);

    ws.branchA.ensureImageCapacity(flat_gray.width, flat_gray.height);
    if (num_keypoints > pixels) {
        ws.branchA.d_keypoints.reserve(num_keypoints);
    }

    double transfer_ms = 0.0;
    double pattern_ms = 0.0;
    V3_init_stage3_pattern(ws, cfg, pattern_ms, transfer_ms);

    std::vector<DeviceKeypoint> h_kps(num_keypoints);
    for (std::size_t i = 0; i < num_keypoints; ++i) {
        const Keypoint& kp = input.keypoints[i];
        h_kps[i] = DeviceKeypoint{ kp.x, kp.y, kp.response };
    }

    ws.branchA.d_blur.copyFromHost(flat_gray.rawData(), flat_gray.byteSize(), transfer_ms, ws.streamA);
    ws.branchA.d_keypoints.copyFromHost(h_kps.data(), h_kps.size(), transfer_ms, ws.streamA);
    ws.branchA.active_sorted_kps = ws.branchA.d_keypoints.data();

    int keep_count_i32 = static_cast<int>(num_keypoints);
    int num_tests_i32 = ws.cached_brief_num_tests;

    ws.events.resetAll();
    V3_stage3_launch(
        ws.branchA,
        flat_gray.width,
        flat_gray.height,
        keep_count_i32,
        num_tests_i32,
        cfg,
        ws.streamA,
        ws.events.s3A_desc,
        ws.events.s3A_valid_d2h,
        ws.events.sync_s3A
    );
    ws.events.sync_s3A.syncHost();

    int valid_count_i32 = ws.branchA.h_valid_desc_count.data()[0];
    std::size_t valid_count = (valid_count_i32 > 0) ? static_cast<std::size_t>(valid_count_i32) : 0u;

    std::vector<DeviceKeypoint> h_compact_kps(valid_count);
    std::vector<DeviceDescriptor> h_compact_descs(valid_count);
    if (valid_count > 0) {
        ws.branchA.d_compact_kp.copyToHost(h_compact_kps.data(), valid_count, transfer_ms, ws.streamA);
        ws.branchA.d_compact_desc.copyToHost(h_compact_descs.data(), valid_count, transfer_ms, ws.streamA);
    }

    output.descriptors.reserve(valid_count);
    for (std::size_t i = 0; i < valid_count; ++i) {
        Keypoint kp;
        kp.x = h_compact_kps[i].x;
        kp.y = h_compact_kps[i].y;
        kp.response = h_compact_kps[i].response;

        BriefDescriptor desc{};
        for (std::size_t w = 0; w < BriefDescriptor::kWordCount; ++w) {
            desc.words[w] = h_compact_descs[i].words[w];
        }
        output.descriptors.push_back(DescribedKeypoint{ kp, desc });
    }

    output.skipped_border_keypoints = num_keypoints - valid_count;
    output.timing.pattern_ms = pattern_ms;
    output.timing.border_check_ms = 0.0;
    output.timing.descriptor_ms = ws.events.s3A_desc.elapsedMs();
    output.timing.brief_algorithm_time_ms = pattern_ms + output.timing.descriptor_ms;
    output.timing.stage_total_time_ms = output.timing.brief_algorithm_time_ms;
    output.timing.total_ms = output.timing.brief_algorithm_time_ms;
    return output;
}

void V3_benchmark_stage3_pair_v2_vs_v3(
    const Stage3Input& input_a,
    const Stage3Input& input_b,
    const BriefConfig& cfg,
    int runs,
    double& out_v2_gpu_ms,
    double& out_v3_gpu_ms
) {
    out_v2_gpu_ms = 0.0;
    out_v3_gpu_ms = 0.0;

    GpuPipelineWorkspace ws;

    FlatImage flat_a = flattenGrayImage(input_a.image);
    FlatImage flat_b = flattenGrayImage(input_b.image);
    std::size_t n_a = input_a.keypoints.size();
    std::size_t n_b = input_b.keypoints.size();

    ws.branchA.ensureImageCapacity(flat_a.width, flat_a.height);
    ws.branchB.ensureImageCapacity(flat_b.width, flat_b.height);
    if (n_a > static_cast<std::size_t>(flat_a.width) * static_cast<std::size_t>(flat_a.height)) {
        ws.branchA.d_keypoints.reserve(n_a);
    }
    if (n_b > static_cast<std::size_t>(flat_b.width) * static_cast<std::size_t>(flat_b.height)) {
        ws.branchB.d_keypoints.reserve(n_b);
    }

    std::vector<DeviceKeypoint> h_kps_a(n_a);
    for (std::size_t i = 0; i < n_a; ++i) {
        h_kps_a[i] = DeviceKeypoint{ input_a.keypoints[i].x, input_a.keypoints[i].y, input_a.keypoints[i].response };
    }
    std::vector<DeviceKeypoint> h_kps_b(n_b);
    for (std::size_t i = 0; i < n_b; ++i) {
        h_kps_b[i] = DeviceKeypoint{ input_b.keypoints[i].x, input_b.keypoints[i].y, input_b.keypoints[i].response };
    }

    double dummy_xfer = 0.0;
    double dummy_pat = 0.0;
    ws.branchA.d_blur.copyFromHost(flat_a.rawData(), flat_a.byteSize(), dummy_xfer, ws.streamA);
    ws.branchA.d_keypoints.copyFromHost(h_kps_a.data(), h_kps_a.size(), dummy_xfer, ws.streamA);
    ws.branchA.active_sorted_kps = ws.branchA.d_keypoints.data();

    ws.branchB.d_blur.copyFromHost(flat_b.rawData(), flat_b.byteSize(), dummy_xfer, ws.streamB);
    ws.branchB.d_keypoints.copyFromHost(h_kps_b.data(), h_kps_b.size(), dummy_xfer, ws.streamB);
    ws.branchB.active_sorted_kps = ws.branchB.d_keypoints.data();

    int keep_a = static_cast<int>(n_a);
    int keep_b = static_cast<int>(n_b);
    ws.branchA.ensureStage3Capacity(keep_a);
    ws.branchB.ensureStage3Capacity(keep_b);

    // Khởi tạo cả mẫu V2 (d_brief_pattern) và mẫu V3 (c_v3_brief_pattern)
    V2_init_cached_tables(ws, cfg, dummy_pat, dummy_xfer);
    // Ép nạp lại __constant__ memory cho V3 dù ws.brief_pattern_ready đã bật bởi V2_init_cached_tables
    s_v3_const_pattern_ready = false;
    V3_init_stage3_pattern(ws, cfg, dummy_pat, dummy_xfer);
    CUDA_CHECK(cudaStreamSynchronize(ws.streamA));
    CUDA_CHECK(cudaStreamSynchronize(ws.streamB));

    int num_tests_i32 = ws.cached_brief_num_tests;
    int reps = (runs > 0) ? runs : 1;

    auto runPairOnce = [&](bool use_v3) -> double {
        ws.events.resetAll();
        ws.events.s6_wall.recordStart(ws.streamA);
        if (use_v3) {
            V3_stage3_launch(
                ws.branchA, flat_a.width, flat_a.height, keep_a, num_tests_i32, cfg,
                ws.streamA, ws.events.s3A_desc, ws.events.s3A_valid_d2h, ws.events.sync_s3A
            );
            V3_stage3_launch(
                ws.branchB, flat_b.width, flat_b.height, keep_b, num_tests_i32, cfg,
                ws.streamB, ws.events.s3B_desc, ws.events.s3B_valid_d2h, ws.events.sync_s3B
            );
        } else {
            V2_stage3_launch(
                ws.branchA, flat_a.width, flat_a.height, keep_a, ws.d_brief_pattern, num_tests_i32, cfg,
                ws.streamA, ws.events.s3A_desc, ws.events.s3A_valid_d2h, ws.events.sync_s3A
            );
            V2_stage3_launch(
                ws.branchB, flat_b.width, flat_b.height, keep_b, ws.d_brief_pattern, num_tests_i32, cfg,
                ws.streamB, ws.events.s3B_desc, ws.events.s3B_valid_d2h, ws.events.sync_s3B
            );
        }
        ws.events.sync_s3B.waitOnStream(ws.streamA);
        ws.events.s6_wall.recordStop(ws.streamA);
        CUDA_CHECK(cudaStreamSynchronize(ws.streamA));
        return ws.events.s6_wall.elapsedMs();
    };

    // 1 lần warmup + reps lần đo cho V2
    (void)runPairOnce(false);
    double v2_sum = 0.0;
    for (int r = 0; r < reps; ++r) {
        v2_sum += runPairOnce(false);
    }

    // 1 lần warmup + reps lần đo cho V3
    (void)runPairOnce(true);
    double v3_sum = 0.0;
    for (int r = 0; r < reps; ++r) {
        v3_sum += runPairOnce(true);
    }

    out_v2_gpu_ms = v2_sum / static_cast<double>(reps);
    out_v3_gpu_ms = v3_sum / static_cast<double>(reps);
}
