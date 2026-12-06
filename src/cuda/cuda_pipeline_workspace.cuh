/**
 * @file cuda_pipeline_workspace.cuh
 * @brief Không gian làm việc tái sử dụng (VRAM device-resident, Pinned RAM, non-blocking CUDA Streams & Events) cho V2–V4.
 * @authors Hoàng Ngọc (23120146), Hoàng Minh Trung (23122014)
 * @date 2026-12-06
 * @history
 *   - 2026-12-02 | Hoàng Ngọc (23120146): Khởi tạo `GpuPipelineWorkspace`, `V2BranchWorkspace`, non-blocking CUDA streams và events cho V2.
 *   - 2026-12-04 | Hoàng Minh Trung (23122014): Bổ sung buffer Stage 6 V3 (SMEM-transposed DT, 13 B/px canvas).
 *   - 2026-12-06 | Hoàng Ngọc (23120146): Mở rộng buffer Radix Sort cho Stage 2 V4 (`d_radix_keys_*`, `d_noOneBefore`, `d_radix_block_sums`).
 */

#pragma once

#include "cuda_buffer.cuh"
#include "cuda_common.cuh"
#include "cuda_device_types.hpp"
#include "cuda_pinned_buffer.cuh"

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>

constexpr int kV2D2hChunks = 4;

/**
 * @struct V2MatchPair
 * @brief Compact (index_a, index_b) pair uploaded after deterministic Stage 4 sorting so Stage 5
 *        gathers DeviceCorrespondence directly from GPU-resident keypoints.
 */
struct V2MatchPair {
    int index_a;
    int index_b;
};

/**
 * @struct V2EventPair
 * @brief Reusable non-blocking start/stop CUDA event pair queried once after stream completion.
 */
struct V2EventPair {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    bool recorded = false;

    void create() {
        if (start == nullptr) {
            CUDA_CHECK(cudaEventCreate(&start));
        }
        if (stop == nullptr) {
            CUDA_CHECK(cudaEventCreate(&stop));
        }
        recorded = false;
    }

    void destroy() noexcept {
        if (start != nullptr) {
            cudaEventDestroy(start);
            start = nullptr;
        }
        if (stop != nullptr) {
            cudaEventDestroy(stop);
            stop = nullptr;
        }
        recorded = false;
    }

    void reset() noexcept {
        recorded = false;
    }

    void recordStart(cudaStream_t stream) {
        CUDA_CHECK(cudaEventRecord(start, stream));
    }

    void recordStop(cudaStream_t stream) {
        CUDA_CHECK(cudaEventRecord(stop, stream));
        recorded = true;
    }

    double elapsedMs() const {
        if (!recorded || start == nullptr || stop == nullptr) {
            return 0.0;
        }
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        return static_cast<double>(ms);
    }
};

/**
 * @struct V2SyncEvent
 * @brief Lightweight synchronization-only CUDA event (cudaEventDisableTiming) for stream-to-stream waits.
 */
struct V2SyncEvent {
    cudaEvent_t ev = nullptr;

    void create() {
        if (ev == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        }
    }

    void destroy() noexcept {
        if (ev != nullptr) {
            cudaEventDestroy(ev);
            ev = nullptr;
        }
    }

    void record(cudaStream_t stream) {
        CUDA_CHECK(cudaEventRecord(ev, stream));
    }

    void waitOnStream(cudaStream_t stream) const {
        CUDA_CHECK(cudaStreamWaitEvent(stream, ev, 0));
    }

    void syncHost() const {
        CUDA_CHECK(cudaEventSynchronize(ev));
    }
};

/**
 * @struct V2PipelineEvents
 * @brief Collection of all reusable timing & stream-synchronization CUDA events for V2PipelineRunner.
 */
struct V2PipelineEvents {
    // Stage 1 timing pairs (Image A on streamA, Image B on streamB)
    V2EventPair s1A_h2d;
    V2EventPair s1B_h2d;
    V2EventPair s1A_gray;
    V2EventPair s1B_gray;
    V2EventPair s1A_blur;
    V2EventPair s1B_blur;

    // Stage 2 timing pairs
    V2EventPair s2A_score;
    V2EventPair s2B_score;
    V2EventPair s2A_nms;
    V2EventPair s2B_nms;
    V2EventPair s2A_count_d2h;
    V2EventPair s2B_count_d2h;
    V2EventPair s2A_topk;
    V2EventPair s2B_topk;

    // Stage 3 timing pairs
    V2EventPair s3A_desc;
    V2EventPair s3B_desc;
    V2EventPair s3A_valid_d2h;
    V2EventPair s3B_valid_d2h;

    // Stage 4 timing pairs
    V2EventPair s4_hamming;
    V2EventPair s4_filter_gpu;
    V2EventPair s4_d2h;

    // Stage 5 timing pairs
    V2EventPair s5_h2d;
    V2EventPair s5_dlt;
    V2EventPair s5_eval;
    V2EventPair s5_d2h_meta;
    V2EventPair s5_d2h_H;

    // Stage 6 timing pairs
    V2EventPair s6_wall;
    V2EventPair s6_mask_b;
    V2EventPair s6_warpA;
    V2EventPair s6_warpB;
    V2EventPair s6_dtA;
    V2EventPair s6_dtB;
    V2EventPair s6_blend;
    V2EventPair s6_d2h;

    // Lightweight sync-only events (cudaEventDisableTiming)
    V2SyncEvent sync_countA;
    V2SyncEvent sync_countB;
    V2SyncEvent sync_s3A;
    V2SyncEvent sync_s3B;
    V2SyncEvent sync_s4_matches;
    V2SyncEvent sync_s5_meta;
    V2SyncEvent sync_s5_H;
    V2SyncEvent sync_dtB_done;
    V2SyncEvent sync_s6_inputs_ready;   // V3 Stage 6: Image B's RGB upload (streamB) -> streamA
    V2SyncEvent sync_d2h_chunk[kV2D2hChunks];

    void createAll() {
        s1A_h2d.create(); s1B_h2d.create();
        s1A_gray.create(); s1B_gray.create();
        s1A_blur.create(); s1B_blur.create();

        s2A_score.create(); s2B_score.create();
        s2A_nms.create(); s2B_nms.create();
        s2A_count_d2h.create(); s2B_count_d2h.create();
        s2A_topk.create(); s2B_topk.create();

        s3A_desc.create(); s3B_desc.create();
        s3A_valid_d2h.create(); s3B_valid_d2h.create();

        s4_hamming.create(); s4_filter_gpu.create(); s4_d2h.create();

        s5_h2d.create(); s5_dlt.create(); s5_eval.create();
        s5_d2h_meta.create(); s5_d2h_H.create();

        s6_wall.create();
        s6_mask_b.create();
        s6_warpA.create(); s6_warpB.create();
        s6_dtA.create(); s6_dtB.create();
        s6_blend.create(); s6_d2h.create();

        sync_countA.create(); sync_countB.create();
        sync_s3A.create(); sync_s3B.create();
        sync_s4_matches.create();
        sync_s5_meta.create(); sync_s5_H.create();
        sync_dtB_done.create();
        sync_s6_inputs_ready.create();
        for (int c = 0; c < kV2D2hChunks; ++c) {
            sync_d2h_chunk[c].create();
        }
    }

    void destroyAll() noexcept {
        s1A_h2d.destroy(); s1B_h2d.destroy();
        s1A_gray.destroy(); s1B_gray.destroy();
        s1A_blur.destroy(); s1B_blur.destroy();

        s2A_score.destroy(); s2B_score.destroy();
        s2A_nms.destroy(); s2B_nms.destroy();
        s2A_count_d2h.destroy(); s2B_count_d2h.destroy();
        s2A_topk.destroy(); s2B_topk.destroy();

        s3A_desc.destroy(); s3B_desc.destroy();
        s3A_valid_d2h.destroy(); s3B_valid_d2h.destroy();

        s4_hamming.destroy(); s4_filter_gpu.destroy(); s4_d2h.destroy();

        s5_h2d.destroy(); s5_dlt.destroy(); s5_eval.destroy();
        s5_d2h_meta.destroy(); s5_d2h_H.destroy();

        s6_wall.destroy();
        s6_mask_b.destroy();
        s6_warpA.destroy(); s6_warpB.destroy();
        s6_dtA.destroy(); s6_dtB.destroy();
        s6_blend.destroy(); s6_d2h.destroy();

        sync_countA.destroy(); sync_countB.destroy();
        sync_s3A.destroy(); sync_s3B.destroy();
        sync_s4_matches.destroy();
        sync_s5_meta.destroy(); sync_s5_H.destroy();
        sync_dtB_done.destroy();
        sync_s6_inputs_ready.destroy();
        for (int c = 0; c < kV2D2hChunks; ++c) {
            sync_d2h_chunk[c].destroy();
        }
    }

    void resetAll() noexcept {
        s1A_h2d.reset(); s1B_h2d.reset();
        s1A_gray.reset(); s1B_gray.reset();
        s1A_blur.reset(); s1B_blur.reset();

        s2A_score.reset(); s2B_score.reset();
        s2A_nms.reset(); s2B_nms.reset();
        s2A_count_d2h.reset(); s2B_count_d2h.reset();
        s2A_topk.reset(); s2B_topk.reset();

        s3A_desc.reset(); s3B_desc.reset();
        s3A_valid_d2h.reset(); s3B_valid_d2h.reset();

        s4_hamming.reset(); s4_filter_gpu.reset(); s4_d2h.reset();

        s5_h2d.reset(); s5_dlt.reset(); s5_eval.reset();
        s5_d2h_meta.reset(); s5_d2h_H.reset();

        s6_wall.reset();
        s6_mask_b.reset();
        s6_warpA.reset(); s6_warpB.reset();
        s6_dtA.reset(); s6_dtB.reset();
        s6_blend.reset(); s6_d2h.reset();
    }
};

/**
 * @struct V2BranchWorkspace
 * @brief Independent per-image (Image A or Image B) VRAM & pinned buffers for zero-race 2-stream execution.
 */
struct V2BranchWorkspace {
    // Pinned host staging for input RGB and tiny 4-byte counts
    PinnedBuffer<std::uint8_t> h_rgb;
    PinnedBuffer<int> h_kp_count;
    PinnedBuffer<int> h_valid_desc_count;

    // Device-resident Stage 1 -> Stage 2 -> Stage 3 -> Stage 6 buffers
    DeviceBuffer<std::uint8_t> d_rgb;        // Kept on GPU from Stage 1 through Stage 6!
    DeviceBuffer<std::uint8_t> d_gray;       // Stage 1 intermediate
    DeviceBuffer<std::uint8_t> d_blur;       // Stage 1 -> Stage 2 -> Stage 3
    DeviceBuffer<float> d_scores;            // Stage 2 score map
    DeviceBuffer<DeviceKeypoint> d_keypoints;
    DeviceBuffer<DeviceKeypoint> d_sort_overflow;
    DeviceBuffer<int> d_kp_count;            // 1 int
    DeviceKeypoint* active_sorted_kps = nullptr; // Points to d_keypoints or d_sort_overflow

    // Stage 3 outputs (kept on GPU for Stage 4 & Stage 5)
    DeviceBuffer<DeviceDescriptor> d_descriptors;
    DeviceBuffer<std::uint8_t> d_valid_desc;
    DeviceBuffer<DeviceKeypoint> d_compact_kp;
    DeviceBuffer<DeviceDescriptor> d_compact_desc;
    DeviceBuffer<int> d_valid_desc_count;    // 1 int

    // V4 Stage 2: 1-bit Radix Sort (Counting Sort on bit 0/1 + Blelloch scan noOneBefore)
    DeviceBuffer<std::uint64_t> d_radix_keys_in;
    DeviceBuffer<std::uint64_t> d_radix_keys_out;
    DeviceBuffer<int> d_noOneBefore;
    DeviceBuffer<int> d_radix_block_sums;
    DeviceBuffer<int> d_radix_super_sums;
    DeviceBuffer<int> d_radix_total_ones;

    void ensureScalarBuffers() {
        h_kp_count.reserve(1);
        h_valid_desc_count.reserve(1);
        d_kp_count.reserve(1);
        d_valid_desc_count.reserve(1);
        d_radix_total_ones.reserve(1);
    }

    void ensureImageCapacity(int width, int height) {
        const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        ensureScalarBuffers();
        d_rgb.reserve(pixels * 3u);
        d_gray.reserve(pixels);
        d_blur.reserve(pixels);
        d_scores.reserve(pixels);
        d_keypoints.reserve(pixels);
    }

    void ensureV4RadixCapacity(int n, int elems_per_block) {
        if (n <= 0) {
            return;
        }
        const std::size_t count = static_cast<std::size_t>(n);
        const int num_blocks = (n + elems_per_block - 1) / elems_per_block;
        const int num_super = (num_blocks + elems_per_block - 1) / elems_per_block;
        d_radix_keys_in.reserve(count);
        d_radix_keys_out.reserve(count);
        d_noOneBefore.reserve(count);
        d_radix_block_sums.reserve(static_cast<std::size_t>(num_blocks));
        d_radix_super_sums.reserve(static_cast<std::size_t>(num_super > 0 ? num_super : 1));
        d_radix_total_ones.reserve(1);
    }

    void ensureStage3Capacity(int keep_count) {
        const std::size_t n = static_cast<std::size_t>(keep_count);
        d_descriptors.reserve(n);
        d_valid_desc.reserve(n);
        d_compact_kp.reserve(n);
        d_compact_desc.reserve(n);
    }
};

/**
 * @class GpuPipelineWorkspace
 * @brief Persistent RAII CUDA workspace owned by V2PipelineRunner across warmup + timed benchmark runs.
 */
class GpuPipelineWorkspace {
public:
    cudaStream_t streamA = nullptr;
    cudaStream_t streamB = nullptr;

    V2PipelineEvents events;
    V2BranchWorkspace branchA;
    V2BranchWorkspace branchB;

    // Cached read-only constant/pattern tables on GPU (uploaded once)
    DeviceBuffer<float> d_kernel25;
    bool kernel25_ready = false;

    DeviceBuffer<DeviceBriefPair> d_brief_pattern;
    bool brief_pattern_ready = false;
    int cached_brief_bits = 0;
    int cached_brief_radius = 0;
    std::uint32_t cached_brief_seed = 0;
    int cached_brief_num_tests = 0;

    // Stage 4 buffers
    DeviceBuffer<DeviceMatch> d_matches;
    DeviceBuffer<DeviceMatch> d_compact_matches;
    DeviceBuffer<int> d_match_count;
    PinnedBuffer<int> h_match_count;
    PinnedBuffer<DeviceMatch> h_compact_matches;

    // Stage 4 -> Stage 5 compact bridge buffers
    PinnedBuffer<V2MatchPair> h_match_pairs;
    DeviceBuffer<V2MatchPair> d_match_pairs;
    DeviceBuffer<DeviceCorrespondence> d_corrs;

    // Stage 5 buffers
    PinnedBuffer<int> h_samples;
    DeviceBuffer<int> d_samples;
    DeviceBuffer<double> d_H;
    DeviceBuffer<std::uint8_t> d_ransac_valid;
    DeviceBuffer<int> d_ransac_counts;
    DeviceBuffer<double> d_ransac_avg_err;

    PinnedBuffer<std::uint8_t> h_ransac_valid;
    PinnedBuffer<int> h_ransac_counts;
    PinnedBuffer<double> h_ransac_avg_err;
    PinnedBuffer<double> h_best_H;

    // Stage 6 buffers (device-resident across runs, protected by cudaMemGetInfo guard)
    DeviceBuffer<std::uint8_t> d_warped_a;
    DeviceBuffer<std::uint8_t> d_warped_b;
    DeviceBuffer<std::uint8_t> d_mask_a;
    DeviceBuffer<std::uint8_t> d_mask_b;
    DeviceBuffer<std::uint8_t> d_mask_b_T;   // V3: transposed mask_b (W_c x H_c) for coalesced Row-DT
    DeviceBuffer<int> d_dist_a;
    DeviceBuffer<int> d_dist_b;
    DeviceBuffer<int> d_dist_b_T;            // V3: transposed dist_b (W_c x H_c) for coalesced Row-DT
    DeviceBuffer<std::uint8_t> d_pano;
    PinnedBuffer<std::uint8_t> h_pano;

    GpuPipelineWorkspace() {
        CUDA_CHECK(cudaStreamCreateWithFlags(&streamA, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&streamB, cudaStreamNonBlocking));
        events.createAll();
        branchA.ensureScalarBuffers();
        branchB.ensureScalarBuffers();
        d_match_count.reserve(1);
        h_match_count.reserve(1);
        h_best_H.reserve(9);
    }

    ~GpuPipelineWorkspace() {
        if (streamA != nullptr) {
            cudaStreamSynchronize(streamA);
        }
        if (streamB != nullptr) {
            cudaStreamSynchronize(streamB);
        }
        events.destroyAll();
        if (streamA != nullptr) {
            cudaStreamDestroy(streamA);
            streamA = nullptr;
        }
        if (streamB != nullptr) {
            cudaStreamDestroy(streamB);
            streamB = nullptr;
        }
    }

    GpuPipelineWorkspace(const GpuPipelineWorkspace&) = delete;
    GpuPipelineWorkspace& operator=(const GpuPipelineWorkspace&) = delete;

    void ensureStage4Capacity(int num_a) {
        const std::size_t n = static_cast<std::size_t>(num_a);
        d_matches.reserve(n);
        d_compact_matches.reserve(n);
        h_compact_matches.reserve(n);
        d_match_count.reserve(1);
        h_match_count.reserve(1);
    }

    void ensureStage5Capacity(int num_corrs, int max_iters) {
        const std::size_t c = static_cast<std::size_t>(num_corrs);
        const std::size_t it = static_cast<std::size_t>(max_iters);
        h_match_pairs.reserve(c);
        d_match_pairs.reserve(c);
        d_corrs.reserve(c);

        h_samples.reserve(it * 4u);
        d_samples.reserve(it * 4u);
        d_H.reserve(it * 9u);
        d_ransac_valid.reserve(it);
        d_ransac_counts.reserve(it);
        d_ransac_avg_err.reserve(it);

        h_ransac_valid.reserve(it);
        h_ransac_counts.reserve(it);
        h_ransac_avg_err.reserve(it);
        h_best_H.reserve(9);
    }

    /**
     * @brief Ensures Stage 6 buffers hold `pixel_count` canvas pixels with a VRAM safety guard
     *        against extreme degenerate canvases (safe within 6.0 GB RTX 4050 VRAM).
     */
    void ensureStage6Capacity(std::size_t pixel_count) {
        const std::size_t rgb_bytes = pixel_count * 3u;
        const bool already_fits =
            d_warped_a.capacity() >= rgb_bytes &&
            d_warped_b.capacity() >= rgb_bytes &&
            d_mask_a.capacity() >= pixel_count &&
            d_mask_b.capacity() >= pixel_count &&
            d_dist_a.capacity() >= pixel_count &&
            d_dist_b.capacity() >= pixel_count &&
            d_pano.capacity() >= rgb_bytes &&
            h_pano.capacity() >= rgb_bytes;

        if (already_fits) {
            d_warped_a.reserve(rgb_bytes);
            d_warped_b.reserve(rgb_bytes);
            d_mask_a.reserve(pixel_count);
            d_mask_b.reserve(pixel_count);
            d_dist_a.reserve(pixel_count);
            d_dist_b.reserve(pixel_count);
            d_pano.reserve(rgb_bytes);
            h_pano.reserve(rgb_bytes);
            return;
        }

        // Release old Stage 6 buffers before measuring free VRAM so memory is reclaimed cleanly.
        d_warped_a.release();
        d_warped_b.release();
        d_mask_a.release();
        d_mask_b.release();
        d_dist_a.release();
        d_dist_b.release();
        d_pano.release();

        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const std::size_t required_vram = pixel_count * 19u; // 3+3+1+1+4+4+3 bytes/pixel
        constexpr std::size_t kSafetyHeadroom = 64u * 1024u * 1024u;
        if (required_vram + kSafetyHeadroom > free_bytes) {
            std::ostringstream oss;
            oss << "V2 Stage 6 canvas (" << pixel_count << " px, requires "
                << (required_vram / (1024u * 1024u)) << " MB VRAM) exceeds available GPU VRAM ("
                << (free_bytes / (1024u * 1024u)) << " MB free of "
                << (total_bytes / (1024u * 1024u)) << " MB).";
            throw std::runtime_error(oss.str());
        }

        d_warped_a.reserve(rgb_bytes);
        d_warped_b.reserve(rgb_bytes);
        d_mask_a.reserve(pixel_count);
        d_mask_b.reserve(pixel_count);
        d_dist_a.reserve(pixel_count);
        d_dist_b.reserve(pixel_count);
        d_pano.reserve(rgb_bytes);
        h_pano.reserve(rgb_bytes);
    }

    /**
     * @brief Ensures Stage 6 V3 buffers hold `pixel_count` canvas pixels using only 13 bytes/pixel
     *        (eliminates d_warped_a, d_warped_b, d_mask_a, d_dist_a -> 31.6% less VRAM than V2).
     */
    void ensureStage6V3Capacity(std::size_t pixel_count) {
        const std::size_t rgb_bytes = pixel_count * 3u;
        const bool already_fits =
            d_mask_b.capacity() >= pixel_count &&
            d_mask_b_T.capacity() >= pixel_count &&
            d_dist_b_T.capacity() >= pixel_count &&
            d_dist_b.capacity() >= pixel_count &&
            d_pano.capacity() >= rgb_bytes &&
            h_pano.capacity() >= rgb_bytes;

        if (already_fits) {
            d_mask_b.reserve(pixel_count);
            d_mask_b_T.reserve(pixel_count);
            d_dist_b_T.reserve(pixel_count);
            d_dist_b.reserve(pixel_count);
            d_pano.reserve(rgb_bytes);
            h_pano.reserve(rgb_bytes);
            return;
        }

        d_warped_a.release();
        d_warped_b.release();
        d_mask_a.release();
        d_mask_b.release();
        d_mask_b_T.release();
        d_dist_a.release();
        d_dist_b.release();
        d_dist_b_T.release();
        d_pano.release();

        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const std::size_t required_vram = pixel_count * 13u; // 1+1+4+4+3 bytes/pixel
        constexpr std::size_t kSafetyHeadroom = 64u * 1024u * 1024u;
        if (required_vram + kSafetyHeadroom > free_bytes) {
            std::ostringstream oss;
            oss << "V3 Stage 6 canvas (" << pixel_count << " px, requires "
                << (required_vram / (1024u * 1024u)) << " MB VRAM) exceeds available GPU VRAM ("
                << (free_bytes / (1024u * 1024u)) << " MB free of "
                << (total_bytes / (1024u * 1024u)) << " MB).";
            throw std::runtime_error(oss.str());
        }

        d_mask_b.reserve(pixel_count);
        d_mask_b_T.reserve(pixel_count);
        d_dist_b_T.reserve(pixel_count);
        d_dist_b.reserve(pixel_count);
        d_pano.reserve(rgb_bytes);
        h_pano.reserve(rgb_bytes);
    }
};
