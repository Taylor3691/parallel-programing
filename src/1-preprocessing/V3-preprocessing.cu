/**
 * @file V3-preprocessing.cu
 * @brief Triển khai Stage 1 V3 (Tối ưu phân cấp bộ nhớ):
 *        Gộp chuyển xám BT.601 + lọc Gaussian ngang 5-tap (SMEM halo, trung gian Q8.8 vào br.d_scores),
 *        kế tiếp lọc dọc 5-tap (SMEM halo không bank conflict) xuất ra br.d_blur, trọng số 1D trong __constant__.
 * @authors Nguyễn Tấn Hùng (23122007), Hoàng Ngọc (23120146)
 * @date 2026-12-02
 * @history
 *   - 2026-12-02 | Nguyễn Tấn Hùng (23122007): Triển khai fused gray+blur-H Q8.8, separable SMEM halo và __constant__.
 *   - 2026-12-02 | Hoàng Ngọc (23120146): Tích hợp vào workspace device-resident V3.
 */

#include "V3-device-stages.hpp"
#include "V3-stage-tests.hpp"

#include "V0-BRIEF.hpp"
#include "V2-device-stages.hpp"
#include "cuda_common.cuh"
#include "flat_image.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <vector>

// Lưu trọng số Gaussian 1D 5-tap trong bộ nhớ hằng nội bộ TU (tránh yêu cầu -rdc=true).
__constant__ float c_v3_gauss1d[5];

namespace {

constexpr int kV3PrepBlockX = 32;
constexpr int kV3PrepBlockY = 8;
constexpr int kV3PrepRadius = 2;
constexpr int kV3PrepKernelSize = 5;
constexpr double kV3PrepSigma = 1.0;

// Phản xạ tọa độ vượt biên theo chuẩn BORDER_REFLECT_101.
__device__ __forceinline__ int v3_prep_reflect101(int p, int len) {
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

__device__ __forceinline__ std::uint8_t v3_prep_clamp_u8_i(int val) {
    if (val < 0) {
        return 0u;
    }
    if (val > 255) {
        return 255u;
    }
    return static_cast<std::uint8_t>(val);
}

__device__ __forceinline__ float v3_prep_rgb_to_gray_f(
    const std::uint8_t* __restrict__ d_rgb,
    int x,
    int y,
    int width
) {
    const std::size_t base = static_cast<std::size_t>(y * width + x) * 3u;
    const float r = static_cast<float>(__ldg(&d_rgb[base + 0u]));
    const float g = static_cast<float>(__ldg(&d_rgb[base + 1u]));
    const float b = static_cast<float>(__ldg(&d_rgb[base + 2u]));
    const float gray = rintf(0.299f * r + 0.587f * g + 0.114f * b);
    return fminf(fmaxf(gray, 0.0f), 255.0f);
}

/**
 * @brief Kernel 1: Gộp chuyển RGB->Grayscale BT.601 (FP32) + lọc Gaussian ngang 5-tap.
 *        Dùng block 32x8 với SMEM halo s_row[8][36] (1,152 B/block), ghi trung gian Q8.8 (uint16_t)
 *        trực tiếp vào d_temp (tái sử dụng br.d_scores để bỏ hoàn toàn buffer d_gray).
 */
__global__ void v3_fused_gray_blur_h_kernel(
    const std::uint8_t* __restrict__ d_rgb,
    std::uint16_t* __restrict__ d_temp,
    int width,
    int height
) {
    __shared__ float s_row[kV3PrepBlockY][kV3PrepBlockX + 2 * kV3PrepRadius];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int x = blockIdx.x * kV3PrepBlockX + tx;
    const int y = blockIdx.y * kV3PrepBlockY + ty;
    const int py = (y < height) ? y : (height - 1);

    s_row[ty][tx + kV3PrepRadius] = v3_prep_rgb_to_gray_f(
        d_rgb,
        v3_prep_reflect101(x, width),
        py,
        width
    );

    if (tx < 2 * kV3PrepRadius) {
        const int halo_col = (tx < kV3PrepRadius) ? tx : (kV3PrepBlockX + tx);
        const int halo_x = blockIdx.x * kV3PrepBlockX + halo_col - kV3PrepRadius;
        s_row[ty][halo_col] = v3_prep_rgb_to_gray_f(
            d_rgb,
            v3_prep_reflect101(halo_x, width),
            py,
            width
        );
    }

    __syncthreads();

    if (x >= width || y >= height) {
        return;
    }

    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kV3PrepKernelSize; ++k) {
        sum += s_row[ty][tx + k] * c_v3_gauss1d[k];
    }

    const int q88 = __float2int_rn(fminf(fmaxf(sum, 0.0f), 255.0f) * 256.0f);
    d_temp[y * width + x] = static_cast<std::uint16_t>(q88);
}

/**
 * @brief Kernel 2: Lọc Gaussian dọc 5-tap từ trung gian Q8.8 (uint16_t) d_temp sang ảnh 8-bit d_blur.
 *        Dùng block 32x8 với SMEM halo s_col[12][32] (1,536 B/block, 0 bank conflict).
 */
__global__ void v3_blur_v_kernel(
    const std::uint16_t* __restrict__ d_temp,
    std::uint8_t* __restrict__ d_blur,
    int width,
    int height
) {
    __shared__ float s_col[kV3PrepBlockY + 2 * kV3PrepRadius][kV3PrepBlockX];
    constexpr float kInv256 = 1.0f / 256.0f;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int x = blockIdx.x * kV3PrepBlockX + tx;
    const int y = blockIdx.y * kV3PrepBlockY + ty;
    const int px = (x < width) ? x : (width - 1);

    {
        const int cy = v3_prep_reflect101(y, height);
        s_col[ty + kV3PrepRadius][tx] =
            static_cast<float>(__ldg(&d_temp[cy * width + px])) * kInv256;
    }

    if (ty < kV3PrepRadius) {
        const int top_y = v3_prep_reflect101(blockIdx.y * kV3PrepBlockY + ty - kV3PrepRadius, height);
        s_col[ty][tx] =
            static_cast<float>(__ldg(&d_temp[top_y * width + px])) * kInv256;
    }

    if (ty >= kV3PrepBlockY - kV3PrepRadius) {
        const int bot_y = v3_prep_reflect101(blockIdx.y * kV3PrepBlockY + ty + kV3PrepRadius, height);
        s_col[ty + 2 * kV3PrepRadius][tx] =
            static_cast<float>(__ldg(&d_temp[bot_y * width + px])) * kInv256;
    }

    __syncthreads();

    if (x >= width || y >= height) {
        return;
    }

    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kV3PrepKernelSize; ++k) {
        sum += s_col[ty + k][tx] * c_v3_gauss1d[k];
    }

    d_blur[y * width + x] = v3_prep_clamp_u8_i(__float2int_rn(sum));
}

struct ScopedCudaStream {
    cudaStream_t stream = nullptr;

    ScopedCudaStream() {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }

    ~ScopedCudaStream() {
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
};

struct ScopedEventPair {
    V2EventPair ev;

    ScopedEventPair() {
        ev.create();
    }

    ~ScopedEventPair() {
        ev.destroy();
    }

    ScopedEventPair(const ScopedEventPair&) = delete;
    ScopedEventPair& operator=(const ScopedEventPair&) = delete;
};

} // namespace

// Nạp 1 lần mảng trọng số Gaussian 1D 5-tap lên __constant__ memory (thread-safe).
void V3_init_stage1_constants() {
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        double weights_d[kV3PrepKernelSize];
        double sum = 0.0;
        for (int i = -kV3PrepRadius; i <= kV3PrepRadius; ++i) {
            const double w = std::exp(-static_cast<double>(i * i) / (2.0 * kV3PrepSigma * kV3PrepSigma));
            weights_d[i + kV3PrepRadius] = w;
            sum += w;
        }
        float h_weights[kV3PrepKernelSize];
        for (int i = 0; i < kV3PrepKernelSize; ++i) {
            h_weights[i] = static_cast<float>(weights_d[i] / sum);
        }
        CUDA_CHECK(cudaMemcpyToSymbol(c_v3_gauss1d, h_weights, sizeof(h_weights)));
    });
}

// Launcher bất đồng bộ Stage 1 V3 trên stream: chạy nối tiếp fused gray+blur-H và blur-V.
void V3_stage1_launch(
    V2BranchWorkspace& br,
    int width,
    int height,
    cudaStream_t stream,
    V2EventPair& ev_gray_h,
    V2EventPair& ev_blur_v
) {
    if (width <= 0 || height <= 0) {
        return;
    }

    const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (br.d_rgb.capacity() < pixels * 3u ||
        br.d_scores.capacity() < pixels ||
        br.d_blur.capacity() < pixels) {
        throw std::runtime_error("V3_stage1_launch: V2BranchWorkspace buffer capacity is insufficient.");
    }

    V3_init_stage1_constants();

    const dim3 block(kV3PrepBlockX, kV3PrepBlockY);
    const dim3 grid(
        static_cast<unsigned int>(cudaDivUp(width, kV3PrepBlockX)),
        static_cast<unsigned int>(cudaDivUp(height, kV3PrepBlockY))
    );

    std::uint16_t* d_temp_q88 = reinterpret_cast<std::uint16_t*>(br.d_scores.data());

    ev_gray_h.recordStart(stream);
    v3_fused_gray_blur_h_kernel<<<grid, block, 0, stream>>>(
        br.d_rgb.data(),
        d_temp_q88,
        width,
        height
    );
    CUDA_CHECK_LAST_KERNEL();
    ev_gray_h.recordStop(stream);

    ev_blur_v.recordStart(stream);
    v3_blur_v_kernel<<<grid, block, 0, stream>>>(
        d_temp_q88,
        br.d_blur.data(),
        width,
        height
    );
    CUDA_CHECK_LAST_KERNEL();
    ev_blur_v.recordStop(stream);
}

GrayImage V3_test_stage1_standalone(const ColorImage& img) {
    if (img.empty()) {
        return GrayImage();
    }

    const int width = img.getWidth();
    const int height = img.getHeight();
    const FlatImage flat_rgb = flattenColorImage(img);

    V2BranchWorkspace br;
    br.ensureImageCapacity(width, height);

    ScopedCudaStream scoped_stream;
    ScopedEventPair ev_h;
    ScopedEventPair ev_v;

    br.d_rgb.copyFromHostAsync(flat_rgb.rawData(), flat_rgb.byteSize(), scoped_stream.stream);
    V3_stage1_launch(br, width, height, scoped_stream.stream, ev_h.ev, ev_v.ev);

    std::vector<std::uint8_t> h_blur(flat_rgb.pixelCount(), 0u);
    br.d_blur.copyToHostAsync(h_blur.data(), h_blur.size(), scoped_stream.stream);
    CUDA_CHECK(cudaStreamSynchronize(scoped_stream.stream));

    return unflattenGrayBuffer(h_blur.data(), width, height);
}

V3Stage1BenchMetrics V3_bench_stage1_pair(
    const ColorImage& imgA,
    const ColorImage& imgB,
    int warmup_runs,
    int timed_runs
) {
    V3Stage1BenchMetrics metrics;
    if (imgA.empty() || imgB.empty() || timed_runs <= 0) {
        return metrics;
    }

    const int wA = imgA.getWidth();
    const int hA = imgA.getHeight();
    const int wB = imgB.getWidth();
    const int hB = imgB.getHeight();

    GpuPipelineWorkspace ws;
    BriefConfig brief_cfg;
    double pattern_ms = 0.0;
    double transfer_ms = 0.0;
    V2_init_cached_tables(ws, brief_cfg, pattern_ms, transfer_ms);
    V3_init_stage1_constants();

    ws.branchA.ensureImageCapacity(wA, hA);
    ws.branchB.ensureImageCapacity(wB, hB);

    packColorImageToPinned(imgA, ws.branchA.h_rgb);
    packColorImageToPinned(imgB, ws.branchB.h_rgb);

    ws.branchA.d_rgb.copyFromHostAsync(ws.branchA.h_rgb.data(), ws.branchA.h_rgb.size(), ws.streamA);
    ws.branchB.d_rgb.copyFromHostAsync(ws.branchB.h_rgb.data(), ws.branchB.h_rgb.size(), ws.streamB);
    CUDA_CHECK(cudaStreamSynchronize(ws.streamA));
    CUDA_CHECK(cudaStreamSynchronize(ws.streamB));

    const int total_iters = warmup_runs + timed_runs;

    double v2_gray_sum = 0.0;
    double v2_blur_sum = 0.0;
    for (int iter = 0; iter < total_iters; ++iter) {
        ws.events.resetAll();
        V2_stage1_launch(
            ws.branchA, ws.d_kernel25, wA, hA, ws.streamA,
            ws.events.s1A_gray, ws.events.s1A_blur
        );
        V2_stage1_launch(
            ws.branchB, ws.d_kernel25, wB, hB, ws.streamB,
            ws.events.s1B_gray, ws.events.s1B_blur
        );
        CUDA_CHECK(cudaStreamSynchronize(ws.streamA));
        CUDA_CHECK(cudaStreamSynchronize(ws.streamB));

        if (iter >= warmup_runs) {
            v2_gray_sum += ws.events.s1A_gray.elapsedMs() + ws.events.s1B_gray.elapsedMs();
            v2_blur_sum += ws.events.s1A_blur.elapsedMs() + ws.events.s1B_blur.elapsedMs();
        }
    }

    double v3_gray_h_sum = 0.0;
    double v3_blur_v_sum = 0.0;
    for (int iter = 0; iter < total_iters; ++iter) {
        ws.events.resetAll();
        V3_stage1_launch(
            ws.branchA, wA, hA, ws.streamA,
            ws.events.s1A_gray, ws.events.s1A_blur
        );
        V3_stage1_launch(
            ws.branchB, wB, hB, ws.streamB,
            ws.events.s1B_gray, ws.events.s1B_blur
        );
        CUDA_CHECK(cudaStreamSynchronize(ws.streamA));
        CUDA_CHECK(cudaStreamSynchronize(ws.streamB));

        if (iter >= warmup_runs) {
            v3_gray_h_sum += ws.events.s1A_gray.elapsedMs() + ws.events.s1B_gray.elapsedMs();
            v3_blur_v_sum += ws.events.s1A_blur.elapsedMs() + ws.events.s1B_blur.elapsedMs();
        }
    }

    const double denom = static_cast<double>(timed_runs);
    metrics.v2_gray_ms = v2_gray_sum / denom;
    metrics.v2_blur_ms = v2_blur_sum / denom;
    metrics.v2_total_ms = metrics.v2_gray_ms + metrics.v2_blur_ms;
    metrics.v3_gray_h_ms = v3_gray_h_sum / denom;
    metrics.v3_blur_v_ms = v3_blur_v_sum / denom;
    metrics.v3_total_ms = metrics.v3_gray_h_ms + metrics.v3_blur_v_ms;

    return metrics;
}
