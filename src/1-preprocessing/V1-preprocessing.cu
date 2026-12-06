/**
 * @file V1-preprocessing.cu
 * @brief Triển khai Stage 1 V1 (Basic CUDA): chuyển ảnh xám BT.601 và lọc Gaussian 5x5 (global memory).
 * @authors Nguyễn Tấn Hùng (23122007)
 * @date 2026-12-01
 */

#include "V1-preprocessing.hpp"

#include "cuda_buffer.cuh"
#include "cuda_common.cuh"
#include "flat_image.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

constexpr int kGrayBlockSize = 256;
constexpr int kBlurBlockDim = 16;
constexpr int kGaussianKernelSize = 5;
constexpr int kGaussianRadius = 2;
constexpr double kGaussianSigma = 1.0;

// Phản xạ tọa độ vượt biên theo chuẩn BORDER_REFLECT_101 (gương không lặp điểm biên).
__device__ __forceinline__ int v1_reflect101(int p, int len) {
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

// Giới hạn giá trị nguyên về miền [0, 255] cho ảnh 8-bit.
__device__ __forceinline__ std::uint8_t v1_clamp_u8(long long val) {
    if (val < 0) {
        return 0u;
    }
    if (val > 255) {
        return 255u;
    }
    return static_cast<std::uint8_t>(val);
}

// Khởi tạo ma trận lọc Gaussian 2D 5x5 đã chuẩn hóa tổng trọng số bằng 1.
std::vector<float> createGaussianKernel5x5Float(double sigma = kGaussianSigma) {
    std::vector<double> weights(kGaussianKernelSize * kGaussianKernelSize);
    double sum = 0.0;
    for (int y = -kGaussianRadius; y <= kGaussianRadius; ++y) {
        for (int x = -kGaussianRadius; x <= kGaussianRadius; ++x) {
            const double w = std::exp(-(x * x + y * y) / (2.0 * sigma * sigma));
            weights[(y + kGaussianRadius) * kGaussianKernelSize + (x + kGaussianRadius)] = w;
            sum += w;
        }
    }

    std::vector<float> float_weights(weights.size());
    for (std::size_t i = 0; i < weights.size(); ++i) {
        float_weights[i] = static_cast<float>(weights[i] / sum);
    }
    return float_weights;
}

/**
 * @brief Kernel 1: Chuyển RGB -> Grayscale (ITU-R BT.601), grid 1D (1 thread/pixel, block 256).
 */
__global__ void v1_grayscale_kernel(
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
    d_gray[idx] = v1_clamp_u8(rounded);
}

/**
 * @brief Kernel 2: Lọc Gaussian 2D 5x5 trên ảnh xám (block 2D 16x16, đọc 25 điểm từ global memory).
 */
__global__ void v1_gaussian_blur_2d_kernel(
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
    for (int ky = -kGaussianRadius; ky <= kGaussianRadius; ++ky) {
        const int py = v1_reflect101(y + ky, height);
        const std::size_t row_offset = static_cast<std::size_t>(py) * static_cast<std::size_t>(width);
        const int k_row = (ky + kGaussianRadius) * kGaussianKernelSize;
        for (int kx = -kGaussianRadius; kx <= kGaussianRadius; ++kx) {
            const int px = v1_reflect101(x + kx, width);
            const float w = d_kernel25[k_row + (kx + kGaussianRadius)];
            sum += static_cast<float>(d_gray[row_offset + static_cast<std::size_t>(px)]) * w;
        }
    }

    const std::size_t out_idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
    d_out[out_idx] = v1_clamp_u8(llroundf(sum));
}

/**
 * @brief Kernel 3: Lọc Gaussian 2D 5x5 trên ảnh màu 3 kênh RGB (block 2D 16x16, đọc global memory).
 */
__global__ void v1_gaussian_blur_color_2d_kernel(
    const std::uint8_t* __restrict__ d_rgb,
    std::uint8_t* __restrict__ d_out_rgb,
    const float* __restrict__ d_kernel25,
    int width,
    int height
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    float sum_r = 0.0f;
    float sum_g = 0.0f;
    float sum_b = 0.0f;

    for (int ky = -kGaussianRadius; ky <= kGaussianRadius; ++ky) {
        const int py = v1_reflect101(y + ky, height);
        const std::size_t row_offset = static_cast<std::size_t>(py) * static_cast<std::size_t>(width);
        const int k_row = (ky + kGaussianRadius) * kGaussianKernelSize;
        for (int kx = -kGaussianRadius; kx <= kGaussianRadius; ++kx) {
            const int px = v1_reflect101(x + kx, width);
            const std::size_t base = (row_offset + static_cast<std::size_t>(px)) * 3u;
            const float w = d_kernel25[k_row + (kx + kGaussianRadius)];
            sum_r += static_cast<float>(d_rgb[base + 0u]) * w;
            sum_g += static_cast<float>(d_rgb[base + 1u]) * w;
            sum_b += static_cast<float>(d_rgb[base + 2u]) * w;
        }
    }

    const std::size_t out_base = (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)) * 3u;
    d_out_rgb[out_base + 0u] = v1_clamp_u8(llroundf(sum_r));
    d_out_rgb[out_base + 1u] = v1_clamp_u8(llroundf(sum_g));
    d_out_rgb[out_base + 2u] = v1_clamp_u8(llroundf(sum_b));
}

void accumulateTiming(
    PreprocessingTiming* out_timing,
    double gray_ms,
    double blur_ms,
    double* out_transfer_ms,
    double transfer_ms
) {
    if (out_timing != nullptr) {
        out_timing->grayscale_time_ms += gray_ms;
        out_timing->blur_time_ms += blur_ms;
    }
    if (out_transfer_ms != nullptr) {
        *out_transfer_ms += transfer_ms;
    }
}

} // namespace

// =========================================================================
// Các hàm tự do cấp cao cho Stage 1 V1 (Basic CUDA)
// =========================================================================

Stage1Output V1_grayscale(
    const Stage1Input& input,
    PreprocessingTiming* out_timing,
    double* out_transfer_ms
) {
    const ColorImage& color_img = input.getImage();
    const int width = color_img.getWidth();
    const int height = color_img.getHeight();
    if (width <= 0 || height <= 0 || color_img.empty()) {
        return Stage1Output(GrayImage(), input.getImageId());
    }

    const FlatImage flat_rgb = flattenColorImage(color_img);
    const std::size_t pixel_count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);

    double transfer_ms = 0.0;
    DeviceBuffer<std::uint8_t> d_rgb;
    DeviceBuffer<std::uint8_t> d_gray(pixel_count);
    uploadFlatImage(flat_rgb, d_rgb, transfer_ms);

    CudaEventTimer timer;
    timer.start();
    v1_grayscale_kernel<<<cudaDivUp(static_cast<int>(pixel_count), kGrayBlockSize), kGrayBlockSize>>>(
        d_rgb.data(),
        d_gray.data(),
        static_cast<int>(pixel_count)
    );
    CUDA_CHECK_LAST_KERNEL();
    const double gray_ms = timer.stopMs();

    const FlatImage flat_gray = downloadToFlatImage(d_gray, width, height, 1, transfer_ms);
    accumulateTiming(out_timing, gray_ms, 0.0, out_transfer_ms, transfer_ms);

    return Stage1Output(unflattenToGrayImage(flat_gray), input.getImageId());
}

Stage1Output V1_blur(
    const Stage1Output& input,
    PreprocessingTiming* out_timing,
    double* out_transfer_ms
) {
    const GrayImage& gray_img = input.getGrayImage();
    const int width = gray_img.getWidth();
    const int height = gray_img.getHeight();
    if (width <= 0 || height <= 0 || gray_img.empty()) {
        return Stage1Output(GrayImage(), input.getImageId());
    }

    const FlatImage flat_gray = flattenGrayImage(gray_img);
    const std::vector<float> h_kernel = createGaussianKernel5x5Float();
    const std::size_t pixel_count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);

    double transfer_ms = 0.0;
    DeviceBuffer<std::uint8_t> d_gray;
    DeviceBuffer<std::uint8_t> d_blur(pixel_count);
    DeviceBuffer<float> d_kernel25;
    uploadFlatImage(flat_gray, d_gray, transfer_ms);
    d_kernel25.copyFromHost(h_kernel.data(), h_kernel.size(), transfer_ms);

    const dim3 block(kBlurBlockDim, kBlurBlockDim);
    const dim3 grid(cudaDivUp(width, kBlurBlockDim), cudaDivUp(height, kBlurBlockDim));

    CudaEventTimer timer;
    timer.start();
    v1_gaussian_blur_2d_kernel<<<grid, block>>>(
        d_gray.data(),
        d_blur.data(),
        d_kernel25.data(),
        width,
        height
    );
    CUDA_CHECK_LAST_KERNEL();
    const double blur_ms = timer.stopMs();

    const FlatImage flat_blur = downloadToFlatImage(d_blur, width, height, 1, transfer_ms);
    accumulateTiming(out_timing, 0.0, blur_ms, out_transfer_ms, transfer_ms);

    return Stage1Output(unflattenToGrayImage(flat_blur), input.getImageId());
}

// Chạy pipeline Stage 1 V1 chuẩn: H2D RGB -> Grayscale -> Gaussian Blur 5x5 -> D2H ảnh đã làm mượt.
Stage1Output V1_grayscaleThenBlur(
    const Stage1Input& input,
    PreprocessingTiming* out_timing,
    double* out_transfer_ms
) {
    const ColorImage& color_img = input.getImage();
    const int width = color_img.getWidth();
    const int height = color_img.getHeight();
    if (width <= 0 || height <= 0 || color_img.empty()) {
        return Stage1Output(GrayImage(), input.getImageId());
    }

    const FlatImage flat_rgb = flattenColorImage(color_img);
    const std::vector<float> h_kernel = createGaussianKernel5x5Float();
    const std::size_t pixel_count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);

    double transfer_ms = 0.0;
    DeviceBuffer<std::uint8_t> d_rgb;
    DeviceBuffer<std::uint8_t> d_gray(pixel_count);
    DeviceBuffer<std::uint8_t> d_blur(pixel_count);
    DeviceBuffer<float> d_kernel25;
    uploadFlatImage(flat_rgb, d_rgb, transfer_ms);
    d_kernel25.copyFromHost(h_kernel.data(), h_kernel.size(), transfer_ms);

    CudaEventTimer gray_timer;
    gray_timer.start();
    v1_grayscale_kernel<<<cudaDivUp(static_cast<int>(pixel_count), kGrayBlockSize), kGrayBlockSize>>>(
        d_rgb.data(),
        d_gray.data(),
        static_cast<int>(pixel_count)
    );
    CUDA_CHECK_LAST_KERNEL();
    const double gray_ms = gray_timer.stopMs();

    const dim3 block(kBlurBlockDim, kBlurBlockDim);
    const dim3 grid(cudaDivUp(width, kBlurBlockDim), cudaDivUp(height, kBlurBlockDim));

    CudaEventTimer blur_timer;
    blur_timer.start();
    v1_gaussian_blur_2d_kernel<<<grid, block>>>(
        d_gray.data(),
        d_blur.data(),
        d_kernel25.data(),
        width,
        height
    );
    CUDA_CHECK_LAST_KERNEL();
    const double blur_ms = blur_timer.stopMs();

    const FlatImage flat_blur = downloadToFlatImage(d_blur, width, height, 1, transfer_ms);
    accumulateTiming(out_timing, gray_ms, blur_ms, out_transfer_ms, transfer_ms);

    return Stage1Output(unflattenToGrayImage(flat_blur), input.getImageId());
}

Stage1Output V1_blur(
    const Stage1Input& input,
    PreprocessingTiming* out_timing,
    double* out_transfer_ms
) {
    const ColorImage& color_img = input.getImage();
    const int width = color_img.getWidth();
    const int height = color_img.getHeight();
    if (width <= 0 || height <= 0 || color_img.empty()) {
        return Stage1Output(GrayImage(), input.getImageId());
    }

    const FlatImage flat_rgb = flattenColorImage(color_img);
    const std::vector<float> h_kernel = createGaussianKernel5x5Float();
    const std::size_t pixel_count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);

    double transfer_ms = 0.0;
    DeviceBuffer<std::uint8_t> d_rgb;
    DeviceBuffer<std::uint8_t> d_blur_rgb(pixel_count * 3u);
    DeviceBuffer<std::uint8_t> d_gray(pixel_count);
    DeviceBuffer<float> d_kernel25;
    uploadFlatImage(flat_rgb, d_rgb, transfer_ms);
    d_kernel25.copyFromHost(h_kernel.data(), h_kernel.size(), transfer_ms);

    const dim3 block(kBlurBlockDim, kBlurBlockDim);
    const dim3 grid(cudaDivUp(width, kBlurBlockDim), cudaDivUp(height, kBlurBlockDim));

    CudaEventTimer blur_timer;
    blur_timer.start();
    v1_gaussian_blur_color_2d_kernel<<<grid, block>>>(
        d_rgb.data(),
        d_blur_rgb.data(),
        d_kernel25.data(),
        width,
        height
    );
    CUDA_CHECK_LAST_KERNEL();
    const double blur_ms = blur_timer.stopMs();

    CudaEventTimer gray_timer;
    gray_timer.start();
    v1_grayscale_kernel<<<cudaDivUp(static_cast<int>(pixel_count), kGrayBlockSize), kGrayBlockSize>>>(
        d_blur_rgb.data(),
        d_gray.data(),
        static_cast<int>(pixel_count)
    );
    CUDA_CHECK_LAST_KERNEL();
    const double gray_ms = gray_timer.stopMs();

    const FlatImage flat_gray = downloadToFlatImage(d_gray, width, height, 1, transfer_ms);
    accumulateTiming(out_timing, gray_ms, blur_ms, out_transfer_ms, transfer_ms);

    return Stage1Output(unflattenToGrayImage(flat_gray), input.getImageId());
}

Stage1Output V1_blurThenGrayscale(
    const Stage1Input& input,
    PreprocessingTiming* out_timing,
    double* out_transfer_ms
) {
    return V1_blur(input, out_timing, out_transfer_ms);
}

// =========================================================================
// Triển khai V1PreprocessingController
// =========================================================================

V1PreprocessingController::V1PreprocessingController() = default;

V1PreprocessingController::~V1PreprocessingController() = default;

const PreprocessingTiming& V1PreprocessingController::getTiming() const {
    return m_timing;
}

void V1PreprocessingController::setTiming(const PreprocessingTiming& timing) {
    m_timing = timing;
}

double V1PreprocessingController::getGrayscaleTime() const {
    return m_timing.grayscale_time_ms;
}

double V1PreprocessingController::getBlurTime() const {
    return m_timing.blur_time_ms;
}

double V1PreprocessingController::getTotalTime() const {
    return m_timing.grayscale_time_ms + m_timing.blur_time_ms;
}

double V1PreprocessingController::getTransferTime() const {
    return m_transfer_time_ms;
}

void V1PreprocessingController::resetTiming() {
    m_timing = PreprocessingTiming{};
    m_transfer_time_ms = 0.0;
}

std::string V1PreprocessingController::getName() const {
    return "V1PreprocessingController";
}

double V1PreprocessingController::getExecutionTime() const {
    return getTotalTime();
}

Output* V1PreprocessingController::execute(const Input* input) const {
    if (!input) {
        return nullptr;
    }
    const auto* stage1_input = dynamic_cast<const Stage1Input*>(input);
    if (!stage1_input) {
        return nullptr;
    }

    auto* non_const_this = const_cast<V1PreprocessingController*>(this);
    Stage1Output result = non_const_this->V1_grayscaleThenBlur(*stage1_input);
    return new Stage1Output(result);
}

Stage1Output V1PreprocessingController::V1_grayscale(const Stage1Input& input) {
    return ::V1_grayscale(input, &m_timing, &m_transfer_time_ms);
}

Stage1Output V1PreprocessingController::V1_blur(const Stage1Output& input) {
    return ::V1_blur(input, &m_timing, &m_transfer_time_ms);
}

Stage1Output V1PreprocessingController::V1_blur(const Stage1Input& input) {
    return ::V1_blur(input, &m_timing, &m_transfer_time_ms);
}

Stage1Output V1PreprocessingController::V1_grayscaleThenBlur(const Stage1Input& input) {
    return ::V1_grayscaleThenBlur(input, &m_timing, &m_transfer_time_ms);
}

Stage1Output V1PreprocessingController::V1_blurThenGrayscale(const Stage1Input& input) {
    return ::V1_blurThenGrayscale(input, &m_timing, &m_transfer_time_ms);
}
