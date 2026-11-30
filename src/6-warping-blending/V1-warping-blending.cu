/**
 * @file V1-warping-blending.cu
 * @brief Stage 6 V1 (Basic CUDA) inverse bilinear warping and feather blending.
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-11-30
 *
 * Exactness note: nvcc contracts a*b + c into a fused multiply-add by default, while the V0 CPU
 * code does not. To keep every pixel bit-identical to V0, this file is compiled with
 * --fmad=false (set in CMakeLists.txt) and the kernels keep the same expression order as V0.
 */

#include "V1-warping-blending.hpp"

#include "cuda_buffer.cuh"
#include "cuda_common.cuh"
#include "flat_image.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kWarpBlockDim = 16;     // 16 x 16 = 256 threads per block for the 2D warp kernel
constexpr int kLinearBlockSize = 256; // threads per block for the 1D kernels
constexpr int kMaxGridDimY = 65535;   // CUDA limit for gridDim.y

/// 3x3 matrix passed to kernels by value (row-major, same layout as HomographyMatrix::data).
struct V1Mat3 {
    double m[9];
};
static_assert(sizeof(V1Mat3) == 9 * sizeof(double), "V1Mat3 must be a tightly packed 3x3 double matrix");

// =========================================================================
// Host part: duplicated from V0-warping.cpp (file-static there), same logic and messages
// =========================================================================

using Clock = std::chrono::steady_clock;

double V1__warping_blending_elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Removes errors of a few ULP near an integer before floor/ceil.
double V1__warping_blending_snap_near_integer(double value) {
    const double nearest = std::round(value);
    const double tolerance = 16 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(value));
    return std::abs(value - nearest) <= tolerance ? nearest : value;
}

void V1__warping_blending_validate_image(const ColorImage& image) {
    if (image.width <= 0 || image.height <= 0 || image.channels != 3 ||
        image.data.size() != static_cast<std::size_t>(image.height)) {
        throw std::invalid_argument("Anh mau phai co kich thuoc hop le va 3 kenh RGB");
    }

    for (const auto& row : image.data) {
        if (row.size() != static_cast<std::size_t>(image.width) * 3) {
            throw std::invalid_argument("Bo dem anh mau khong khop kich thuoc");
        }
    }
}

// Normalizes H by its largest element and computes H^-1 with the adjugate matrix.
HomographyMatrix V1__warping_blending_checked_matrix(const HomographyMatrix& input, HomographyMatrix& inverse) {
    HomographyMatrix h = input;
    double scale = 0.0;
    for (double value : h.data) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Homography chua NaN hoac Inf");
        }
        scale = std::max(scale, std::abs(value));
    }

    if (scale == 0.0) {
        throw std::invalid_argument("Homography bang khong");
    }
    for (double& value : h.data) {
        value /= scale;
    }

    const auto& a = h.data;
    auto& b = inverse.data;
    b = {
        a[4] * a[8] - a[5] * a[7], a[2] * a[7] - a[1] * a[8], a[1] * a[5] - a[2] * a[4],
        a[5] * a[6] - a[3] * a[8], a[0] * a[8] - a[2] * a[6], a[2] * a[3] - a[0] * a[5],
        a[3] * a[7] - a[4] * a[6], a[1] * a[6] - a[0] * a[7], a[0] * a[4] - a[1] * a[3]
    };

    const double det = a[0] * b[0] + a[1] * b[3] + a[2] * b[6];
    const double magnitude = std::abs(a[0] * b[0]) + std::abs(a[1] * b[3]) + std::abs(a[2] * b[6]);
    if (det == 0.0 || std::abs(det) <= 1e-12 * magnitude) {
        throw std::invalid_argument("Homography suy bien hoac gan suy bien");
    }

    for (double& value : b) {
        value /= det;
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Nghich dao homography khong huu han");
        }
    }
    return h;
}

V1Mat3 V1__warping_blending_to_mat3(const HomographyMatrix& matrix) {
    V1Mat3 out;
    for (std::size_t i = 0; i < 9; ++i) {
        out.m[i] = matrix.data[i];
    }
    return out;
}

/// Number of 1D blocks needed for n items; refuses counts the launch configuration cannot hold.
int V1__warping_blending_linear_blocks(std::size_t n) {
    const std::size_t blocks = (n + kLinearBlockSize - 1) / kLinearBlockSize;
    if (blocks > static_cast<std::size_t>(INT_MAX)) {
        throw std::length_error("V1_warping_blending: too many pixels for a 1D grid");
    }
    return static_cast<int>(blocks);
}

// =========================================================================
// Kernels
// =========================================================================

/**
 * @brief Inverse bilinear warp, 1 thread per canvas pixel (2D grid of 16x16 blocks).
 *
 * Exact port of V0 warpImage: canvas pixel (x, y) -> coordinate in A's frame -> source coordinate via
 * the inverse homography -> bilinear sample of the 4 neighbours. Pixels that fall outside the source
 * image write RGB = 0 and mask = 0; valid pixels write mask = 255 (even if their color is black).
 * Every thread writes all of its outputs, so the output buffers need no memset.
 */
__global__ void v1_warp_bilinear_kernel(
    const std::uint8_t* __restrict__ d_src,
    int src_w,
    int src_h,
    V1Mat3 inv,
    int origin_x,
    int origin_y,
    int canvas_w,
    int canvas_h,
    std::uint8_t* __restrict__ d_out,
    std::uint8_t* __restrict__ d_mask
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= canvas_w || y >= canvas_h) {
        return;
    }
    const std::size_t pixel = static_cast<std::size_t>(y) * canvas_w + x;

    // Default result: invalid pixel (black, mask 0).
    d_out[3 * pixel + 0] = 0;
    d_out[3 * pixel + 1] = 0;
    d_out[3 * pixel + 2] = 0;
    d_mask[pixel] = 0;

    // Canvas index -> A's coordinate frame, then project back to the source image.
    const double ax = double(x) + origin_x;
    const double ay = double(y) + origin_y;
    const double w = inv.m[6] * ax + inv.m[7] * ay + inv.m[8];
    if (!isfinite(w) || fabs(w) < 1e-12) {
        return;
    }

    double sx = (inv.m[0] * ax + inv.m[1] * ay + inv.m[2]) / w;
    double sy = (inv.m[3] * ax + inv.m[4] * ay + inv.m[5]) / w;

    // Small tolerance keeps border pixels when the inverse has rounding error.
    constexpr double tolerance = 1e-7;
    if (!isfinite(sx) || !isfinite(sy) ||
        sx < -tolerance || sy < -tolerance ||
        sx > src_w - 1.0 + tolerance || sy > src_h - 1.0 + tolerance) {
        return;
    }

    // Clamp to the image, then find the 4 neighbours for bilinear interpolation.
    const double max_x = src_w - 1.0;
    const double max_y = src_h - 1.0;
    sx = sx < 0.0 ? 0.0 : (sx > max_x ? max_x : sx);
    sy = sy < 0.0 ? 0.0 : (sy > max_y ? max_y : sy);
    const int x0 = static_cast<int>(floor(sx));
    const int y0 = static_cast<int>(floor(sy));
    const int x1 = min(x0 + 1, src_w - 1);
    const int y1 = min(y0 + 1, src_h - 1);
    const double dx = sx - x0;
    const double dy = sy - y0;

    // Row start offsets in bytes (size_t: large source images can exceed 2^31 bytes).
    const std::size_t row0 = static_cast<std::size_t>(y0) * src_w;
    const std::size_t row1 = static_cast<std::size_t>(y1) * src_w;

    // Interpolate the three RGB channels independently.
    for (int c = 0; c < 3; ++c) {
        const double top = (1 - dx) * d_src[3 * (row0 + x0) + c] + dx * d_src[3 * (row0 + x1) + c];
        const double bottom = (1 - dx) * d_src[3 * (row1 + x0) + c] + dx * d_src[3 * (row1 + x1) + c];
        d_out[3 * pixel + c] = static_cast<std::uint8_t>(llround((1 - dy) * top + dy * bottom));
    }
    d_mask[pixel] = 255;
}

/**
 * @brief Distance transform, step 1 of 2: horizontal pass, 1 thread per row.
 *
 * Start value g(x) = 0 for an invalid pixel, otherwise the distance to the left/right canvas border
 * min(x + 1, W - x). A forward then a backward sweep (d = min(d, d_neighbour + 1)) propagates the
 * distance to the nearest invalid pixel or border along the row.
 */
__global__ void v1_dist_transform_rows_kernel(
    const std::uint8_t* __restrict__ d_mask,
    int w,
    int h,
    int* __restrict__ d_dist
) {
    const std::size_t y = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (y >= static_cast<std::size_t>(h)) {
        return;
    }
    const std::size_t base = y * w;

    // Forward sweep (left to right).
    int prev = 0;
    for (int x = 0; x < w; ++x) {
        int d = (d_mask[base + x] == 0) ? 0 : min(x + 1, w - x);
        if (x > 0) {
            d = min(d, prev + 1);
        }
        d_dist[base + x] = d;
        prev = d;
    }

    // Backward sweep (right to left), in place.
    int next = d_dist[base + w - 1];
    for (int x = w - 2; x >= 0; --x) {
        const int d = min(d_dist[base + x], next + 1);
        d_dist[base + x] = d;
        next = d;
    }
}

/**
 * @brief Distance transform, step 2 of 2: vertical pass, 1 thread per column (in place).
 *
 * Combines the row result with the distance to the top/bottom canvas border,
 * h(y) = (dist == 0) ? 0 : min(dist, y + 1, H - y), then sweeps down and up the column.
 * Together with the row pass this equals V0's two-pass raster transform exactly (integer arithmetic).
 */
__global__ void v1_dist_transform_cols_kernel(
    int w,
    int h,
    int* __restrict__ d_dist
) {
    const std::size_t x = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (x >= static_cast<std::size_t>(w)) {
        return;
    }

    // Forward sweep (top to bottom).
    int prev = 0;
    for (int y = 0; y < h; ++y) {
        const std::size_t i = static_cast<std::size_t>(y) * w + x;
        int d = d_dist[i];
        if (d != 0) {
            d = min(d, min(y + 1, h - y));
        }
        if (y > 0) {
            d = min(d, prev + 1);
        }
        d_dist[i] = d;
        prev = d;
    }

    // Backward sweep (bottom to top).
    int next = d_dist[static_cast<std::size_t>(h - 1) * w + x];
    for (int y = h - 2; y >= 0; --y) {
        const std::size_t i = static_cast<std::size_t>(y) * w + x;
        const int d = min(d_dist[i], next + 1);
        d_dist[i] = d;
        next = d;
    }
}

/**
 * @brief Feather blend, 1 thread per canvas pixel: (wa * A + wb * B) / (wa + wb) per channel.
 *
 * wa / wb are the distance-to-edge weights of A and B. If both are 0 the pixel is outside both images
 * and stays black. If only one weight is positive the formula returns that image's color.
 */
__global__ void v1_feather_blend_kernel(
    const std::uint8_t* __restrict__ d_a,
    const std::uint8_t* __restrict__ d_b,
    const int* __restrict__ d_dist_a,
    const int* __restrict__ d_dist_b,
    std::size_t pixel_count,
    std::uint8_t* __restrict__ d_out
) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pixel_count) {
        return;
    }

    const double wa = d_dist_a[i];
    const double wb = d_dist_b[i];
    if (wa + wb == 0.0) {
        d_out[3 * i + 0] = 0;
        d_out[3 * i + 1] = 0;
        d_out[3 * i + 2] = 0;
        return;
    }

    for (int c = 0; c < 3; ++c) {
        const double value = (wa * d_a[3 * i + c] + wb * d_b[3 * i + c]) / (wa + wb);
        d_out[3 * i + c] = static_cast<std::uint8_t>(llround(value));
    }
}

/// Runs the row pass then the column pass of the distance transform for one mask.
void V1__warping_blending_launch_dist_transform(
    const DeviceBuffer<std::uint8_t>& d_mask,
    int w,
    int h,
    DeviceBuffer<int>& d_dist
) {
    v1_dist_transform_rows_kernel<<<V1__warping_blending_linear_blocks(static_cast<std::size_t>(h)),
                                    kLinearBlockSize>>>(d_mask.data(), w, h, d_dist.data());
    CUDA_CHECK_LAST_KERNEL();
    v1_dist_transform_cols_kernel<<<V1__warping_blending_linear_blocks(static_cast<std::size_t>(w)),
                                    kLinearBlockSize>>>(w, h, d_dist.data());
    CUDA_CHECK_LAST_KERNEL();
}

/// Launches the inverse warp of one source image onto the canvas.
void V1__warping_blending_launch_warp(
    const DeviceBuffer<std::uint8_t>& d_src,
    const ColorImage& src,
    const HomographyMatrix& inverse,
    int origin_x,
    int origin_y,
    int canvas_w,
    int canvas_h,
    DeviceBuffer<std::uint8_t>& d_out,
    DeviceBuffer<std::uint8_t>& d_mask
) {
    const dim3 block(kWarpBlockDim, kWarpBlockDim);
    const dim3 grid(static_cast<unsigned>(cudaDivUp(canvas_w, kWarpBlockDim)),
                    static_cast<unsigned>(cudaDivUp(canvas_h, kWarpBlockDim)));
    v1_warp_bilinear_kernel<<<grid, block>>>(
        d_src.data(), src.width, src.height, V1__warping_blending_to_mat3(inverse),
        origin_x, origin_y, canvas_w, canvas_h, d_out.data(), d_mask.data());
    CUDA_CHECK_LAST_KERNEL();
}

} // namespace

Stage6Output V1_warping_blending(
    const Stage6Input& input,
    const WarpingBlendingConfig& config,
    double* out_transfer_ms,
    bool keep_intermediates
) {
    const auto start = Clock::now();

    // Step 1 (host, same as V0): validate inputs, normalize H, compute H^-1.
    V1__warping_blending_validate_image(input.image_a);
    V1__warping_blending_validate_image(input.image_b);
    if (config.max_canvas_pixels == 0) {
        throw std::invalid_argument("max_canvas_pixels phai duong");
    }

    HomographyMatrix inverse;
    const HomographyMatrix h = V1__warping_blending_checked_matrix(input.homography, inverse);

    // Step 2 (host, same as V0): canvas covers A and the four projected corners of B.
    const double bx = input.image_b.width - 1.0;
    const double by = input.image_b.height - 1.0;
    const std::array<std::array<double, 2>, 4> corners = {{{0, 0}, {bx, 0}, {bx, by}, {0, by}}};
    double min_x = 0.0, min_y = 0.0;
    double max_x = input.image_a.width - 1.0;
    double max_y = input.image_a.height - 1.0;
    double first_w = 0.0;

    for (const auto& corner : corners) {
        const double x = corner[0], y = corner[1];
        const double w = h.data[6] * x + h.data[7] * y + h.data[8];

        // w is linear over the rectangle; a sign change means the horizon crosses the image.
        if (std::abs(w) < 1e-12 || (first_w != 0.0 && std::signbit(w) != std::signbit(first_w))) {
            throw std::invalid_argument("Homography dua anh qua vo cuc");
        }
        first_w = w;

        const double px = (h.data[0] * x + h.data[1] * y + h.data[2]) / w;
        const double py = (h.data[3] * x + h.data[4] * y + h.data[5]) / w;
        if (!std::isfinite(px) || !std::isfinite(py)) {
            throw std::invalid_argument("Goc anh sau bien doi khong huu han");
        }
        min_x = std::min(min_x, px);
        min_y = std::min(min_y, py);
        max_x = std::max(max_x, px);
        max_y = std::max(max_y, py);
    }

    min_x = std::floor(V1__warping_blending_snap_near_integer(min_x));
    min_y = std::floor(V1__warping_blending_snap_near_integer(min_y));
    const double width = std::ceil(V1__warping_blending_snap_near_integer(max_x)) - min_x + 1;
    const double height = std::ceil(V1__warping_blending_snap_near_integer(max_y)) - min_y + 1;
    const double int_max = std::numeric_limits<int>::max();
    if (min_x < -int_max || min_y < -int_max || width > int_max / 3 || height > int_max ||
        width * height > static_cast<double>(config.max_canvas_pixels)) {
        throw std::invalid_argument("Canvas vuot gioi han cau hinh");
    }

    Stage6Output out;
    out.origin_x = static_cast<int>(min_x);
    out.origin_y = static_cast<int>(min_y);
    out.translation.data[2] = -min_x;
    out.translation.data[5] = -min_y;
    out.timing.canvas_ms = V1__warping_blending_elapsed(start);

    const int canvas_w = static_cast<int>(width);
    const int canvas_h = static_cast<int>(height);
    const std::size_t pixel_count = static_cast<std::size_t>(canvas_w) * static_cast<std::size_t>(canvas_h);

    // The 2D warp grid is limited to 65535 blocks in y.
    if (cudaDivUp(canvas_h, kWarpBlockDim) > kMaxGridDimY) {
        throw std::length_error("V1_warping_blending: canvas height exceeds the CUDA 2D grid limit");
    }

    // Step 3: flatten both images and upload them (transfers are not part of the kernel timing).
    double transfer_ms = 0.0;
    const FlatImage flat_a = flattenColorImage(input.image_a);
    const FlatImage flat_b = flattenColorImage(input.image_b);
    DeviceBuffer<std::uint8_t> d_src_a, d_src_b;
    uploadFlatImage(flat_a, d_src_a, transfer_ms);
    uploadFlatImage(flat_b, d_src_b, transfer_ms);

    // Output buffers (every kernel thread writes its own outputs, so no memset is needed).
    DeviceBuffer<std::uint8_t> d_warped_a(pixel_count * 3), d_warped_b(pixel_count * 3);
    DeviceBuffer<std::uint8_t> d_mask_a(pixel_count), d_mask_b(pixel_count);
    DeviceBuffer<int> d_dist_a(pixel_count), d_dist_b(pixel_count);
    DeviceBuffer<std::uint8_t> d_pano(pixel_count * 3);

    // Step 4: warp A with the identity and B with H^-1.
    CudaEventTimer warp_timer;
    warp_timer.start();
    V1__warping_blending_launch_warp(d_src_a, input.image_a, HomographyMatrix{}, out.origin_x, out.origin_y,
                                     canvas_w, canvas_h, d_warped_a, d_mask_a);
    V1__warping_blending_launch_warp(d_src_b, input.image_b, inverse, out.origin_x, out.origin_y,
                                     canvas_w, canvas_h, d_warped_b, d_mask_b);
    out.timing.warping_ms = warp_timer.stopMs();

    // Step 5: distance transform of both masks, then feather blend.
    CudaEventTimer blend_timer;
    blend_timer.start();
    V1__warping_blending_launch_dist_transform(d_mask_a, canvas_w, canvas_h, d_dist_a);
    V1__warping_blending_launch_dist_transform(d_mask_b, canvas_w, canvas_h, d_dist_b);
    v1_feather_blend_kernel<<<V1__warping_blending_linear_blocks(pixel_count), kLinearBlockSize>>>(
        d_warped_a.data(), d_warped_b.data(), d_dist_a.data(), d_dist_b.data(), pixel_count, d_pano.data());
    CUDA_CHECK_LAST_KERNEL();
    out.timing.blending_ms = blend_timer.stopMs();

    // Step 6: download the panorama (and the intermediates only when requested).
    out.panorama = unflattenToColorImage(downloadToFlatImage(d_pano, canvas_w, canvas_h, 3, transfer_ms));
    if (keep_intermediates) {
        out.warped_a = unflattenToColorImage(downloadToFlatImage(d_warped_a, canvas_w, canvas_h, 3, transfer_ms));
        out.warped_b = unflattenToColorImage(downloadToFlatImage(d_warped_b, canvas_w, canvas_h, 3, transfer_ms));
        out.mask_a = unflattenToGrayImage(downloadToFlatImage(d_mask_a, canvas_w, canvas_h, 1, transfer_ms));
        out.mask_b = unflattenToGrayImage(downloadToFlatImage(d_mask_b, canvas_w, canvas_h, 1, transfer_ms));
    }
    if (out_transfer_ms != nullptr) {
        *out_transfer_ms += transfer_ms;
    }

    out.timing.total_ms = out.timing.canvas_ms + out.timing.warping_ms + out.timing.blending_ms;
    return out;
}

std::vector<int> V1__warping_blending_edge_distances(const GrayImage& mask, double* out_transfer_ms) {
    if (mask.width <= 0 || mask.height <= 0 || mask.channels != 1 ||
        mask.data.size() != static_cast<std::size_t>(mask.height)) {
        throw std::invalid_argument("Mask khong hop le");
    }

    const std::size_t count = static_cast<std::size_t>(mask.width) * static_cast<std::size_t>(mask.height);
    double transfer_ms = 0.0;
    DeviceBuffer<std::uint8_t> d_mask;
    uploadFlatImage(flattenGrayImage(mask), d_mask, transfer_ms);
    DeviceBuffer<int> d_dist(count);

    V1__warping_blending_launch_dist_transform(d_mask, mask.width, mask.height, d_dist);

    std::vector<int> result(count);
    d_dist.copyToHost(result.data(), count, transfer_ms);
    if (out_transfer_ms != nullptr) {
        *out_transfer_ms += transfer_ms;
    }
    return result;
}
