/**
 * @file V2-warping-blending.cu
 * @brief Triển khai Stage 6 V2 trên VRAM: chạy song song 2 streams (Ảnh A & Ảnh B) với 4-chunk async D2H.
 *        Biên dịch với --fmad=false trong CMakeLists.txt để giữ kết quả bit-exact 100% với V0/V1.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-02
 */

#include "V2-device-stages.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {

constexpr int kV2WarpBlockDim = 16;
constexpr int kV2LinearBlockSize = 256;
constexpr int kV2MaxGridDimY = 65535;

struct V2Mat3 {
    double m[9];
};
static_assert(sizeof(V2Mat3) == 9 * sizeof(double), "V2Mat3 must be a tightly packed 3x3 double matrix");

// Làm tròn sát số nguyên khi sai lệch rất nhỏ để khớp tọa độ biên canvas với V0/V1.
double v2_wb_snap_near_integer(double value) {
    const double nearest = std::round(value);
    const double tolerance =
        16.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(value));
    return std::abs(value - nearest) <= tolerance ? nearest : value;
}

HomographyMatrix v2_wb_checked_matrix(const HomographyMatrix& input, HomographyMatrix& inverse) {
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
    const double magnitude =
        std::abs(a[0] * b[0]) + std::abs(a[1] * b[3]) + std::abs(a[2] * b[6]);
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

V2Mat3 v2_wb_to_mat3(const HomographyMatrix& matrix) {
    V2Mat3 out;
    for (std::size_t i = 0; i < 9; ++i) {
        out.m[i] = matrix.data[i];
    }
    return out;
}

int v2_wb_linear_blocks(std::size_t n) {
    const std::size_t blocks = (n + kV2LinearBlockSize - 1u) / kV2LinearBlockSize;
    if (blocks > static_cast<std::size_t>(INT_MAX)) {
        throw std::length_error("V2 Stage 6: too many pixels for a 1D grid");
    }
    return static_cast<int>(blocks);
}

// =========================================================================
// STAGE 6 KERNELS (Giữ nguyên thứ tự phép toán V1/V0 với --fmad=false)
// =========================================================================

/**
 * @brief Kernel biến đổi ngược (Inverse Bilinear Warping, block 16x16): chiếu ngược từng pixel canvas
 *        về ảnh nguồn, nội suy song tuyến RGB và sinh mask hợp lệ (1 thread/pixel).
 */
__global__ void v2_warp_bilinear_kernel(
    const std::uint8_t* __restrict__ d_src,
    int src_w,
    int src_h,
    V2Mat3 inv,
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

    d_out[3 * pixel + 0] = 0;
    d_out[3 * pixel + 1] = 0;
    d_out[3 * pixel + 2] = 0;
    d_mask[pixel] = 0;

    const double ax = double(x) + origin_x;
    const double ay = double(y) + origin_y;
    const double w = inv.m[6] * ax + inv.m[7] * ay + inv.m[8];
    if (!isfinite(w) || fabs(w) < 1e-12) {
        return;
    }

    double sx = (inv.m[0] * ax + inv.m[1] * ay + inv.m[2]) / w;
    double sy = (inv.m[3] * ax + inv.m[4] * ay + inv.m[5]) / w;

    constexpr double tolerance = 1e-7;
    if (!isfinite(sx) || !isfinite(sy) ||
        sx < -tolerance || sy < -tolerance ||
        sx > src_w - 1.0 + tolerance || sy > src_h - 1.0 + tolerance) {
        return;
    }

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

    const std::size_t row0 = static_cast<std::size_t>(y0) * src_w;
    const std::size_t row1 = static_cast<std::size_t>(y1) * src_w;

    for (int c = 0; c < 3; ++c) {
        const double top =
            (1 - dx) * d_src[3 * (row0 + x0) + c] + dx * d_src[3 * (row0 + x1) + c];
        const double bottom =
            (1 - dx) * d_src[3 * (row1 + x0) + c] + dx * d_src[3 * (row1 + x1) + c];
        d_out[3 * pixel + c] = static_cast<std::uint8_t>(llround((1 - dy) * top + dy * bottom));
    }
    d_mask[pixel] = 255;
}

// Kernel Distance Transform L1 pha 1 (quét theo hàng, 1 thread/row): lan truyền khoảng cách trái->phải và phải->trái.
__global__ void v2_dist_transform_rows_kernel(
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

    int prev = 0;
    for (int x = 0; x < w; ++x) {
        int d = (d_mask[base + x] == 0) ? 0 : min(x + 1, w - x);
        if (x > 0) {
            d = min(d, prev + 1);
        }
        d_dist[base + x] = d;
        prev = d;
    }

    int next = d_dist[base + w - 1];
    for (int x = w - 2; x >= 0; --x) {
        const int d = min(d_dist[base + x], next + 1);
        d_dist[base + x] = d;
        next = d;
    }
}

// Kernel Distance Transform L1 pha 2 (quét theo cột, 1 thread/col): lan truyền khoảng cách trên->dưới và dưới->trên.
__global__ void v2_dist_transform_cols_kernel(
    int w,
    int h,
    int* __restrict__ d_dist
) {
    const std::size_t x = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (x >= static_cast<std::size_t>(w)) {
        return;
    }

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

    int next = d_dist[static_cast<std::size_t>(h - 1) * w + x];
    for (int y = h - 2; y >= 0; --y) {
        const std::size_t i = static_cast<std::size_t>(y) * w + x;
        const int d = min(d_dist[i], next + 1);
        d_dist[i] = d;
        next = d;
    }
}

// Kernel Feather Blending (block 16x16): trộn mượt vùng chồng lấp theo trọng số khoảng cách L1 tới biên (wa, wb).
__global__ void v2_feather_blend_kernel(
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

} // namespace

// =========================================================================
// CÁC HÀM CÔNG KHAI STAGE 6 V2
// =========================================================================

// Tính kích thước khung canvas chung và ma trận nghịch đảo H^-1 trên host (từ chối an toàn nếu w <= 0 hoặc canvas vượt ngưỡng).
V2CanvasSpec V2_stage6_compute_canvas(
    int width_a,
    int height_a,
    int width_b,
    int height_b,
    const HomographyMatrix& homography,
    const WarpingBlendingConfig& cfg
) {
    const auto start = std::chrono::steady_clock::now();

    if (width_a <= 0 || height_a <= 0 || width_b <= 0 || height_b <= 0) {
        throw std::invalid_argument("Anh mau phai co kich thuoc hop le va 3 kenh RGB");
    }
    if (cfg.max_canvas_pixels == 0) {
        throw std::invalid_argument("max_canvas_pixels phai duong");
    }

    HomographyMatrix inverse;
    const HomographyMatrix h = v2_wb_checked_matrix(homography, inverse);

    const double bx = width_b - 1.0;
    const double by = height_b - 1.0;
    const std::array<std::array<double, 2>, 4> corners = {{{0, 0}, {bx, 0}, {bx, by}, {0, by}}};
    double min_x = 0.0;
    double min_y = 0.0;
    double max_x = width_a - 1.0;
    double max_y = height_a - 1.0;
    double first_w = 0.0;

    for (const auto& corner : corners) {
        const double x = corner[0];
        const double y = corner[1];
        const double w = h.data[6] * x + h.data[7] * y + h.data[8];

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

    min_x = std::floor(v2_wb_snap_near_integer(min_x));
    min_y = std::floor(v2_wb_snap_near_integer(min_y));
    const double width = std::ceil(v2_wb_snap_near_integer(max_x)) - min_x + 1.0;
    const double height = std::ceil(v2_wb_snap_near_integer(max_y)) - min_y + 1.0;
    const double int_max = static_cast<double>(std::numeric_limits<int>::max());
    if (min_x < -int_max || min_y < -int_max || width > int_max / 3.0 || height > int_max ||
        width * height > static_cast<double>(cfg.max_canvas_pixels)) {
        throw std::invalid_argument("Canvas vuot gioi han cau hinh");
    }

    const int canvas_w = static_cast<int>(width);
    const int canvas_h = static_cast<int>(height);
    if (cudaDivUp(canvas_h, kV2WarpBlockDim) > kV2MaxGridDimY) {
        throw std::length_error("V2 Stage 6: canvas height exceeds the CUDA 2D grid limit");
    }

    V2CanvasSpec spec;
    spec.origin_x = static_cast<int>(min_x);
    spec.origin_y = static_cast<int>(min_y);
    spec.canvas_w = canvas_w;
    spec.canvas_h = canvas_h;
    spec.pixel_count = static_cast<std::size_t>(canvas_w) * static_cast<std::size_t>(canvas_h);
    spec.inverse = inverse;
    spec.canvas_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start
    ).count();
    return spec;
}

// Launcher Stage 6 V2: chạy đồng thời Warp+DT nhánh A (streamA) và nhánh B (streamB),
// đồng bộ trực tiếp trên GPU qua cudaStreamWaitEvent rồi chạy Feather Blend và D2H theo 4 chunk gối đầu.
void V2_stage6_launch(
    GpuPipelineWorkspace& ws,
    int width_a,
    int height_a,
    int width_b,
    int height_b,
    const V2CanvasSpec& canvas,
    int chunk_y_bounds[kV2D2hChunks + 1]
) {
    ws.ensureStage6Capacity(canvas.pixel_count);

    const dim3 warp_block(kV2WarpBlockDim, kV2WarpBlockDim);
    const dim3 warp_grid(
        static_cast<unsigned int>(cudaDivUp(canvas.canvas_w, kV2WarpBlockDim)),
        static_cast<unsigned int>(cudaDivUp(canvas.canvas_h, kV2WarpBlockDim))
    );
    const int row_blocks = v2_wb_linear_blocks(static_cast<std::size_t>(canvas.canvas_h));
    const int col_blocks = v2_wb_linear_blocks(static_cast<std::size_t>(canvas.canvas_w));
    const int blend_blocks = v2_wb_linear_blocks(canvas.pixel_count);

    // ---------------------------------------------------------------------
    // Chạy song song 2-stream: streamA (Warp + DT ảnh A) & streamB (Warp + DT ảnh B)
    // Tái sử dụng d_rgbA & d_rgbB đã nằm sẵn trên VRAM từ Stage 1 (không upload lại RGB)
    // ---------------------------------------------------------------------
    ws.events.s6_wall.recordStart(ws.streamA);
    const HomographyMatrix identity_h{};
    ws.events.s6_warpA.recordStart(ws.streamA);
    v2_warp_bilinear_kernel<<<warp_grid, warp_block, 0, ws.streamA>>>(
        ws.branchA.d_rgb.data(),
        width_a,
        height_a,
        v2_wb_to_mat3(identity_h),
        canvas.origin_x,
        canvas.origin_y,
        canvas.canvas_w,
        canvas.canvas_h,
        ws.d_warped_a.data(),
        ws.d_mask_a.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    ws.events.s6_warpA.recordStop(ws.streamA);

    ws.events.s6_warpB.recordStart(ws.streamB);
    v2_warp_bilinear_kernel<<<warp_grid, warp_block, 0, ws.streamB>>>(
        ws.branchB.d_rgb.data(),
        width_b,
        height_b,
        v2_wb_to_mat3(canvas.inverse),
        canvas.origin_x,
        canvas.origin_y,
        canvas.canvas_w,
        canvas.canvas_h,
        ws.d_warped_b.data(),
        ws.d_mask_b.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    ws.events.s6_warpB.recordStop(ws.streamB);

    ws.events.s6_dtA.recordStart(ws.streamA);
    v2_dist_transform_rows_kernel<<<row_blocks, kV2LinearBlockSize, 0, ws.streamA>>>(
        ws.d_mask_a.data(),
        canvas.canvas_w,
        canvas.canvas_h,
        ws.d_dist_a.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    v2_dist_transform_cols_kernel<<<col_blocks, kV2LinearBlockSize, 0, ws.streamA>>>(
        canvas.canvas_w,
        canvas.canvas_h,
        ws.d_dist_a.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    ws.events.s6_dtA.recordStop(ws.streamA);

    ws.events.s6_dtB.recordStart(ws.streamB);
    v2_dist_transform_rows_kernel<<<row_blocks, kV2LinearBlockSize, 0, ws.streamB>>>(
        ws.d_mask_b.data(),
        canvas.canvas_w,
        canvas.canvas_h,
        ws.d_dist_b.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    v2_dist_transform_cols_kernel<<<col_blocks, kV2LinearBlockSize, 0, ws.streamB>>>(
        canvas.canvas_w,
        canvas.canvas_h,
        ws.d_dist_b.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    ws.events.s6_dtB.recordStop(ws.streamB);
    ws.events.sync_dtB_done.record(ws.streamB);

    // ---------------------------------------------------------------------
    // Đồng bộ giữa 2 stream trực tiếp trên GPU qua cudaStreamWaitEvent (không chặn CPU)
    // ---------------------------------------------------------------------
    ws.events.sync_dtB_done.waitOnStream(ws.streamA);

    ws.events.s6_blend.recordStart(ws.streamA);
    v2_feather_blend_kernel<<<blend_blocks, kV2LinearBlockSize, 0, ws.streamA>>>(
        ws.d_warped_a.data(),
        ws.d_warped_b.data(),
        ws.d_dist_a.data(),
        ws.d_dist_b.data(),
        canvas.pixel_count,
        ws.d_pano.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    ws.events.s6_blend.recordStop(ws.streamA);
    ws.events.s6_wall.recordStop(ws.streamA);

    // ---------------------------------------------------------------------
    // 4-chunk async D2H gối đầu (chồng lấp DMA chunk c+1 với CPU memcpy chunk c)
    // ---------------------------------------------------------------------
    const std::size_t row_bytes = static_cast<std::size_t>(canvas.canvas_w) * 3u;
    ws.events.s6_d2h.recordStart(ws.streamA);
    for (int c = 0; c < kV2D2hChunks; ++c) {
        const int y0 = (canvas.canvas_h * c) / kV2D2hChunks;
        const int y1 = (canvas.canvas_h * (c + 1)) / kV2D2hChunks;
        chunk_y_bounds[c] = y0;
        if (c == kV2D2hChunks - 1) {
            chunk_y_bounds[kV2D2hChunks] = y1;
        }
        if (y1 > y0) {
            const std::size_t byte_offset = static_cast<std::size_t>(y0) * row_bytes;
            const std::size_t chunk_bytes = static_cast<std::size_t>(y1 - y0) * row_bytes;
            CUDA_CHECK(cudaMemcpyAsync(
                ws.h_pano.data() + byte_offset,
                ws.d_pano.data() + byte_offset,
                chunk_bytes,
                cudaMemcpyDeviceToHost,
                ws.streamA
            ));
        }
        ws.events.sync_d2h_chunk[c].record(ws.streamA);
    }
    ws.events.s6_d2h.recordStop(ws.streamA);
}
