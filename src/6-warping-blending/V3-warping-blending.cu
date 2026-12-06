/**
 * @file V3-warping-blending.cu
 * @brief Triển khai Stage 6 V3 (Tối ưu bộ nhớ, 13 B/px VRAM): tính giải tích ảnh A (Analytical Image A),
 *        chuyển vị qua Shared Memory (SMEM-transposed coalesced Distance Transform) và gộp Warp-B + Feather Blend.
 *        Biên dịch với --fmad=false để bảo toàn kết quả bit-exact 100% với V1/V2.
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-12-04
 */

#include "V3-device-stages.hpp"
#include "V3-stage-tests.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kV3TileDim = 32;        // tile chuyển vị kích thước 32 x 32
constexpr int kV3TileRows = 8;        // block 32 x 8: mỗi thread chuyển 4 hàng của tile
constexpr int kV3PixelBlockX = 32;    // kernel xử lý pixel 2D dùng block 32 x 8 (1 warp = 32 x liên tiếp)
constexpr int kV3PixelBlockY = 8;
constexpr int kV3LinearBlockSize = 256;
constexpr int kV3MaxGridDimY = 65535; // giới hạn CUDA của gridDim.y

/// Ma trận 3x3 truyền theo giá trị vào kernel (row-major, cùng bố cục với HomographyMatrix::data).
struct V3Mat3 {
    double m[9];
};
static_assert(sizeof(V3Mat3) == 9 * sizeof(double), "V3Mat3 must be a tightly packed 3x3 double matrix");

// ---------------------------------------------------------------------------
// Hàm phụ trợ trên host
// ---------------------------------------------------------------------------

V3Mat3 v3_to_mat3(const HomographyMatrix& matrix) {
    V3Mat3 out;
    for (std::size_t i = 0; i < 9; ++i) {
        out.m[i] = matrix.data[i];
    }
    return out;
}

int v3_linear_blocks(std::size_t n) {
    const std::size_t blocks = (n + kV3LinearBlockSize - 1u) / kV3LinearBlockSize;
    if (blocks > static_cast<std::size_t>(INT_MAX)) {
        throw std::length_error("V3 Stage 6: too many items for a 1D grid");
    }
    return static_cast<int>(blocks);
}

/// Mọi grid 2D trong Stage 6 V3 phải thỏa gridDim.y <= 65535 (gridDim.x hỗ trợ tới 2^31 - 1).
void v3_check_grid_limits(int canvas_w, int canvas_h) {
    const auto div_up = [](long long n, long long d) { return (n + d - 1) / d; };
    const long long pixel_grid_y = div_up(canvas_h, kV3PixelBlockY);     // kernel mask / blend
    const long long tile_grid_y_fwd = div_up(canvas_h, kV3TileDim);      // chuyển vị H x W -> W x H
    const long long tile_grid_y_back = div_up(canvas_w, kV3TileDim);     // chuyển vị W x H -> H x W
    if (pixel_grid_y > kV3MaxGridDimY || tile_grid_y_fwd > kV3MaxGridDimY ||
        tile_grid_y_back > kV3MaxGridDimY) {
        throw std::length_error("V3 Stage 6: canvas exceeds the CUDA 2D grid limit");
    }
}

// ---------------------------------------------------------------------------
// Hàm phụ trợ trên device: chiếu pixel canvas về ảnh B (dùng chung cho kernel mask và blend)
// ---------------------------------------------------------------------------

/**
 * @brief Chiếu ngược pixel canvas (x, y) về lưới tọa độ ảnh B bằng H^-1.
 * @return true nếu pixel nằm trong ảnh B (cùng điều kiện và dung sai với kernel warp V1/V2);
 *         khi đó sx, sy lưu tọa độ nguồn (chưa kẹp biên).
 *
 * Cả kernel mask và kernel blend đều dùng chung hàm này nên luôn nhất quán về tập pixel hợp lệ.
 */
__device__ __forceinline__ bool v3_project_to_b(
    const V3Mat3& inv, int src_w, int src_h, int origin_x, int origin_y,
    int x, int y, double& sx, double& sy
) {
    const double ax = double(x) + origin_x;
    const double ay = double(y) + origin_y;
    const double w = inv.m[6] * ax + inv.m[7] * ay + inv.m[8];
    if (!isfinite(w) || fabs(w) < 1e-12) {
        return false;
    }

    sx = (inv.m[0] * ax + inv.m[1] * ay + inv.m[2]) / w;
    sy = (inv.m[3] * ax + inv.m[4] * ay + inv.m[5]) / w;

    constexpr double tolerance = 1e-7;
    if (!isfinite(sx) || !isfinite(sy) ||
        sx < -tolerance || sy < -tolerance ||
        sx > src_w - 1.0 + tolerance || sy > src_h - 1.0 + tolerance) {
        return false;
    }
    return true;
}

// =========================================================================
// KERNELS
// =========================================================================

/**
 * @brief Bước 1: tạo mask hợp lệ của ảnh B trên canvas (255 = trong ảnh B, 0 = ngoài).
 *        1 thread mỗi pixel canvas; mỗi thread ghi đúng 1 byte.
 */
__global__ void v3_mask_b_kernel(
    V3Mat3 inv,
    int src_w,
    int src_h,
    int origin_x,
    int origin_y,
    int canvas_w,
    int canvas_h,
    std::uint8_t* __restrict__ d_mask_b
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= canvas_w || y >= canvas_h) {
        return;
    }
    double sx, sy;
    const bool valid = v3_project_to_b(inv, src_w, src_h, origin_x, origin_y, x, y, sx, sy);
    d_mask_b[static_cast<std::size_t>(y) * canvas_w + x] = valid ? 255 : 0;
}

/**
 * @brief Chuyển vị ma trận theo tile qua SMEM: out (cols x rows) = in (rows x cols)^T,
 *        tức out[c * rows + r] = in[r * cols + c]. Hỗ trợ mọi kích thước rows / cols (không cần bội của 32).
 *
 * Chuyển vị trực tiếp chỉ coalesced khi đọc hoặc khi ghi, không thể cả hai. Ở đây tile 32 x 32 được
 * đọc coalesced vào SMEM (threadIdx.x duyệt theo hàng `in`) rồi ghi coalesced ra `out` (threadIdx.x
 * duyệt theo hàng `out`). Padding tránh bank conflict trên SMEM (32 bank, mỗi bank 4 byte): mỗi hàng
 * tile phải chiếm số lẻ word 4-byte để khi đọc theo cột chạm 32 bank khác nhau:
 *   - int (4 B):     hàng = 32 + 1 phần tử = 33 word (tile [32][33] kinh điển).
 *   - uint8_t (1 B): hàng = 32 + 4 phần tử = 36 byte = 9 word (+1 thành 33 byte gây bank conflict).
 * Block 32 x 8 nên mỗi thread xử lý 4 hàng của tile (j = 0, 8, 16, 24).
 */
template <typename T>
__global__ void v3_transpose_kernel(
    const T* __restrict__ d_in,
    T* __restrict__ d_out,
    int rows,
    int cols
) {
    static_assert(sizeof(T) == 1 || sizeof(T) == 4, "v3_transpose_kernel supports 1- or 4-byte types");
    constexpr int kPad = (sizeof(T) == 4) ? 1 : 4;
    __shared__ T tile[kV3TileDim][kV3TileDim + kPad];

    // Đọc: hàng tile (threadIdx.y + j), cột tile threadIdx.x <- in[row][col]
    const int col = blockIdx.x * kV3TileDim + threadIdx.x;
    const int row0 = blockIdx.y * kV3TileDim + threadIdx.y;
    for (int j = 0; j < kV3TileDim; j += kV3TileRows) {
        const int row = row0 + j;
        if (col < cols && row < rows) {
            tile[threadIdx.y + j][threadIdx.x] =
                d_in[static_cast<std::size_t>(row) * cols + col];
        }
    }
    __syncthreads();  // đặt ngoài nhánh điều kiện để mọi thread trong block đều tới được

    // Ghi: block chuyển sang phủ tile đã chuyển vị; hàng out = cột in, cột out = hàng in.
    const int out_col = blockIdx.y * kV3TileDim + threadIdx.x;   // = chỉ số hàng gốc
    const int out_row0 = blockIdx.x * kV3TileDim + threadIdx.y;  // = chỉ số cột gốc
    for (int j = 0; j < kV3TileDim; j += kV3TileRows) {
        const int out_row = out_row0 + j;
        if (out_col < rows && out_row < cols) {
            d_out[static_cast<std::size_t>(out_row) * rows + out_col] =
                tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

/**
 * @brief Bước 3: quét khoảng cách ngang trên mask ĐÃ CHUYỂN VỊ, 1 thread mỗi hàng gốc y.
 *
 * Công thức giống hệt v2_dist_transform_rows_kernel (quét xuôi rồi quét ngược theo x với
 * g(x) = 0 cho pixel không hợp lệ, ngược lại min(x + 1, W - x)).
 *
 * Lý do coalesced: buffer chuyển vị lưu pixel gốc (x, y) tại vị trí x * H + y. Ở mỗi bước x,
 * 32 thread trong một warp (y .. y+31) đọc/ghi 32 byte (mask) hoặc 32 int (dist) liên tiếp,
 * thay vì cách nhau W phần tử như ở bố cục gốc.
 */
__global__ void v3_dt_rows_transposed_kernel(
    const std::uint8_t* __restrict__ d_mask_t,
    int w,
    int h,
    int* __restrict__ d_dist_t
) {
    const std::size_t y = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (y >= static_cast<std::size_t>(h)) {
        return;
    }

    // Quét xuôi (trái sang phải theo ảnh gốc).
    int prev = 0;
    for (int x = 0; x < w; ++x) {
        const std::size_t i = static_cast<std::size_t>(x) * h + y;
        int d = (d_mask_t[i] == 0) ? 0 : min(x + 1, w - x);
        if (x > 0) {
            d = min(d, prev + 1);
        }
        d_dist_t[i] = d;
        prev = d;
    }

    // Quét ngược (phải sang trái), ghi đè tại chỗ.
    int next = d_dist_t[static_cast<std::size_t>(w - 1) * h + y];
    for (int x = w - 2; x >= 0; --x) {
        const std::size_t i = static_cast<std::size_t>(x) * h + y;
        const int d = min(d_dist_t[i], next + 1);
        d_dist_t[i] = d;
        next = d;
    }
}

/**
 * @brief Bước 5: quét khoảng cách dọc theo cột, 1 thread mỗi cột, tại chỗ trên bản đồ row-major.
 *        Giống v2_dist_transform_cols_kernel; vốn đã coalesced vì các thread kề nhau (cột x kề nhau)
 *        truy cập các phần tử int liên tiếp d_dist[y * W + x].
 */
__global__ void v3_dt_cols_inplace_kernel(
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

/**
 * @brief Bước 6: gộp Warp-B + Feather Blending, 1 thread mỗi pixel canvas, ghi đúng 1 lần mỗi byte đầu ra.
 *
 * Ảnh A (trọng số wa) tính giải tích trực tiếp, không cần buffer warped riêng:
 *  - Warp của A là phép đồng nhất: pixel canvas (x, y) ứng với pixel (x - x_a0, y - y_a0) của A
 *    (với x_a0 = -origin_x, y_a0 = -origin_y). Nội suy song tuyến tại tọa độ nguyên có dx = dy = 0 nên
 *    màu sau warp chính là pixel gốc của A. Mask của A là hình chữ nhật [x_a0, x_a0 + width_a) x
 *    [y_a0, y_a0 + height_a) luôn nằm gọn trong canvas.
 *  - Bản đồ Distance Transform L1 của hình chữ nhật song song trục nằm trong canvas bằng khoảng cách tới
 *    cạnh gần nhất: min(x - x_a0 + 1, x_a1 - x, y - y_a0 + 1, y_a1 - y); ngoài hình chữ nhật thì wa = 0.
 *
 * Ảnh B: wb lấy từ Distance Transform (wb > 0 đúng tại vùng B hợp lệ); màu được nội suy song tuyến tại chỗ
 * theo đúng phép toán Inverse Bilinear Warping của V1/V2.
 *
 * Kết quả (bit-exact với (wa*A + wb*B) / (wa + wb) của V1/V2):
 *   wa == 0 && wb == 0 -> đen; wb == 0 -> pixel A; wa == 0 -> pixel B; cả hai > 0 -> trung bình có trọng số FP64.
 */
__global__ void v3_fused_blend_kernel(
    const std::uint8_t* __restrict__ d_rgb_a,
    int width_a,
    int height_a,
    const std::uint8_t* __restrict__ d_rgb_b,
    int width_b,
    int height_b,
    V3Mat3 inv,
    int origin_x,
    int origin_y,
    int canvas_w,
    int canvas_h,
    const int* __restrict__ d_dist_b,
    std::uint8_t* __restrict__ d_pano
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= canvas_w || y >= canvas_h) {
        return;
    }
    const std::size_t i = static_cast<std::size_t>(y) * canvas_w + x;

    // ---- wa: khoảng cách L1 giải tích của hình chữ nhật ảnh A ----
    const int x_a0 = -origin_x;
    const int y_a0 = -origin_y;
    const int x_a1 = x_a0 + width_a;
    const int y_a1 = y_a0 + height_a;
    int wa_i = 0;
    if (x >= x_a0 && x < x_a1 && y >= y_a0 && y < y_a1) {
        wa_i = min(min(x - x_a0 + 1, x_a1 - x), min(y - y_a0 + 1, y_a1 - y));
    }

    const int wb_i = d_dist_b[i];

    if (wa_i == 0 && wb_i == 0) {
        d_pano[3 * i + 0] = 0;
        d_pano[3 * i + 1] = 0;
        d_pano[3 * i + 2] = 0;
        return;
    }

    // Chỉ số byte pixel ảnh A; chỉ dùng khi wa_i > 0.
    const std::size_t a_base =
        3 * (static_cast<std::size_t>(y - y_a0) * width_a + static_cast<std::size_t>(x - x_a0));

    if (wb_i == 0) {
        d_pano[3 * i + 0] = __ldg(&d_rgb_a[a_base + 0]);
        d_pano[3 * i + 1] = __ldg(&d_rgb_a[a_base + 1]);
        d_pano[3 * i + 2] = __ldg(&d_rgb_a[a_base + 2]);
        return;
    }

    // ---- Màu sau warp của ảnh B: cùng phép toán với v*_warp_bilinear_kernel ở V1/V2 ----
    // wb_i > 0 đảm bảo pixel nằm trong B nên phép chiếu ngược chắc chắn hợp lệ.
    double sx = 0.0, sy = 0.0;
    v3_project_to_b(inv, width_b, height_b, origin_x, origin_y, x, y, sx, sy);

    const double max_x = width_b - 1.0;
    const double max_y = height_b - 1.0;
    sx = sx < 0.0 ? 0.0 : (sx > max_x ? max_x : sx);
    sy = sy < 0.0 ? 0.0 : (sy > max_y ? max_y : sy);
    const int x0 = static_cast<int>(floor(sx));
    const int y0 = static_cast<int>(floor(sy));
    const int x1 = min(x0 + 1, width_b - 1);
    const int y1 = min(y0 + 1, height_b - 1);
    const double dx = sx - x0;
    const double dy = sy - y0;
    const std::size_t row0 = static_cast<std::size_t>(y0) * width_b;
    const std::size_t row1 = static_cast<std::size_t>(y1) * width_b;

    std::uint8_t b_px[3];
    for (int c = 0; c < 3; ++c) {
        const double top =
            (1 - dx) * __ldg(&d_rgb_b[3 * (row0 + x0) + c]) + dx * __ldg(&d_rgb_b[3 * (row0 + x1) + c]);
        const double bottom =
            (1 - dx) * __ldg(&d_rgb_b[3 * (row1 + x0) + c]) + dx * __ldg(&d_rgb_b[3 * (row1 + x1) + c]);
        b_px[c] = static_cast<std::uint8_t>(llround((1 - dy) * top + dy * bottom));
    }

    if (wa_i == 0) {
        d_pano[3 * i + 0] = b_px[0];
        d_pano[3 * i + 1] = b_px[1];
        d_pano[3 * i + 2] = b_px[2];
        return;
    }

    // ---- cả hai ảnh hợp lệ: Feather Blending cùng thứ tự phép toán với V1 ----
    const double wa = wa_i;
    const double wb = wb_i;
    for (int c = 0; c < 3; ++c) {
        const double value = (wa * __ldg(&d_rgb_a[a_base + c]) + wb * b_px[c]) / (wa + wb);
        d_pano[3 * i + c] = static_cast<std::uint8_t>(llround(value));
    }
}

// ---------------------------------------------------------------------------
// Chuỗi Distance Transform (bước 2-5), dùng chung cho launcher và test hook
// ---------------------------------------------------------------------------

/// mask (H x W) -> chuyển vị -> quét hàng DT -> chuyển vị ngược -> quét cột DT -> dist (H x W).
void v3_launch_dist_transform(
    const std::uint8_t* d_mask,
    std::uint8_t* d_mask_t,
    int* d_dist_t,
    int* d_dist,
    int w,
    int h,
    cudaStream_t stream
) {
    const dim3 tile_block(kV3TileDim, kV3TileRows);

    // Bước 2: chuyển vị mask (H x W) -> mask_T (W x H)
    const dim3 grid_fwd(static_cast<unsigned int>(cudaDivUp(w, kV3TileDim)),
                        static_cast<unsigned int>(cudaDivUp(h, kV3TileDim)));
    v3_transpose_kernel<std::uint8_t><<<grid_fwd, tile_block, 0, stream>>>(d_mask, d_mask_t, h, w);
    CUDA_CHECK_LAST_KERNEL();

    // Bước 3: quét hàng coalesced trên bố cục đã chuyển vị
    v3_dt_rows_transposed_kernel<<<v3_linear_blocks(static_cast<std::size_t>(h)), kV3LinearBlockSize, 0, stream>>>(
        d_mask_t, w, h, d_dist_t);
    CUDA_CHECK_LAST_KERNEL();

    // Bước 4: chuyển vị ngược dist_T (W x H) -> dist (H x W)
    const dim3 grid_back(static_cast<unsigned int>(cudaDivUp(h, kV3TileDim)),
                         static_cast<unsigned int>(cudaDivUp(w, kV3TileDim)));
    v3_transpose_kernel<int><<<grid_back, tile_block, 0, stream>>>(d_dist_t, d_dist, w, h);
    CUDA_CHECK_LAST_KERNEL();

    // Bước 5: quét cột tại chỗ
    v3_dt_cols_inplace_kernel<<<v3_linear_blocks(static_cast<std::size_t>(w)), kV3LinearBlockSize, 0, stream>>>(
        w, h, d_dist);
    CUDA_CHECK_LAST_KERNEL();
}

// ---------------------------------------------------------------------------
// Hàm phụ trợ test / benchmark
// ---------------------------------------------------------------------------

/// Đóng gói hai ảnh vào pinned buffer và đẩy H2D bất đồng bộ (A trên streamA, B trên streamB).
void v3_upload_pair(GpuPipelineWorkspace& ws, const ColorImage& img_a, const ColorImage& img_b) {
    packColorImageToPinned(img_a, ws.branchA.h_rgb);
    ws.branchA.d_rgb.copyFromHostAsync(ws.branchA.h_rgb.data(), ws.branchA.h_rgb.size(), ws.streamA);
    packColorImageToPinned(img_b, ws.branchB.h_rgb);
    ws.branchB.d_rgb.copyFromHostAsync(ws.branchB.h_rgb.data(), ws.branchB.h_rgb.size(), ws.streamB);
}

void v3_sync_both(GpuPipelineWorkspace& ws) {
    CUDA_CHECK(cudaStreamSynchronize(ws.streamA));
    CUDA_CHECK(cudaStreamSynchronize(ws.streamB));
}

} // namespace

// =========================================================================
// LAUNCHER CÔNG KHAI STAGE 6 V3
// =========================================================================

void V3_stage6_launch(
    GpuPipelineWorkspace& ws,
    int width_a,
    int height_a,
    int width_b,
    int height_b,
    const V2CanvasSpec& canvas,
    int chunk_y_bounds[kV2D2hChunks + 1]
) {
    v3_check_grid_limits(canvas.canvas_w, canvas.canvas_h);
    ws.ensureStage6V3Capacity(canvas.pixel_count);

    // RGB của B được tải trên streamB; các bước dưới chạy trên streamA nên đồng bộ phía GPU qua event.
    // RGB của A đã tải sẵn trên streamA nên thứ tự stream tự đảm bảo.
    ws.events.sync_s6_inputs_ready.record(ws.streamB);
    ws.events.sync_s6_inputs_ready.waitOnStream(ws.streamA);

    const dim3 pixel_block(kV3PixelBlockX, kV3PixelBlockY);
    const dim3 pixel_grid(static_cast<unsigned int>(cudaDivUp(canvas.canvas_w, kV3PixelBlockX)),
                          static_cast<unsigned int>(cudaDivUp(canvas.canvas_h, kV3PixelBlockY)));
    const V3Mat3 inv = v3_to_mat3(canvas.inverse);

    ws.events.s6_wall.recordStart(ws.streamA);

    // Bước 1: tạo mask hợp lệ của ảnh B
    ws.events.s6_mask_b.recordStart(ws.streamA);
    v3_mask_b_kernel<<<pixel_grid, pixel_block, 0, ws.streamA>>>(
        inv, width_b, height_b, canvas.origin_x, canvas.origin_y,
        canvas.canvas_w, canvas.canvas_h, ws.d_mask_b.data());
    CUDA_CHECK_LAST_KERNEL();
    ws.events.s6_mask_b.recordStop(ws.streamA);

    // Bước 2-5: Distance Transform cho mask ảnh B (chuyển vị / quét hàng coalesced / chuyển vị ngược / quét cột)
    ws.events.s6_dtB.recordStart(ws.streamA);
    v3_launch_dist_transform(
        ws.d_mask_b.data(), ws.d_mask_b_T.data(), ws.d_dist_b_T.data(), ws.d_dist_b.data(),
        canvas.canvas_w, canvas.canvas_h, ws.streamA);
    ws.events.s6_dtB.recordStop(ws.streamA);

    // Bước 6: gộp Warp-B + Feather Blending (ảnh A tính giải tích)
    ws.events.s6_blend.recordStart(ws.streamA);
    v3_fused_blend_kernel<<<pixel_grid, pixel_block, 0, ws.streamA>>>(
        ws.branchA.d_rgb.data(), width_a, height_a,
        ws.branchB.d_rgb.data(), width_b, height_b,
        inv, canvas.origin_x, canvas.origin_y, canvas.canvas_w, canvas.canvas_h,
        ws.d_dist_b.data(), ws.d_pano.data());
    CUDA_CHECK_LAST_KERNEL();
    ws.events.s6_blend.recordStop(ws.streamA);
    ws.events.s6_wall.recordStop(ws.streamA);

    // Bước 7: 4-chunk async D2H gối đầu (cùng giao ước với V2_stage6_launch)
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

// =========================================================================
// HÀM TEST / BENCHMARK (khai báo trong V3-stage-tests.hpp)
// =========================================================================

std::vector<int> V3_test_dist_transform_transposed(const GrayImage& mask) {
    if (mask.width <= 0 || mask.height <= 0 ||
        mask.data.size() != static_cast<std::size_t>(mask.height)) {
        throw std::invalid_argument("V3 DT: mask phai co kich thuoc hop le");
    }
    const int w = mask.width;
    const int h = mask.height;
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    v3_check_grid_limits(w, h);

    std::vector<std::uint8_t> host_mask(n);
    for (int y = 0; y < h; ++y) {
        if (mask.data[static_cast<std::size_t>(y)].size() != static_cast<std::size_t>(w)) {
            throw std::invalid_argument("V3 DT: kich thuoc hang cua mask khong dong nhat");
        }
        std::copy(mask.data[static_cast<std::size_t>(y)].begin(), mask.data[static_cast<std::size_t>(y)].end(),
                  host_mask.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(y) * w));
    }

    GpuPipelineWorkspace ws;
    ws.d_mask_b.reserve(n);
    ws.d_mask_b_T.reserve(n);
    ws.d_dist_b_T.reserve(n);
    ws.d_dist_b.reserve(n);
    CUDA_CHECK(cudaMemcpyAsync(ws.d_mask_b.data(), host_mask.data(), n, cudaMemcpyHostToDevice, ws.streamA));
    v3_launch_dist_transform(
        ws.d_mask_b.data(), ws.d_mask_b_T.data(), ws.d_dist_b_T.data(), ws.d_dist_b.data(), w, h, ws.streamA);

    std::vector<int> out(n);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), ws.d_dist_b.data(), n * sizeof(int), cudaMemcpyDeviceToHost, ws.streamA));
    CUDA_CHECK(cudaStreamSynchronize(ws.streamA));
    return out;
}

ColorImage V3_test_stage6_standalone(
    const ColorImage& imgA,
    const ColorImage& imgB,
    const HomographyMatrix& homography,
    const WarpingBlendingConfig& cfg
) {
    const V2CanvasSpec canvas = V2_stage6_compute_canvas(
        imgA.width, imgA.height, imgB.width, imgB.height, homography, cfg);

    GpuPipelineWorkspace ws;
    v3_upload_pair(ws, imgA, imgB);

    int chunk_y_bounds[kV2D2hChunks + 1] = {0};
    V3_stage6_launch(ws, imgA.width, imgA.height, imgB.width, imgB.height, canvas, chunk_y_bounds);
    v3_sync_both(ws);

    ColorImage pano;
    prepareColorImageRows(pano, canvas.canvas_w, canvas.canvas_h);
    copyPinnedRowsToColorImage(ws.h_pano.data(), canvas.canvas_w, 0, canvas.canvas_h, pano);
    return pano;
}

std::vector<ColorImage> V3_test_stage6_reuse_workspace(
    const std::vector<V3Stage6Case>& cases,
    const WarpingBlendingConfig& cfg
) {
    GpuPipelineWorkspace ws;
    std::vector<ColorImage> panoramas;
    panoramas.reserve(cases.size());
    for (const V3Stage6Case& c : cases) {
        const V2CanvasSpec canvas = V2_stage6_compute_canvas(
            c.imgA.width, c.imgA.height, c.imgB.width, c.imgB.height, c.homography, cfg);
        v3_upload_pair(ws, c.imgA, c.imgB);
        int chunk_y_bounds[kV2D2hChunks + 1] = {0};
        V3_stage6_launch(ws, c.imgA.width, c.imgA.height, c.imgB.width, c.imgB.height, canvas, chunk_y_bounds);
        v3_sync_both(ws);

        ColorImage pano;
        prepareColorImageRows(pano, canvas.canvas_w, canvas.canvas_h);
        copyPinnedRowsToColorImage(ws.h_pano.data(), canvas.canvas_w, 0, canvas.canvas_h, pano);
        panoramas.push_back(std::move(pano));
    }
    return panoramas;
}

V3Stage6BenchMetrics V3_bench_stage6_v2_vs_v3(
    const ColorImage& imgA,
    const ColorImage& imgB,
    const HomographyMatrix& homography,
    const WarpingBlendingConfig& cfg,
    int warmup_runs,
    int timed_runs
) {
    if (timed_runs <= 0 || warmup_runs < 0) {
        throw std::invalid_argument("V3 bench: timed_runs phai duong, warmup_runs khong am");
    }
    const V2CanvasSpec canvas = V2_stage6_compute_canvas(
        imgA.width, imgA.height, imgB.width, imgB.height, homography, cfg);
    const double px = static_cast<double>(canvas.pixel_count);

    V3Stage6BenchMetrics m;
    m.canvas_w = canvas.canvas_w;
    m.canvas_h = canvas.canvas_h;

    // Chạy V2 trước trong scope riêng để giải phóng VRAM trước khi tạo workspace V3.
    {
        GpuPipelineWorkspace ws;
        v3_upload_pair(ws, imgA, imgB);
        v3_sync_both(ws);
        int bounds[kV2D2hChunks + 1] = {0};
        for (int r = 0; r < warmup_runs + timed_runs; ++r) {
            V2_stage6_launch(ws, imgA.width, imgA.height, imgB.width, imgB.height, canvas, bounds);
            v3_sync_both(ws);
            if (r >= warmup_runs) {
                m.v2_gpu_ms += ws.events.s6_wall.elapsedMs();
                m.v2_d2h_ms += ws.events.s6_d2h.elapsedMs();
            }
        }
        const std::size_t bytes =
            ws.d_warped_a.capacity() * sizeof(std::uint8_t) + ws.d_warped_b.capacity() * sizeof(std::uint8_t) +
            ws.d_mask_a.capacity() * sizeof(std::uint8_t) + ws.d_mask_b.capacity() * sizeof(std::uint8_t) +
            ws.d_dist_a.capacity() * sizeof(int) + ws.d_dist_b.capacity() * sizeof(int) +
            ws.d_pano.capacity() * sizeof(std::uint8_t);
        m.v2_bytes_per_px = static_cast<double>(bytes) / px;
    }

    {
        GpuPipelineWorkspace ws;
        v3_upload_pair(ws, imgA, imgB);
        v3_sync_both(ws);
        int bounds[kV2D2hChunks + 1] = {0};
        for (int r = 0; r < warmup_runs + timed_runs; ++r) {
            V3_stage6_launch(ws, imgA.width, imgA.height, imgB.width, imgB.height, canvas, bounds);
            v3_sync_both(ws);
            if (r >= warmup_runs) {
                m.v3_mask_ms += ws.events.s6_mask_b.elapsedMs();
                m.v3_dt_ms += ws.events.s6_dtB.elapsedMs();
                m.v3_blend_ms += ws.events.s6_blend.elapsedMs();
                m.v3_gpu_ms += ws.events.s6_wall.elapsedMs();
                m.v3_d2h_ms += ws.events.s6_d2h.elapsedMs();
            }
        }
        const std::size_t bytes =
            ws.d_mask_b.capacity() * sizeof(std::uint8_t) + ws.d_mask_b_T.capacity() * sizeof(std::uint8_t) +
            ws.d_dist_b.capacity() * sizeof(int) + ws.d_dist_b_T.capacity() * sizeof(int) +
            ws.d_pano.capacity() * sizeof(std::uint8_t);
        m.v3_bytes_per_px = static_cast<double>(bytes) / px;
    }

    const double n = static_cast<double>(timed_runs);
    m.v2_gpu_ms /= n;
    m.v2_d2h_ms /= n;
    m.v3_mask_ms /= n;
    m.v3_dt_ms /= n;
    m.v3_blend_ms /= n;
    m.v3_gpu_ms /= n;
    m.v3_d2h_ms /= n;
    return m;
}
