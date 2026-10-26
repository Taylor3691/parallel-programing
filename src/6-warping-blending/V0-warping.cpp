/**
 * @file V0-warping.cpp
 * @brief Canvas coordinate translation, inverse projective warping, and bilinear interpolation.
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-10-25
 */

#include "V0-warping-blending.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

// =========================================================================
// Warping implementation
// =========================================================================

namespace {

using Clock = std::chrono::steady_clock;

// Đo thời gian theo đồng hồ đơn điệu, tránh ảnh hưởng khi giờ hệ thống thay đổi.
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Loại sai số vài ULP gần số nguyên trước floor/ceil, giữ nguyên phần lẻ thực.
double snapNearInteger(double value) {
    const double nearest = std::round(value);
    const double tolerance = 16 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(value));
    return std::abs(value - nearest) <= tolerance ? nearest : value;
}

// Kiểm tra cả kích thước khai báo lẫn từng hàng bộ đệm trước khi truy cập pixel.
void validateImage(const ColorImage& image) {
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

// Chuẩn hóa theo phần tử lớn nhất để H và c*H cho cùng kết quả.
HomographyMatrix checkedMatrix(const HomographyMatrix& input, HomographyMatrix& inverse) {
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

    // Dùng ma trận phụ hợp để tính H^-1; từ chối suy biến thay vì trả H đơn vị.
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

// Mỗi pixel đích truy ngược về ảnh nguồn để tránh lỗ trống do forward mapping.
void warpImage(
    const ColorImage& source,
    const HomographyMatrix& inverse,
    int origin_x,
    int origin_y,
    ColorImage& target,
    GrayImage& mask
) {
    const auto& h = inverse.data;
    for (int y = 0; y < target.height; ++y) {
        for (int x = 0; x < target.width; ++x) {
            // Đổi chỉ số canvas về hệ A, rồi chiếu ngược sang hệ ảnh nguồn.
            const double ax = double(x) + origin_x;
            const double ay = double(y) + origin_y;
            const double w = h[6] * ax + h[7] * ay + h[8];
            if (!std::isfinite(w) || std::abs(w) < 1e-12) {
                continue;
            }

            double sx = (h[0] * ax + h[1] * ay + h[2]) / w;
            double sy = (h[3] * ax + h[4] * ay + h[5]) / w;

            // Dung sai nhỏ giữ các pixel biên khi phép nghịch đảo có sai số làm tròn.
            constexpr double tolerance = 1e-7;
            if (!std::isfinite(sx) || !std::isfinite(sy) ||
                sx < -tolerance || sy < -tolerance ||
                sx > source.width - 1.0 + tolerance || sy > source.height - 1.0 + tolerance) {
                continue;
            }

            // Kẹp sai số biên và xác định bốn pixel lân cận cho nội suy bilinear.
            sx = std::clamp(sx, 0.0, source.width - 1.0);
            sy = std::clamp(sy, 0.0, source.height - 1.0);
            const int x0 = static_cast<int>(std::floor(sx));
            const int y0 = static_cast<int>(std::floor(sy));
            const int x1 = std::min(x0 + 1, source.width - 1);
            const int y1 = std::min(y0 + 1, source.height - 1);
            const double dx = sx - x0;
            const double dy = sy - y0;

            // Nội suy độc lập ba kênh RGB; hàng/cột cuối dùng lại pixel biên.
            for (int c = 0; c < 3; ++c) {
                const double top = (1 - dx) * source.data[y0][3 * x0 + c] + dx * source.data[y0][3 * x1 + c];
                const double bottom = (1 - dx) * source.data[y1][3 * x0 + c] + dx * source.data[y1][3 * x1 + c];
                target.data[y][3 * x + c] = static_cast<uint8_t>(std::lround((1 - dy) * top + dy * bottom));
            }

            // Mask mô tả vùng có dữ liệu, không phụ thuộc pixel có màu đen hay không.
            mask.data[y][x] = 255;
        }
    }
}
}

Stage6Output V0__warping_blending_warp(
    const Stage6Input& input,
    const WarpingBlendingConfig& config
) {
    const auto start = Clock::now();

    // Bước 1: Kiểm tra ảnh màu và cấu hình trước khi cấp phát canvas.
    validateImage(input.image_a);
    validateImage(input.image_b);
    if (config.max_canvas_pixels == 0) {
        throw std::invalid_argument("max_canvas_pixels phai duong");
    }

    // Bước 2: Chuẩn hóa H và tính nghịch đảo phục vụ inverse mapping.
    HomographyMatrix inverse;
    const HomographyMatrix h = checkedMatrix(input.homography, inverse);

    // Bước 3: Bao phủ ảnh A và bốn góc ảnh B sau biến đổi trong cùng hệ tọa độ.
    const double bx = input.image_b.width - 1.0;
    const double by = input.image_b.height - 1.0;
    const std::array<std::array<double, 2>, 4> corners = {{{0,0}, {bx,0}, {bx,by}, {0,by}}};
    double min_x = 0.0, min_y = 0.0;
    double max_x = input.image_a.width - 1.0;
    double max_y = input.image_a.height - 1.0;
    double first_w = 0.0;

    for (const auto& corner : corners) {
        const double x = corner[0], y = corner[1];
        const double w = h.data[6] * x + h.data[7] * y + h.data[8];

        // w tuyến tính trên hình chữ nhật; đổi dấu nghĩa là có đường chân trời bên trong ảnh.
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

    // Bước 4: Làm tròn ra ngoài theo tâm pixel và kiểm tra giới hạn kích thước.
    min_x = std::floor(snapNearInteger(min_x));
    min_y = std::floor(snapNearInteger(min_y));
    const double width = std::ceil(snapNearInteger(max_x)) - min_x + 1;
    const double height = std::ceil(snapNearInteger(max_y)) - min_y + 1;
    const double int_max = std::numeric_limits<int>::max();
    if (min_x < -int_max || min_y < -int_max || width > int_max / 3 || height > int_max ||
        width * height > static_cast<double>(config.max_canvas_pixels)) {
        throw std::invalid_argument("Canvas vuot gioi han cau hinh");
    }

    // Bước 5: Lưu gốc canvas và T dịch tọa độ âm về chỉ số không âm.
    Stage6Output out;
    out.origin_x = static_cast<int>(min_x);
    out.origin_y = static_cast<int>(min_y);
    out.translation.data[2] = -min_x;
    out.translation.data[5] = -min_y;
    out.timing.canvas_ms = elapsed(start);

    // Bước 6: Cấp phát ảnh/mask rồi warp A bằng I, warp B bằng H^-1.
    const auto warp_start = Clock::now();
    out.warped_a = ColorImage(static_cast<int>(width), static_cast<int>(height));
    out.warped_b = ColorImage(static_cast<int>(width), static_cast<int>(height));
    out.mask_a = GrayImage(static_cast<int>(width), static_cast<int>(height));
    out.mask_b = GrayImage(static_cast<int>(width), static_cast<int>(height));

    warpImage(input.image_a, HomographyMatrix{}, out.origin_x, out.origin_y, out.warped_a, out.mask_a);
    warpImage(input.image_b, inverse, out.origin_x, out.origin_y, out.warped_b, out.mask_b);

    // Ghi timing của riêng bước warp và tổng thời gian đến trước blending.
    out.timing.warping_ms = elapsed(warp_start);
    out.timing.total_ms = elapsed(start);
    return out;
}
