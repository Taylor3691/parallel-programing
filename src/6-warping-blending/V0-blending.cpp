/**
 * @file V0-blending.cpp
 * @brief Two-pass Manhattan distance transform and Feather blending implementation.
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-10-25
 */

#include "V0-warping-blending.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

// =========================================================================
// Blending implementation
// =========================================================================

namespace {

// Mỗi ảnh phải khớp mask nhị phân 0/255 và có đầy đủ dữ liệu theo hàng.
void validateLayer(const ColorImage& image, const GrayImage& mask) {
    if (image.width <= 0 || image.height <= 0 || image.channels != 3 || mask.channels != 1 ||
        image.width != mask.width || image.height != mask.height ||
        image.data.size() != static_cast<std::size_t>(image.height) ||
        mask.data.size() != static_cast<std::size_t>(image.height)) {
        throw std::invalid_argument("Anh warp va mask khong khop kich thuoc");
    }

    for (int y = 0; y < image.height; ++y) {
        if (image.data[y].size() != static_cast<std::size_t>(image.width) * 3 ||
            mask.data[y].size() != static_cast<std::size_t>(image.width)) {
            throw std::invalid_argument("Bo dem anh warp hoac mask khong hop le");
        }

        for (uint8_t value : mask.data[y]) {
            if (value != 0 && value != 255) {
                throw std::invalid_argument("Mask phai chua gia tri 0 hoac 255");
            }
        }
    }
}

// Hai lượt quét tính khoảng cách Manhattan tới vùng không hợp lệ hoặc ngoài canvas.
std::vector<int> edgeDistances(const GrayImage& mask) {
    const int w = mask.width, h = mask.height;
    std::vector<int> distance(static_cast<std::size_t>(w) * h, 0);

    // Lượt xuôi: xét biên canvas cùng các láng giềng bên trái và phía trên.
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (mask.data[y][x] == 0) {
                continue;
            }

            const std::size_t i = static_cast<std::size_t>(y) * w + x;
            distance[i] = std::min({x + 1, y + 1, w - x, h - y});
            if (x > 0) {
                distance[i] = std::min(distance[i], distance[i - 1] + 1);
            }
            if (y > 0) {
                distance[i] = std::min(distance[i], distance[i - w] + 1);
            }
        }
    }

    // Lượt ngược: bổ sung khoảng cách từ láng giềng bên phải và phía dưới.
    for (int y = h - 1; y >= 0; --y) {
        for (int x = w - 1; x >= 0; --x) {
            const std::size_t i = static_cast<std::size_t>(y) * w + x;
            if (x + 1 < w) {
                distance[i] = std::min(distance[i], distance[i + 1] + 1);
            }
            if (y + 1 < h) {
                distance[i] = std::min(distance[i], distance[i + w] + 1);
            }
        }
    }
    return distance;
}
}

ColorImage V0__warping_blending_feather(
    const ColorImage& a,
    const ColorImage& b,
    const GrayImage& mask_a,
    const GrayImage& mask_b
) {
    // Bước 1: Xác thực kích thước ảnh và mask trước khi trộn pixel.
    validateLayer(a, mask_a);
    validateLayer(b, mask_b);
    if (a.width != b.width || a.height != b.height) {
        throw std::invalid_argument("Hai anh warp phai cung kich thuoc canvas");
    }

    // Bước 2: Tính trọng số theo khoảng cách tới biên vùng hợp lệ của từng ảnh.
    const auto weights_a = edgeDistances(mask_a);
    const auto weights_b = edgeDistances(mask_b);
    ColorImage result(a.width, a.height);

    // Bước 3: Trộn màu bằng (wa * A + wb * B) / (wa + wb) tại từng pixel.
    for (int y = 0; y < a.height; ++y) {
        for (int x = 0; x < a.width; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * a.width + x;
            const double wa = weights_a[i], wb = weights_b[i];

            // Cả hai mask đều không hợp lệ: giữ màu đen đã khởi tạo trên canvas.
            if (wa + wb == 0.0) {
                continue;
            }

            // Khi chỉ một ảnh có trọng số dương, công thức giữ nguyên màu ảnh đó.
            for (int c = 0; c < 3; ++c) {
                const double value = (wa * a.data[y][3 * x + c] + wb * b.data[y][3 * x + c]) / (wa + wb);
                result.data[y][3 * x + c] = static_cast<uint8_t>(std::lround(value));
            }
        }
    }
    return result;
}
