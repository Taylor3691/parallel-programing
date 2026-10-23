// Tác giả: nhóm Stage 2 (có AI hỗ trợ; xem documents/stage2-dog.md).
#pragma once
#include <cstddef>
#include <vector>

// Lưu theo hàng, một kênh, pixel kiểu float trong [0, 1].
struct GrayImage {
    int width = 0;
    int height = 0;
    std::vector<float> pixels;
};
using FloatImage = GrayImage;

// Lưu theo hàng, các byte RGB xen kẽ.
struct ColorImage {
    int width = 0;
    int height = 0;
    std::vector<unsigned char> pixels;
};
