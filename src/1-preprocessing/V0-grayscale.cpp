#include "V0-preprocessing.hpp"

#include <chrono>
#include <algorithm>
#include <cmath>

// Chuyển đổi ảnh màu Stage1Input sang ảnh xám Stage1Output
Stage1Output V0PreprocessingController::grayscale(const Stage1Input& input) {
    auto startTime = std::chrono::high_resolution_clock::now();

    const ColorImage& colorImg = input.getImage();
    int width = colorImg.getWidth();
    int height = colorImg.getHeight();

    GrayImage grayImg(width, height);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            uint8_t r = 0, g = 0, b = 0;
            colorImg.getPixel(x, y, r, g, b);
            // Công thức chuyển đổi ảnh xám chuẩn ITU-R BT.601
            double grayVal = 0.299 * r + 0.587 * g + 0.114 * b;
            grayImg.setPixel(x, y, static_cast<uint8_t>(std::clamp(std::round(grayVal), 0.0, 255.0)));
        }
    }

    auto endTime = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(endTime - startTime).count();
    m_timing.grayscale_time_ms += elapsed_ms; // Cộng dồn thời gian

    return Stage1Output(grayImg, input.getImageId());
}

