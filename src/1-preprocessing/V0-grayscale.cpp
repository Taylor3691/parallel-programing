/**
 * @file V0-grayscale.cpp
 * @brief Color to grayscale image conversion using ITU-R BT.601 standard.
 * @authors Nguyễn Tấn Hùng (23122007), Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-preprocessing.hpp"

#include <chrono>
#include <algorithm>
#include <cmath>

// Helper tính độ sáng điểm ảnh từ RGB theo chuẩn ITU-R BT.601
static inline uint8_t V0_grayscale_calculate_luminance(uint8_t r, uint8_t g, uint8_t b) {
    double grayVal = 0.299 * r + 0.587 * g + 0.114 * b;
    return static_cast<uint8_t>(std::clamp(std::round(grayVal), 0.0, 255.0));
}

// Chuyển đổi ảnh màu Stage1Input sang ảnh xám Stage1Output (Phiên bản tuần tự V0)
Stage1Output V0PreprocessingController::V0_grayscale(const Stage1Input& input) {
    auto startTime = std::chrono::high_resolution_clock::now();

    const ColorImage& colorImg = input.getImage();
    int width = colorImg.getWidth();
    int height = colorImg.getHeight();

    GrayImage grayImg(width, height);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            uint8_t r = 0, g = 0, b = 0;
            colorImg.getPixel(x, y, r, g, b);
            grayImg.setPixel(x, y, V0_grayscale_calculate_luminance(r, g, b));
        }
    }

    auto endTime = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(endTime - startTime).count();
    m_timing.grayscale_time_ms += elapsed_ms; // Cộng dồn thời gian

    return Stage1Output(grayImg, input.getImageId());
}
