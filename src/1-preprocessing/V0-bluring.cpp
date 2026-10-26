/**
 * @file V0-bluring.cpp
 * @brief Gaussian blur filtering (5x5, sigma=1.0) with reflect101 boundary handling.
 * @authors Nguyễn Tấn Hùng (23122007), Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-preprocessing.hpp"

#include <chrono>
#include <algorithm>
#include <cmath>
#include <vector>

// Helper phản chiếu biên BORDER_REFLECT_101 (dùng chung cho cả ảnh xám và ảnh màu)
static inline int V0_blur_reflect101(int p, int len) {
    if (len <= 1) return 0;
    while (p < 0 || p >= len) {
        if (p < 0) p = -p;
        else if (p >= len) p = 2 * len - 2 - p;
    }
    return p;
}

// Helper tạo ma trận trọng số Gaussian 5x5, sigma = 1.0 (dùng chung cho cả ảnh xám và ảnh màu)
static std::vector<double> V0_blur_create_gaussian_kernel_5x5(double sigma = 1.0) {
    const int ksize = 5;
    const int radius = 2;
    std::vector<double> weights(ksize * ksize);
    double sum = 0.0;
    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            double w = std::exp(-(x * x + y * y) / (2.0 * sigma * sigma));
            weights[(y + radius) * ksize + (x + radius)] = w;
            sum += w;
        }
    }
    for (double& w : weights) {
        w /= sum;
    }
    return weights;
}

// Helper thực hiện lọc làm mờ Gaussian trên ảnh mức xám GrayImage
static GrayImage V0_blur_apply_gaussian_gray(const GrayImage& src, double sigma = 1.0) {
    int w = src.getWidth();
    int h = src.getHeight();
    if (w <= 0 || h <= 0) return GrayImage();

    GrayImage dst(w, h);
    const int ksize = 5;
    const int radius = 2;
    std::vector<double> kernel = V0_blur_create_gaussian_kernel_5x5(sigma);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double sum = 0.0;
            for (int ky = -radius; ky <= radius; ++ky) {
                int py = V0_blur_reflect101(y + ky, h);
                for (int kx = -radius; kx <= radius; ++kx) {
                    int px = V0_blur_reflect101(x + kx, w);
                    sum += src.at(px, py) * kernel[(ky + radius) * ksize + (kx + radius)];
                }
            }
            dst.setPixel(x, y, static_cast<uint8_t>(std::clamp(std::round(sum), 0.0, 255.0)));
        }
    }
    return dst;
}

// Helper thực hiện lọc làm mờ Gaussian trên ảnh màu ColorImage (3 kênh R, G, B)
static ColorImage V0_blur_apply_gaussian_color(const ColorImage& srcColor, double sigma = 1.0) {
    int w = srcColor.getWidth();
    int h = srcColor.getHeight();
    if (w <= 0 || h <= 0) return ColorImage();

    ColorImage blurredColor(w, h);
    const int ksize = 5;
    const int radius = 2;
    std::vector<double> kernel = V0_blur_create_gaussian_kernel_5x5(sigma);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double sumR = 0.0, sumG = 0.0, sumB = 0.0;
            for (int ky = -radius; ky <= radius; ++ky) {
                int py = V0_blur_reflect101(y + ky, h);
                for (int kx = -radius; kx <= radius; ++kx) {
                    int px = V0_blur_reflect101(x + kx, w);
                    uint8_t r = 0, g = 0, b = 0;
                    srcColor.getPixel(px, py, r, g, b);
                    double wgt = kernel[(ky + radius) * ksize + (kx + radius)];
                    sumR += r * wgt;
                    sumG += g * wgt;
                    sumB += b * wgt;
                }
            }
            blurredColor.setPixel(x, y,
                static_cast<uint8_t>(std::clamp(std::round(sumR), 0.0, 255.0)),
                static_cast<uint8_t>(std::clamp(std::round(sumG), 0.0, 255.0)),
                static_cast<uint8_t>(std::clamp(std::round(sumB), 0.0, 255.0))
            );
        }
    }
    return blurredColor;
}

// 1. Làm mờ ảnh từ ảnh xám Stage1Output (Phiên bản V0)
Stage1Output V0PreprocessingController::V0_blur(const Stage1Output& input) {
    auto startTime = std::chrono::high_resolution_clock::now();

    GrayImage blurredImg = V0_blur_apply_gaussian_gray(input.getGrayImage(), 1.0);

    auto endTime = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(endTime - startTime).count();
    m_timing.blur_time_ms += elapsed_ms; // Cộng dồn thời gian làm mờ

    return Stage1Output(blurredImg, input.getImageId());
}

// 2. Làm mờ ảnh từ ảnh màu Stage1Input (Làm mờ màu trước rồi chuyển xám - Phiên bản V0)
Stage1Output V0PreprocessingController::V0_blur(const Stage1Input& input) {
    // Bước 1: Làm mờ ảnh màu trên cả 3 kênh R, G, B
    auto startBlur = std::chrono::high_resolution_clock::now();
    ColorImage blurredColor = V0_blur_apply_gaussian_color(input.getImage(), 1.0);
    auto endBlur = std::chrono::high_resolution_clock::now();

    double blur_ms = std::chrono::duration<double, std::milli>(endBlur - startBlur).count();
    m_timing.blur_time_ms += blur_ms; // Cộng dồn thời gian làm mờ

    // Bước 2: Chuyển ảnh màu đã làm mờ sang ảnh xám (V0_grayscale tự đo và cộng dồn thời gian grayscale)
    Stage1Input blurredInput(blurredColor, input.getImageId());
    return V0_grayscale(blurredInput);
}
