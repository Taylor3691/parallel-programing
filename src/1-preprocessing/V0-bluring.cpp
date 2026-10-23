#include "V0-preprocessing.hpp"

#include <chrono>
#include <algorithm>
#include <cmath>
#include <vector>

// Helper phản chiếu biên BORDER_REFLECT_101
static inline int V0_blur_reflect101(int p, int len) {
    if (len <= 1) return 0;
    while (p < 0 || p >= len) {
        if (p < 0) p = -p;
        else if (p >= len) p = 2 * len - 2 - p;
    }
    return p;
}

// Helper tạo ma trận trọng số Gaussian 5x5, sigma = 1.0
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

// 1. Làm mờ ảnh từ ảnh xám Stage1Output (Phiên bản V0)
Stage1Output V0PreprocessingController::V0_blur(const Stage1Output& input) {
    auto startTime = std::chrono::high_resolution_clock::now();

    GrayImage blurredImg = V0_blur_apply_gaussian_gray(input.getGrayImage(), 1.0);

    auto endTime = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(endTime - startTime).count();
    m_timing.blur_time_ms += elapsed_ms; // Cộng dồn thời gian làm mờ

    return Stage1Output(blurredImg, input.getImageId());
}

// 2. Làm mờ ảnh từ ảnh màu Stage1Input (chuyển xám rồi làm mờ - Phiên bản V0)
Stage1Output V0PreprocessingController::V0_blur(const Stage1Input& input) {
    // Chuyển ảnh màu sang xám trước
    Stage1Output grayOut = V0_grayscale(input);

    // Sau đó làm mờ ảnh xám
    return V0_blur(grayOut);
}
