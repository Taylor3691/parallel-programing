#include "V0-preprocessing.hpp"

#include <chrono>
#include <algorithm>
#include <cmath>
#include <vector>

// ==========================================
// Constructors & Destructor
// ==========================================

V0PreprocessingController::V0PreprocessingController() = default;

V0PreprocessingController::~V0PreprocessingController() = default;

// ==========================================
// Getters & Setters quản lý thời gian
// ==========================================

const PreprocessingTiming& V0PreprocessingController::getTiming() const {
    return m_timing;
}

void V0PreprocessingController::setTiming(const PreprocessingTiming& timing) {
    m_timing = timing;
}

double V0PreprocessingController::getGrayscaleTime() const {
    return m_timing.grayscale_time_ms;
}

double V0PreprocessingController::getBlurTime() const {
    return m_timing.blur_time_ms;
}

double V0PreprocessingController::getTotalTime() const {
    return m_timing.grayscale_time_ms + m_timing.blur_time_ms;
}

void V0PreprocessingController::resetTiming() {
    m_timing = PreprocessingTiming{};
}

// ==========================================
// Các hàm khuôn mẫu kế thừa từ Service
// ==========================================

std::string V0PreprocessingController::getName() const {
    return "V0PreprocessingController";
}

double V0PreprocessingController::getExecutionTime() const {
    return getTotalTime();
}

Output* V0PreprocessingController::execute(const Input* input) const {
    if (!input) return nullptr;
    const auto* stage1Input = dynamic_cast<const Stage1Input*>(input);
    if (!stage1Input) return nullptr;

    // Quy trình tiền xử lý tiêu chuẩn V0: Grayscale -> Blur
    auto* nonConstThis = const_cast<V0PreprocessingController*>(this);
    Stage1Output result = nonConstThis->V0_grayscaleThenBlur(*stage1Input);
    return new Stage1Output(result);
}

// ==========================================
// 2 Hàm kết hợp vừa Grayscale vừa Blur
// ==========================================

// 1. Chuyển xám trước, sau đó làm mờ (Grayscale -> Blur - Phiên bản V0)
Stage1Output V0PreprocessingController::V0_grayscaleThenBlur(const Stage1Input& input) {
    // Bước 1: Đổi sang ảnh xám (V0_grayscale tự đo và cộng dồn thời gian grayscale)
    Stage1Output grayOutput = V0_grayscale(input);

    // Bước 2: Làm mờ ảnh xám vừa tạo (V0_blur tự đo và cộng dồn thời gian blur)
    return V0_blur(grayOutput);
}

// Helper phản chiếu biên cho xử lý ảnh màu
static inline int V0_blur_reflect101_color(int p, int len) {
    if (len <= 1) return 0;
    while (p < 0 || p >= len) {
        if (p < 0) p = -p;
        else if (p >= len) p = 2 * len - 2 - p;
    }
    return p;
}

// Helper tạo ma trận trọng số Gaussian 5x5 cho ảnh màu
static std::vector<double> V0_blur_create_gaussian_kernel_5x5_color(double sigma = 1.0) {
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

// Helper làm mờ ảnh màu trên cả 3 kênh R, G, B
static ColorImage V0_blur_apply_gaussian_color(const ColorImage& srcColor, double sigma = 1.0) {
    int w = srcColor.getWidth();
    int h = srcColor.getHeight();
    if (w <= 0 || h <= 0) return ColorImage();

    ColorImage blurredColor(w, h);
    const int ksize = 5;
    const int radius = 2;
    std::vector<double> kernel = V0_blur_create_gaussian_kernel_5x5_color(sigma);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double sumR = 0.0, sumG = 0.0, sumB = 0.0;
            for (int ky = -radius; ky <= radius; ++ky) {
                int py = V0_blur_reflect101_color(y + ky, h);
                for (int kx = -radius; kx <= radius; ++kx) {
                    int px = V0_blur_reflect101_color(x + kx, w);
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

// 2. Làm mờ ảnh màu trước, sau đó mới chuyển sang xám (Blur -> Grayscale - Phiên bản V0)
Stage1Output V0PreprocessingController::V0_blurThenGrayscale(const Stage1Input& input) {
    // Bước 1: Làm mờ ảnh màu (lọc Gaussian trên từng kênh R, G, B)
    auto startBlur = std::chrono::high_resolution_clock::now();

    ColorImage blurredColor = V0_blur_apply_gaussian_color(input.getImage(), 1.0);

    auto endBlur = std::chrono::high_resolution_clock::now();
    double blur_ms = std::chrono::duration<double, std::milli>(endBlur - startBlur).count();
    m_timing.blur_time_ms += blur_ms; // Cộng dồn thời gian làm mờ

    // Bước 2: Chuyển ảnh màu đã làm mờ sang ảnh xám (V0_grayscale tự đo và cộng dồn thời gian grayscale)
    Stage1Input blurredInput(blurredColor, input.getImageId());
    return V0_grayscale(blurredInput);
}
