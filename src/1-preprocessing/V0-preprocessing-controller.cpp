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

    // Quy trình tiền xử lý tiêu chuẩn: Grayscale -> Blur
    auto* nonConstThis = const_cast<V0PreprocessingController*>(this);
    Stage1Output result = nonConstThis->grayscaleThenBlur(*stage1Input);
    return new Stage1Output(result);
}

// ==========================================
// 2 Hàm kết hợp vừa Grayscale vừa Blur
// ==========================================

// 1. Chuyển xám trước, sau đó làm mờ (Grayscale -> Blur)
Stage1Output V0PreprocessingController::grayscaleThenBlur(const Stage1Input& input) {
    // Bước 1: Đổi sang ảnh xám (hàm grayscale tự đo và cộng dồn thời gian grayscale)
    Stage1Output grayOutput = grayscale(input);

    // Bước 2: Làm mờ ảnh xám vừa tạo (hàm blur tự đo và cộng dồn thời gian blur)
    return blur(grayOutput);
}

// Hàm phản chiếu biên cho xử lý ảnh màu
static inline int reflect101Color(int p, int len) {
    if (len <= 1) return 0;
    while (p < 0 || p >= len) {
        if (p < 0) p = -p;
        else if (p >= len) p = 2 * len - 2 - p;
    }
    return p;
}

// Tạo ma trận Gaussian 5x5
static std::vector<double> createGaussianKernel5x5Color(double sigma = 1.0) {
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

// 2. Làm mờ ảnh màu trước, sau đó mới chuyển sang xám (Blur -> Grayscale)
Stage1Output V0PreprocessingController::blurThenGrayscale(const Stage1Input& input) {
    // Bước 1: Làm mờ ảnh màu (lọc Gaussian trên từng kênh R, G, B)
    auto startBlur = std::chrono::high_resolution_clock::now();

    const ColorImage& srcColor = input.getImage();
    int w = srcColor.getWidth();
    int h = srcColor.getHeight();

    ColorImage blurredColor(w, h);
    const int ksize = 5;
    const int radius = 2;
    std::vector<double> kernel = createGaussianKernel5x5Color(1.0);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double sumR = 0.0, sumG = 0.0, sumB = 0.0;
            for (int ky = -radius; ky <= radius; ++ky) {
                int py = reflect101Color(y + ky, h);
                for (int kx = -radius; kx <= radius; ++kx) {
                    int px = reflect101Color(x + kx, w);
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

    auto endBlur = std::chrono::high_resolution_clock::now();
    double blur_ms = std::chrono::duration<double, std::milli>(endBlur - startBlur).count();
    m_timing.blur_time_ms += blur_ms; // Cộng dồn thời gian làm mờ

    // Bước 2: Chuyển ảnh màu đã làm mờ sang ảnh xám (hàm grayscale tự đo và cộng dồn thời gian grayscale)
    Stage1Input blurredInput(blurredColor, input.getImageId());
    return grayscale(blurredInput);
}

