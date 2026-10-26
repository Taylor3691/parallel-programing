/**
 * @file V0-preprocessing-controller.cpp
 * @brief Service controller orchestrating Stage 1 Preprocessing pipeline execution.
 * @authors Nguyễn Tấn Hùng (23122007), Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-preprocessing.hpp"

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
    // Bước 1: Đổi sang ảnh xám (V0_grayscale trong V0-grayscale.cpp)
    Stage1Output grayOutput = V0_grayscale(input);

    // Bước 2: Làm mờ ảnh xám vừa tạo (V0_blur trong V0-bluring.cpp)
    return V0_blur(grayOutput);
}

// 2. Làm mờ ảnh màu trước, sau đó mới chuyển sang xám (Blur -> Grayscale - Phiên bản V0)
Stage1Output V0PreprocessingController::V0_blurThenGrayscale(const Stage1Input& input) {
    // Sử dụng trực tiếp hàm V0_blur(Stage1Input) từ V0-bluring.cpp
    return V0_blur(input);
}
