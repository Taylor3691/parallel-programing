/**
 * @file V0-warping-blending-controller.cpp
 * @brief Service controller orchestrating Stage 6 Warping & Blending.
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-10-25
 */

#include "V0-warping-blending.hpp"

#include <chrono>
#include <stdexcept>

// =========================================================================
// Warping and Blending Process
// =========================================================================

Stage6Output V0__warping_blending_process(
    const Stage6Input& input,
    const WarpingBlendingConfig& config
) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();

    // Bước 1: Kiểm tra input, tính canvas và warp cả hai ảnh lên canvas chung.
    Stage6Output out = V0__warping_blending_warp(input, config);

    // Bước 2: Feather blending và đo thời gian riêng của bước trộn màu.
    const auto blend_start = Clock::now();
    out.panorama = V0__warping_blending_feather(out.warped_a, out.warped_b, out.mask_a, out.mask_b);
    out.timing.blending_ms = std::chrono::duration<double, std::milli>(Clock::now() - blend_start).count();

    // Tổng Stage 6 bao gồm kiểm tra input, canvas, cấp phát, warp và blend.
    out.timing.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return out;
}

// =========================================================================
// V0WarpingBlendingController implementation
// =========================================================================

V0WarpingBlendingController::V0WarpingBlendingController(WarpingBlendingConfig config)
    : config_(config) {
    if (config_.max_canvas_pixels == 0) {
        throw std::invalid_argument("max_canvas_pixels phai duong");
    }
}

Output* V0WarpingBlendingController::execute(const Input* input) const {
    // dynamic_cast đồng thời từ chối con trỏ null và đối tượng sai kiểu.
    const auto* stage6 = dynamic_cast<const Stage6Input*>(input);
    if (!stage6) {
        throw std::invalid_argument("Can con tro Stage6Input khac null");
    }

    // Tuân theo Service: bên gọi sở hữu Output* và phải giải phóng sau khi dùng.
    return new Stage6Output(V0_warping_blending(*stage6));
}

Stage6Output V0WarpingBlendingController::V0_warping_blending(const Stage6Input& input) const {
    Stage6Output out = V0__warping_blending_process(input, config_);

    // Controller cộng dồn nhiều lần chạy; output vẫn giữ timing riêng từng lần.
    timing_.canvas_ms += out.timing.canvas_ms;
    timing_.warping_ms += out.timing.warping_ms;
    timing_.blending_ms += out.timing.blending_ms;
    timing_.total_ms += out.timing.total_ms;

    // Service trả thời gian lần gần nhất, khác với getTotalTime() cộng dồn.
    execution_time_ms_ = out.timing.total_ms;
    return out;
}

std::string V0WarpingBlendingController::getName() const {
    return "V0WarpingBlendingController";
}

double V0WarpingBlendingController::getExecutionTime() const {
    return execution_time_ms_;
}

void V0WarpingBlendingController::resetTiming() {
    timing_ = Stage6Timing{};
    execution_time_ms_ = 0.0;
}
