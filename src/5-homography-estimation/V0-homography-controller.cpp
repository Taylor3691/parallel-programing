/**
 * @file V0-homography-controller.cpp
 * @brief Service controller orchestrating Stage 5 Homography estimation.
 * @authors Lê Đức Thành (23120165), Hoàng Ngọc (23120146)
 * @date 2026-10-25
 */

#include "V0-homography.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

// =========================================================================
// V0HomographyController implementation
// =========================================================================

V0HomographyController::V0HomographyController(HomographyConfig config)
    : config_(config) {
    validateConfig();
}

void V0HomographyController::validateConfig(const HomographyConfig& config) const {
    if (config.max_iterations <= 0) {
        throw std::invalid_argument("[V0HomographyController] max_iterations must be positive");
    }
    if (!std::isfinite(config.inlier_threshold) || config.inlier_threshold <= 0.0) {
        throw std::invalid_argument("[V0HomographyController] inlier_threshold must be positive and finite");
    }
}

void V0HomographyController::validateConfig() const {
    validateConfig(config_);
}

void V0HomographyController::validateInput(const Stage5Input& input) const {
    if (input.correspondences.size() < 4) {
        throw std::invalid_argument("[V0HomographyController] At least 4 point correspondences required for homography estimation");
    }
    if (!V0__homography_validate_input(input)) {
        throw std::invalid_argument("[V0HomographyController] Input contains invalid or non-finite coordinates");
    }
}

Output* V0HomographyController::execute(const Input* input) const {
    if (!input) {
        throw std::invalid_argument("[V0HomographyController] Null input pointer provided");
    }

    const auto* stage5_input = dynamic_cast<const Stage5Input*>(input);
    if (!stage5_input) {
        throw std::invalid_argument("[V0HomographyController] Input object is not of type Stage5Input");
    }

    auto* nonConstThis = const_cast<V0HomographyController*>(this);
    Stage5Output result = nonConstThis->V0_estimate_homography(*stage5_input, config_);
    return new Stage5Output(result);
}

Stage5Output V0HomographyController::V0_estimate_homography(const Stage5Input& input) {
    return V0_estimate_homography(input, config_);
}

Stage5Output V0HomographyController::V0_estimate_homography(const Stage5Input& input, const HomographyConfig& config) {
    validateConfig(config);
    validateInput(input);

    Stage5Output result = V0__homography_RANSAC(input, config);

    timing_.sampling_ms += result.timing.sampling_ms;
    timing_.dlt_solve_ms += result.timing.dlt_solve_ms;
    timing_.evaluation_ms += result.timing.evaluation_ms;
    timing_.total_ms += result.timing.total_ms;

    execution_time_ms_ = result.timing.total_ms;
    return result;
}

Stage5Output V0HomographyController::V0_estimate_homography(const Stage4Input& stage4Input, const Stage4Output& stage4Output) {
    Stage5Input s5Input(stage4Input, stage4Output);
    return V0_estimate_homography(s5Input, config_);
}

Stage5Output V0HomographyController::V0_estimate_homography(const Stage4Input& stage4Input, const Stage4Output& stage4Output, const HomographyConfig& config) {
    Stage5Input s5Input(stage4Input, stage4Output);
    return V0_estimate_homography(s5Input, config);
}

const Stage5Timing& V0HomographyController::getTiming() const {
    return timing_;
}

double V0HomographyController::getTotalTime() const {
    return timing_.total_ms;
}

double V0HomographyController::getSamplingTime() const {
    return timing_.sampling_ms;
}

double V0HomographyController::getDltSolveTime() const {
    return timing_.dlt_solve_ms;
}

double V0HomographyController::getEvaluationTime() const {
    return timing_.evaluation_ms;
}

void V0HomographyController::resetTiming() {
    timing_ = Stage5Timing{};
    execution_time_ms_ = 0.0;
}

std::string V0HomographyController::getName() const {
    return "V0HomographyController";
}

double V0HomographyController::getExecutionTime() const {
    return execution_time_ms_;
}
