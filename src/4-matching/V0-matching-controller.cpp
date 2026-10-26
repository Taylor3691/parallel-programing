/**
 * @file V0-matching-controller.cpp
 * @brief Service controller orchestrating Stage 4 Feature Matching.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-mactching.hpp"

#include <stdexcept>

// =========================================================================
// V0BruteMatchingController implementation
// =========================================================================

V0BruteMatchingController::V0BruteMatchingController(MatchingConfig config)
    : config_(config) {
    validateConfig();
}

void V0BruteMatchingController::validateConfig() const {
    if (config_.max_hamming_distance < 0 || config_.max_hamming_distance > 256) {
        throw std::invalid_argument("[V0BruteMatchingController] max_hamming_distance must be between 0 and 256");
    }
    if (config_.ratio_threshold <= 0.0f || config_.ratio_threshold > 1.0f) {
        throw std::invalid_argument("[V0BruteMatchingController] ratio_threshold must be in the range (0.0, 1.0]");
    }
}

void V0BruteMatchingController::validateInput(const Stage4Input& input) const {
    if (input.descriptors_a.empty() || input.descriptors_b.empty()) {
        throw std::invalid_argument("[V0BruteMatchingController] Input descriptors must not be empty");
    }
}

void V0BruteMatchingController::appendMatch(Stage4Output& output, const Match& match) const {
    output.matches.push_back(match);
}

Output* V0BruteMatchingController::execute(const Input* input) const {
    if (!input) {
        throw std::invalid_argument("[V0BruteMatchingController] Null input pointer provided");
    }

    const auto* stage4_input = dynamic_cast<const Stage4Input*>(input);
    if (!stage4_input) {
        throw std::invalid_argument("[V0BruteMatchingController] Input object must be of type Stage4Input");
    }

    auto* nonConstThis = const_cast<V0BruteMatchingController*>(this);
    Stage4Output result = nonConstThis->V0_match(*stage4_input, config_);
    return new Stage4Output(result);
}

std::string V0BruteMatchingController::getName() const {
    return "V0BruteMatchingController";
}

double V0BruteMatchingController::getExecutionTime() const {
    return execution_time_ms_;
}

Stage4Output V0BruteMatchingController::V0_match(const Stage4Input& input) {
    return V0_match(input, config_);
}

Stage4Output V0BruteMatchingController::V0_match(const Stage4Input& input, const MatchingConfig& config) {
    validateConfig();

    if (input.empty()) {
        Stage4Output empty_out;
        empty_out.query_count = input.descriptors_a.size();
        empty_out.candidate_count = input.descriptors_b.size();
        execution_time_ms_ = 0.0;
        return empty_out;
    }

    Stage4Output result = V0__matching_brute_force(input, config);

    // Cộng dồn thời gian vào bộ nhớ timing của controller
    timing_.validation_ms += result.timing.validation_ms;
    timing_.hamming_ms += result.timing.hamming_ms;
    timing_.search_ms += result.timing.search_ms;
    timing_.filtering_ms += result.timing.filtering_ms;
    timing_.total_ms += result.timing.total_ms;

    execution_time_ms_ = result.timing.total_ms;
    return result;
}

const Stage4Timing& V0BruteMatchingController::getTiming() const {
    return timing_;
}

double V0BruteMatchingController::getTotalTime() const {
    return timing_.total_ms;
}

double V0BruteMatchingController::getValidationTime() const {
    return timing_.validation_ms;
}

double V0BruteMatchingController::getHammingTime() const {
    return timing_.hamming_ms;
}

double V0BruteMatchingController::getSearchTime() const {
    return timing_.search_ms;
}

double V0BruteMatchingController::getFilteringTime() const {
    return timing_.filtering_ms;
}

void V0BruteMatchingController::resetTiming() {
    timing_ = Stage4Timing{};
    execution_time_ms_ = 0.0;
}
