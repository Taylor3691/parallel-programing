#include "V0-BRIEF.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

// =========================================================================
// Stage3Input implementation
// =========================================================================

std::string Stage3Input::printInfo() const {
    std::ostringstream oss;
    oss << "[Stage3Input] image_id: " << (image_id.empty() ? "N/A" : image_id)
        << ", dimensions: " << image.width << "x" << image.height
        << ", keypoints: " << keypoints.size();
    return oss.str();
}

Object* Stage3Input::clone() const {
    return new Stage3Input(*this);
}

void Stage3Input::clear() {
    image.clear();
    keypoints.clear();
    image_id.clear();
}

// =========================================================================
// Stage3Output implementation
// =========================================================================

std::string Stage3Output::printInfo() const {
    std::ostringstream oss;
    oss << "[Stage3Output] descriptors: " << descriptors.size()
        << ", skipped border: " << skipped_border_keypoints
        << ", total time: " << std::fixed << std::setprecision(3) << timing.total_ms << " ms";
    return oss.str();
}

Object* Stage3Output::clone() const {
    return new Stage3Output(*this);
}

void Stage3Output::clear() {
    descriptors.clear();
    skipped_border_keypoints = 0;
    timing = Stage3Timing{};
}

bool Stage3Output::saveToCsv(const std::string& filepath) const {
    std::ofstream file(filepath);
    if (!file.is_open()) return false;

    // Header
    file << "image_id,x,y,response,scale,angle,w0,w1,w2,w3,w4,w5,w6,w7\n";
    for (const auto& dk : descriptors) {
        file << dk.keypoint.image_id << ","
             << dk.keypoint.x << ","
             << dk.keypoint.y << ","
             << dk.keypoint.response << ","
             << dk.keypoint.scale << ","
             << dk.keypoint.angle;
        for (std::size_t w = 0; w < BriefDescriptor::kWordCount; ++w) {
            file << "," << dk.descriptor.words[w];
        }
        file << "\n";
    }
    return true;
}

bool Stage3Output::saveToJson(const std::string& filepath) const {
    std::ofstream file(filepath);
    if (!file.is_open()) return false;

    file << "{\n";
    file << "  \"stage\": \"Stage 3 - BRIEF Description\",\n";
    file << "  \"version\": \"V0-CPU\",\n";
    file << "  \"total_descriptors\": " << descriptors.size() << ",\n";
    file << "  \"skipped_border_keypoints\": " << skipped_border_keypoints << ",\n";
    file << "  \"timing\": {\n";
    file << "    \"pattern_ms\": " << timing.pattern_ms << ",\n";
    file << "    \"border_check_ms\": " << timing.border_check_ms << ",\n";
    file << "    \"descriptor_ms\": " << timing.descriptor_ms << ",\n";
    file << "    \"total_ms\": " << timing.total_ms << "\n";
    file << "  },\n";
    file << "  \"descriptors\": [\n";

    for (std::size_t i = 0; i < descriptors.size(); ++i) {
        const auto& dk = descriptors[i];
        file << "    {\n";
        file << "      \"image_id\": \"" << dk.keypoint.image_id << "\",\n";
        file << "      \"x\": " << dk.keypoint.x << ",\n";
        file << "      \"y\": " << dk.keypoint.y << ",\n";
        file << "      \"response\": " << dk.keypoint.response << ",\n";
        file << "      \"scale\": " << dk.keypoint.scale << ",\n";
        file << "      \"angle\": " << dk.keypoint.angle << ",\n";
        file << "      \"words\": [";
        for (std::size_t w = 0; w < BriefDescriptor::kWordCount; ++w) {
            file << dk.descriptor.words[w] << (w + 1 < BriefDescriptor::kWordCount ? ", " : "");
        }
        file << "]\n";
        file << "    }" << (i + 1 < descriptors.size() ? "," : "") << "\n";
    }
    file << "  ]\n";
    file << "}\n";

    return true;
}

// =========================================================================
// V0BriefController implementation
// =========================================================================

V0BriefController::V0BriefController(BriefConfig config)
    : config_(config) {
    validateConfig();
}

void V0BriefController::validateConfig() const {
    if (config_.descriptor_bits != 256) {
        throw std::invalid_argument("[V0BriefController] descriptor_bits must be exactly 256 for BRIEF-256");
    }
    if (config_.patch_radius <= 0) {
        throw std::invalid_argument("[V0BriefController] patch_radius must be positive");
    }
}

void V0BriefController::validateInput(const Stage3Input& input) const {
    if (input.image.empty()) {
        throw std::invalid_argument("[V0BriefController] Input image is empty");
    }
    if (input.image.width <= 0 || input.image.height <= 0) {
        throw std::invalid_argument("[V0BriefController] Invalid image dimensions");
    }
    if (input.image.data.size() < static_cast<std::size_t>(input.image.width * input.image.height)) {
        throw std::invalid_argument("[V0BriefController] Image data buffer size does not match width * height");
    }
}

void V0BriefController::appendDescriptor(
    Stage3Output& output,
    const DescribedKeypoint& described_keypoint
) const {
    output.descriptors.push_back(described_keypoint);
}

Output* V0BriefController::execute(const Input* input) const {
    if (!input) {
        throw std::invalid_argument("[V0BriefController] Null input pointer provided");
    }

    const auto* stage3_input = dynamic_cast<const Stage3Input*>(input);
    if (!stage3_input) {
        throw std::invalid_argument("[V0BriefController] Input object is not of type Stage3Input");
    }

    validateConfig();
    validateInput(*stage3_input);

    Stage3Output result = V0__description_BRIEF(*stage3_input, config_);
    execution_time_ms_ = result.timing.total_ms;

    return new Stage3Output(result);
}

std::string V0BriefController::getName() const {
    return "V0BriefController";
}

double V0BriefController::getExecutionTime() const {
    return execution_time_ms_;
}
