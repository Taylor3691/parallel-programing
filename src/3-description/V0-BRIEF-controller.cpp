/**
 * @file V0-BRIEF-controller.cpp
 * @brief Service controller orchestrating Stage 3 BRIEF feature description.
 * @authors Lê Đức Thành (23120165), Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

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

Stage3Input::Stage3Input() = default;

Stage3Input::Stage3Input(const GrayImage& img, const std::vector<Keypoint>& kps, const std::string& id)
    : image(img), keypoints(kps), image_id(id) {
    for (auto& kp : keypoints) {
        if (kp.image_id.empty()) {
            kp.image_id = image_id;
        }
    }
}

Stage3Input::Stage3Input(const Stage2Output& stage2Output)
    : image(stage2Output.getSourceImage()),
      keypoints(stage2Output.getKeypoints()),
      image_id(stage2Output.getImageId()) {
    // Tự động đồng bộ image_id cho từng keypoint nếu chưa có
    for (auto& kp : keypoints) {
        if (kp.image_id.empty()) {
            kp.image_id = image_id;
        }
    }
}

std::string Stage3Input::printInfo() const {
    std::ostringstream oss;
    oss << "[Stage3Input] image_id: " << (image_id.empty() ? "N/A" : image_id)
        << ", dimensions: " << image.getWidth() << "x" << image.getHeight()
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
    if (input.image.getWidth() <= 0 || input.image.getHeight() <= 0) {
        throw std::invalid_argument("[V0BriefController] Invalid image dimensions");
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

    auto* nonConstThis = const_cast<V0BriefController*>(this);

    // Trường hợp 1: Input trực tiếp là Stage3Input
    const auto* stage3_input = dynamic_cast<const Stage3Input*>(input);
    if (stage3_input) {
        Stage3Output result = nonConstThis->V0_description_BRIEF(*stage3_input, config_);
        return new Stage3Output(result);
    }

    // Trường hợp 2: Input truyền từ Stage 2 (Stage2Output)
    const auto* stage2_output = dynamic_cast<const Stage2Output*>(input);
    if (stage2_output) {
        Stage3Output result = nonConstThis->V0_description_BRIEF(*stage2_output, config_);
        return new Stage3Output(result);
    }

    throw std::invalid_argument("[V0BriefController] Input object must be of type Stage3Input or Stage2Output");
}

Stage3Output V0BriefController::V0_description_BRIEF(const Stage3Input& input) {
    return V0_description_BRIEF(input, config_);
}

Stage3Output V0BriefController::V0_description_BRIEF(const Stage3Input& input, const BriefConfig& config) {
    auto stageStart = std::chrono::high_resolution_clock::now();

    validateConfig();
    validateInput(input);

    Stage3Output result = V0__description_BRIEF(input, config);

    auto stageEnd = std::chrono::high_resolution_clock::now();
    double stage_ms = std::chrono::duration<double, std::milli>(stageEnd - stageStart).count();

    // Điền và đồng bộ thời gian vào kết quả
    result.timing.stage_total_time_ms = stage_ms;
    result.timing.total_ms = stage_ms;

    // Cập nhật thống kê min / max thời gian xử lý một ảnh
    if (processed_images_count_ == 0 || stage_ms < timing_.min_image_time_ms) {
        timing_.min_image_time_ms = stage_ms;
    }
    if (stage_ms > timing_.max_image_time_ms) {
        timing_.max_image_time_ms = stage_ms;
    }
    processed_images_count_++;

    result.timing.min_image_time_ms = timing_.min_image_time_ms;
    result.timing.max_image_time_ms = timing_.max_image_time_ms;

    // Cộng dồn thời gian vào controller (như Stage 2)
    timing_.pattern_ms += result.timing.pattern_ms;
    timing_.border_check_ms += result.timing.border_check_ms;
    timing_.descriptor_ms += result.timing.descriptor_ms;
    timing_.brief_algorithm_time_ms += result.timing.brief_algorithm_time_ms;
    timing_.stage_total_time_ms += stage_ms;
    timing_.total_ms = timing_.stage_total_time_ms;

    execution_time_ms_ = stage_ms;
    return result;
}

Stage3Output V0BriefController::V0_description_BRIEF(const Stage2Output& stage2Output) {
    Stage3Input s3Input(stage2Output);
    return V0_description_BRIEF(s3Input, config_);
}

Stage3Output V0BriefController::V0_description_BRIEF(const Stage2Output& stage2Output, const BriefConfig& config) {
    Stage3Input s3Input(stage2Output);
    return V0_description_BRIEF(s3Input, config);
}

const Stage3Timing& V0BriefController::getTiming() const {
    return timing_;
}

double V0BriefController::getStageTotalTime() const {
    return timing_.stage_total_time_ms;
}

double V0BriefController::getAlgorithmTime() const {
    return timing_.brief_algorithm_time_ms;
}

double V0BriefController::getPatternTime() const {
    return timing_.pattern_ms;
}

double V0BriefController::getBorderCheckTime() const {
    return timing_.border_check_ms;
}

double V0BriefController::getDescriptorTime() const {
    return timing_.descriptor_ms;
}

double V0BriefController::getMinImageTime() const {
    return timing_.min_image_time_ms;
}

double V0BriefController::getMaxImageTime() const {
    return timing_.max_image_time_ms;
}

void V0BriefController::resetTiming() {
    timing_ = Stage3Timing{};
    processed_images_count_ = 0;
    execution_time_ms_ = 0.0;
}

std::string V0BriefController::getName() const {
    return "V0BriefController";
}

double V0BriefController::getExecutionTime() const {
    return execution_time_ms_;
}
