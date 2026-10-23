#include "V0-homography.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

// =========================================================================
// Stage5Input implementation
// =========================================================================

std::string Stage5Input::printInfo() const {
    std::ostringstream oss;
    oss << "[Stage5Input] matches: " << correspondences.size()
        << ", image A (" << (image_id_a.empty() ? "N/A" : image_id_a) << "): "
        << width_a << "x" << height_a
        << ", image B (" << (image_id_b.empty() ? "N/A" : image_id_b) << "): "
        << width_b << "x" << height_b;
    return oss.str();
}

Object* Stage5Input::clone() const {
    return new Stage5Input(*this);
}

void Stage5Input::clear() {
    correspondences.clear();
    image_id_a.clear();
    image_id_b.clear();
    width_a = height_a = width_b = height_b = 0;
}

// =========================================================================
// Stage5Output implementation
// =========================================================================

std::string Stage5Output::printInfo() const {
    std::ostringstream oss;
    oss << "[Stage5Output] inliers: " << inlier_count << "/" << total_matches
        << " (" << std::fixed << std::setprecision(2) << (inlier_ratio * 100.0) << "%)"
        << ", avg error: " << std::setprecision(3) << avg_inlier_error << " px"
        << ", total time: " << timing.total_ms << " ms";
    return oss.str();
}

Object* Stage5Output::clone() const {
    return new Stage5Output(*this);
}

void Stage5Output::clear() {
    homography = HomographyMatrix{};
    inlier_indices.clear();
    total_matches = 0;
    inlier_count = 0;
    inlier_ratio = 0.0;
    avg_inlier_error = 0.0;
    iterations_used = 0;
    timing = Stage5Timing{};
}

bool Stage5Output::saveToJson(const std::string& filepath) const {
    std::ofstream file(filepath);
    if (!file.is_open()) return false;

    file << "{\n";
    file << "  \"stage\": \"Stage 5 - Homography Estimation\",\n";
    file << "  \"version\": \"V0\",\n";
    file << "  \"total_matches\": " << total_matches << ",\n";
    file << "  \"inlier_count\": " << inlier_count << ",\n";
    file << "  \"inlier_ratio\": " << inlier_ratio << ",\n";
    file << "  \"avg_inlier_error\": " << avg_inlier_error << ",\n";
    file << "  \"iterations_used\": " << iterations_used << ",\n";
    file << "  \"timing\": {\n";
    file << "    \"sampling_ms\": " << timing.sampling_ms << ",\n";
    file << "    \"dlt_solve_ms\": " << timing.dlt_solve_ms << ",\n";
    file << "    \"evaluation_ms\": " << timing.evaluation_ms << ",\n";
    file << "    \"total_ms\": " << timing.total_ms << "\n";
    file << "  },\n";

    file << "  \"homography\": [\n";
    for (int r = 0; r < 3; ++r) {
        file << "    [";
        for (int c = 0; c < 3; ++c) {
            file << std::setprecision(8) << homography.at(r, c) << (c < 2 ? ", " : "");
        }
        file << "]" << (r < 2 ? ",\n" : "\n");
    }
    file << "  ],\n";

    file << "  \"inlier_indices\": [";
    for (std::size_t i = 0; i < inlier_indices.size(); ++i) {
        file << inlier_indices[i] << (i + 1 < inlier_indices.size() ? ", " : "");
    }
    file << "]\n";
    file << "}\n";

    return true;
}

bool Stage5Output::saveToCsv(const std::string& filepath) const {
    std::ofstream file(filepath);
    if (!file.is_open()) return false;

    file << "h00,h01,h02,h10,h11,h12,h20,h21,h22\n";
    for (int i = 0; i < 9; ++i) {
        file << std::setprecision(8) << homography.data[i] << (i < 8 ? "," : "\n");
    }
    file << "inlier_index\n";
    for (int idx : inlier_indices) {
        file << idx << "\n";
    }
    return true;
}

// =========================================================================
// V0HomographyController implementation
// =========================================================================

V0HomographyController::V0HomographyController(HomographyConfig config)
    : config_(config) {
    validateConfig();
}

void V0HomographyController::validateConfig() const {
    if (config_.max_iterations <= 0) {
        throw std::invalid_argument("[V0HomographyController] max_iterations must be positive");
    }
    if (config_.inlier_threshold <= 0.0) {
        throw std::invalid_argument("[V0HomographyController] inlier_threshold must be positive");
    }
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

    validateConfig();
    validateInput(*stage5_input);

    Stage5Output result = V0__homography_RANSAC(*stage5_input, config_);
    execution_time_ms_ = result.timing.total_ms;

    return new Stage5Output(result);
}

std::string V0HomographyController::getName() const {
    return "V0HomographyController";
}

double V0HomographyController::getExecutionTime() const {
    return execution_time_ms_;
}

