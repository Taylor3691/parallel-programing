#include "V0-homography.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

// =========================================================================
// Stage5Input implementation
// =========================================================================

Stage5Input::Stage5Input() = default;

Stage5Input::Stage5Input(
    const std::vector<PointCorrespondence>& corrs,
    const std::string& id_a,
    const std::string& id_b,
    int w_a, int h_a,
    int w_b, int h_b
) : correspondences(corrs),
    image_id_a(id_a),
    image_id_b(id_b),
    width_a(w_a),
    height_a(h_a),
    width_b(w_b),
    height_b(h_b) {
}

Stage5Input::Stage5Input(const Stage4Input& stage4Input, const Stage4Output& stage4Output)
    : image_id_a(stage4Input.image_id_a),
      image_id_b(stage4Input.image_id_b) {
    correspondences.reserve(stage4Output.matches.size());
    for (const auto& m : stage4Output.matches) {
        if (m.index_a < stage4Input.descriptors_a.size() &&
            m.index_b < stage4Input.descriptors_b.size()) {
            PointCorrespondence corr;
            corr.pt_a = Point2D(stage4Input.descriptors_a[m.index_a].keypoint);
            corr.pt_b = Point2D(stage4Input.descriptors_b[m.index_b].keypoint);
            correspondences.push_back(corr);
        }
    }
}

Stage5Input::Stage5Input(
    const std::vector<Match>& matches,
    const std::vector<DescribedKeypoint>& desc_a,
    const std::vector<DescribedKeypoint>& desc_b,
    const std::string& id_a,
    const std::string& id_b
) : image_id_a(id_a),
    image_id_b(id_b) {
    correspondences.reserve(matches.size());
    for (const auto& m : matches) {
        if (m.index_a < desc_a.size() && m.index_b < desc_b.size()) {
            PointCorrespondence corr;
            corr.pt_a = Point2D(desc_a[m.index_a].keypoint);
            corr.pt_b = Point2D(desc_b[m.index_b].keypoint);
            correspondences.push_back(corr);
        }
    }
}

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

    auto* nonConstThis = const_cast<V0HomographyController*>(this);
    Stage5Output result = nonConstThis->V0_estimate_homography(*stage5_input, config_);
    return new Stage5Output(result);
}

Stage5Output V0HomographyController::V0_estimate_homography(const Stage5Input& input) {
    return V0_estimate_homography(input, config_);
}

Stage5Output V0HomographyController::V0_estimate_homography(const Stage5Input& input, const HomographyConfig& config) {
    validateConfig();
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

