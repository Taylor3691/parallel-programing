/**
 * @file V0-data.cpp
 * @brief Data structures, PointCorrespondence, and Stage 5 Input/Output implementations.
 * @authors Lê Đức Thành (23120165), Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-homography.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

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

