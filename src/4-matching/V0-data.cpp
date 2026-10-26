/**
 * @file V0-data.cpp
 * @brief Data structures and serialization helpers for Stage 4 Input/Output and Match.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-mactching.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>

// =========================================================================
// Stage4Input implementation
// =========================================================================

Stage4Input::Stage4Input() = default;

Stage4Input::Stage4Input(
    const std::vector<DescribedKeypoint>& desc_a,
    const std::vector<DescribedKeypoint>& desc_b,
    const std::string& id_a,
    const std::string& id_b
) : descriptors_a(desc_a),
    descriptors_b(desc_b),
    image_id_a(id_a),
    image_id_b(id_b) {
}

Stage4Input::Stage4Input(
    const Stage3Output& output_a,
    const Stage3Output& output_b,
    const std::string& id_a,
    const std::string& id_b
) : descriptors_a(output_a.descriptors),
    descriptors_b(output_b.descriptors),
    image_id_a(id_a),
    image_id_b(id_b) {
}

std::string Stage4Input::getType() const {
    return "Stage4Input";
}

std::string Stage4Input::printInfo() const {
    std::ostringstream oss;
    oss << "[Stage4Input] Image A: " << (image_id_a.empty() ? "N/A" : image_id_a)
        << " (" << descriptors_a.size() << " descriptors)"
        << ", Image B: " << (image_id_b.empty() ? "N/A" : image_id_b)
        << " (" << descriptors_b.size() << " descriptors)";
    return oss.str();
}

Object* Stage4Input::clone() const {
    return new Stage4Input(*this);
}

void Stage4Input::clear() {
    descriptors_a.clear();
    descriptors_b.clear();
    image_id_a.clear();
    image_id_b.clear();
}

bool Stage4Input::empty() const {
    return descriptors_a.empty() || descriptors_b.empty();
}

// =========================================================================
// Stage4Output implementation
// =========================================================================

Stage4Output::Stage4Output() = default;

std::string Stage4Output::getType() const {
    return "Stage4Output";
}

std::string Stage4Output::printInfo() const {
    std::ostringstream oss;
    oss << "[Stage4Output] Matches: " << matches.size()
        << ", Query descriptors: " << query_count
        << ", Candidate descriptors: " << candidate_count
        << ", Rejected: " << rejected_count
        << ", Total time: " << std::fixed << std::setprecision(3) << timing.total_ms << " ms";
    return oss.str();
}

Object* Stage4Output::clone() const {
    return new Stage4Output(*this);
}

void Stage4Output::clear() {
    matches.clear();
    timing = Stage4Timing{};
    query_count = 0;
    candidate_count = 0;
    rejected_count = 0;
}

bool Stage4Output::saveToCsv(const std::string& filepath) const {
    std::ofstream file(filepath);
    if (!file.is_open()) {
        return false;
    }

    file << "index_a,index_b,distance,ratio\n";
    for (const auto& m : matches) {
        file << m.index_a << ","
             << m.index_b << ","
             << m.distance << ","
             << std::fixed << std::setprecision(4) << m.ratio << "\n";
    }
    return true;
}

bool Stage4Output::saveToJson(const std::string& filepath) const {
    std::ofstream file(filepath);
    if (!file.is_open()) {
        return false;
    }

    file << "{\n";
    file << "  \"total_matches\": " << matches.size() << ",\n";
    file << "  \"query_count\": " << query_count << ",\n";
    file << "  \"candidate_count\": " << candidate_count << ",\n";
    file << "  \"rejected_count\": " << rejected_count << ",\n";
    file << "  \"timing\": {\n";
    file << "    \"validation_ms\": " << timing.validation_ms << ",\n";
    file << "    \"hamming_ms\": " << timing.hamming_ms << ",\n";
    file << "    \"search_ms\": " << timing.search_ms << ",\n";
    file << "    \"filtering_ms\": " << timing.filtering_ms << ",\n";
    file << "    \"total_ms\": " << timing.total_ms << "\n";
    file << "  },\n";
    file << "  \"matches\": [\n";
    for (std::size_t i = 0; i < matches.size(); ++i) {
        const auto& m = matches[i];
        file << "    {\n";
        file << "      \"index_a\": " << m.index_a << ",\n";
        file << "      \"index_b\": " << m.index_b << ",\n";
        file << "      \"distance\": " << m.distance << ",\n";
        file << "      \"ratio\": " << std::fixed << std::setprecision(4) << m.ratio << "\n";
        file << "    }" << (i + 1 < matches.size() ? "," : "") << "\n";
    }
    file << "  ]\n";
    file << "}\n";

    return true;
}

