/**
 * @file V0-homography-config.cpp
 * @brief Configuration loading, saving, and validation for Stage 5 Homography estimation.
 * @authors Lê Đức Thành (23120165), Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-homography.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <iostream>

namespace {

    std::string trim(const std::string& str) {
        auto first = str.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) return "";
        auto last = str.find_last_not_of(" \t\r\n");
        return str.substr(first, (last - first + 1));
    }

    std::string strip_comments(const std::string& line) {
        size_t hash_pos = line.find('#');
        size_t semi_pos = line.find(';');
        size_t cut_pos = std::min(hash_pos, semi_pos);
        if (cut_pos != std::string::npos) {
            return line.substr(0, cut_pos);
        }
        return line;
    }

    std::string to_lower(std::string s) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return s;
    }

} // namespace

HomographyConfig load_homography_config(const std::string& path) {
    HomographyConfig config;
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "[HomographyConfig] Warning: could not open config file " << path
                  << ", using defaults." << std::endl;
        return config;
    }

    std::string line;
    std::string current_section;

    while (std::getline(file, line)) {
        line = trim(strip_comments(line));
        if (line.empty()) continue;

        if (line.front() == '[' && line.back() == ']') {
            current_section = to_lower(trim(line.substr(1, line.size() - 2)));
            continue;
        }

        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;

        std::string key = to_lower(trim(line.substr(0, eq)));
        std::string val = trim(line.substr(eq + 1));

        if (key == "max_iterations" || key == "iterations") {
            try { config.max_iterations = std::stoi(val); }
            catch (...) {}
        }
        else if (key == "inlier_threshold" || key == "threshold") {
            try { config.inlier_threshold = std::stod(val); }
            catch (...) {}
        }
        else if (key == "seed") {
            try { config.seed = static_cast<uint32_t>(std::stoul(val)); }
            catch (...) {}
        }
    }

    return config;
}

bool save_homography_config(const std::string& path, const HomographyConfig& config) {
    std::ofstream file(path);
    if (!file.is_open()) return false;

    file << "# Stage 5 - Homography Estimation (RANSAC V0) Configuration\n";
    file << "[homography]\n";
    file << "max_iterations = " << config.max_iterations << "\n";
    file << "inlier_threshold = " << config.inlier_threshold << "\n";
    file << "seed = " << config.seed << "\n";

    return true;
}
