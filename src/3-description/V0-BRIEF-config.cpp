/**
 * @file V0-BRIEF-config.cpp
 * @brief Configuration loading and persistence for Stage 3 BRIEF descriptor.
 * @authors Lê Đức Thành (23120165), Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-BRIEF.hpp"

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

BriefConfig load_brief_config(const std::string& path) {
    BriefConfig config;
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "[BriefConfig] Warning: could not open config file " << path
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
        std::string val_lower = to_lower(val);

        if (key == "descriptor_bits") {
            try { config.descriptor_bits = std::stoi(val); }
            catch (...) {}
        }
        else if (key == "patch_radius") {
            try { config.patch_radius = std::stoi(val); }
            catch (...) {}
        }
        else if (key == "use_keypoint_angle") {
            config.use_keypoint_angle = (val_lower == "true" || val_lower == "1" || val_lower == "yes");
        }
        else if (key == "seed" || key == "pattern_seed") {
            try {
                if (val_lower.rfind("0x", 0) == 0) {
                    config.pattern_seed = static_cast<uint32_t>(std::stoul(val, nullptr, 16));
                }
                else {
                    config.pattern_seed = static_cast<uint32_t>(std::stoul(val, nullptr, 10));
                }
            }
            catch (...) {}
        }
        else if (key == "border_mode") {
            if (val_lower == "reject") {
                config.border_mode = BriefBorderMode::Reject;
            }
        }
    }

    return config;
}

bool save_brief_config(const std::string& path, const BriefConfig& config) {
    std::ofstream file(path);
    if (!file.is_open()) return false;

    file << "# Stage 3 - Keypoint Description (BRIEF-256) Configuration\n";
    file << "[description]\n";
    file << "descriptor_bits = " << config.descriptor_bits << "\n";
    file << "patch_radius = " << config.patch_radius << "\n";
    file << "use_keypoint_angle = " << (config.use_keypoint_angle ? "true" : "false") << "\n";
    file << "seed = " << config.pattern_seed << "\n";
    file << "border_mode = reject\n";

    return true;
}
