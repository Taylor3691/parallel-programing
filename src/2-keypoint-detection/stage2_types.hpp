#pragma once

#include "data.hpp"
#include "image.hpp"

#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>


/**
 * @brief Represents a detected 2D keypoint feature.
 */
struct Keypoint {
    float x = 0.0f;
    float y = 0.0f;
    float response = 0.0f;
    float scale = 1.0f;
    float angle = 0.0f;
    std::string image_id;
};


/**
 * @brief Configuration parameters for Stage 2 (Keypoint Detection).
 */
struct Stage2Config {
    // Harris Corner Detector parameters
    int harris_window_size = 3;       // Size of Gaussian smoothing window for structure tensor (odd number >= 3).
                                      // Corresponding Gaussian sigma is dynamically derived as: sigma = 1.0 + 0.3 * (winSize - 3)
    float harris_k = 0.04f;           // Harris response empirical constant k (typically 0.04 - 0.06)

    // Shared parameters for NMS and filtering
    float response_threshold = 10.0f; // Minimum response threshold to consider a corner (for 8-bit [0, 255] images)
    int nms_radius = 2;               // Radius for Non-Maximum Suppression window (2 gives 5x5 window)
    int max_keypoints = 500;          // Maximum number of top keypoints to retain (<= 0 retains all detected corners, unlimited)
    int border_size = 10;             // Margin from image borders where corners are ignored
};


/**
 * @brief Detailed timing breakdown of Stage 2 processing steps (in milliseconds).
 */
struct Stage2Timing {
    double gradient_ms = 0.0;
    double structure_tensor_ms = 0.0;
    double response_map_ms = 0.0;
    double nms_ms = 0.0;
    double sorting_ms = 0.0;
    double total_ms = 0.0;

    std::string printInfo() const {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3);
        oss << "Stage 2 Timing Breakdown:\n"
            << "  - Gradient computation:   " << gradient_ms << " ms\n"
            << "  - Structure tensor smooth:" << structure_tensor_ms << " ms\n"
            << "  - Harris response map:    " << response_map_ms << " ms\n"
            << "  - NMS & candidate filter: " << nms_ms << " ms\n"
            << "  - Sorting & top-K select: " << sorting_ms << " ms\n"
            << "  -------------------------------------\n"
            << "  - Total processing time:  " << total_ms << " ms";
        return oss.str();
    }
};


/**
 * @brief Input data container for Stage 2. Inherits from Input.
 */
class Stage2Input : public Input {
public:
    GrayImage image;
    std::string image_id;

    Stage2Input() = default;
    Stage2Input(const GrayImage& img, const std::string& id = "")
        : image(img), image_id(id) {
    }

    std::string getType() const override {
        return "Stage2Input";
    }

    std::string printInfo() const override {
        return "Stage2Input [image_id: " + image_id +
            ", width: " + std::to_string(image.width) +
            ", height: " + std::to_string(image.height) + "]";
    }

    Object* clone() const override {
        return new Stage2Input(*this);
    }

    void clear() override {
        image.clear();
        image_id.clear();
    }
};


/**
 * @brief Output data container for Stage 2. Inherits from Output.
 */
class Stage2Result : public Output {
public:
    std::vector<Keypoint> keypoints;
    FloatImage response_map;
    Stage2Timing timing;
    std::string algorithm_name;
    std::string version;
    int input_width = 0;
    int input_height = 0;

    Stage2Result() = default;

    std::string getType() const override {
        return "Stage2Result";
    }

    std::string printInfo() const override {
        std::ostringstream oss;
        oss << "Stage2Result [algorithm: " << algorithm_name
            << ", version: " << version
            << ", keypoints: " << keypoints.size()
            << ", input_size: " << input_width << "x" << input_height
            << ", total_time: " << timing.total_ms << " ms]";
        return oss.str();
    }

    Object* clone() const override {
        return new Stage2Result(*this);
    }

    void clear() override {
        keypoints.clear();
        response_map.clear();
        timing = Stage2Timing{};
        algorithm_name.clear();
        version.clear();
        input_width = 0;
        input_height = 0;
    }

    /**
     * @brief Exports keypoint list to CSV format.
     */
    bool saveKeypointsCSV(const std::string& filepath) const {
        std::ofstream file(filepath);
        if (!file.is_open()) return false;

        file << "x,y,response,scale,angle,image_id\n";
        for (const auto& kp : keypoints) {
            file << std::fixed << std::setprecision(4)
                 << kp.x << ","
                 << kp.y << ","
                 << kp.response << ","
                 << kp.scale << ","
                 << kp.angle << ","
                 << kp.image_id << "\n";
        }
        return true;
    }

    /**
     * @brief Exports keypoint list to JSON format.
     */
    bool saveKeypointsJSON(const std::string& filepath) const {
        std::ofstream file(filepath);
        if (!file.is_open()) return false;

        file << "{\n";
        file << "  \"algorithm\": \"" << algorithm_name << "\",\n";
        file << "  \"version\": \"" << version << "\",\n";
        file << "  \"input_size\": {\"width\": " << input_width << ", \"height\": " << input_height << "},\n";
        file << "  \"keypoint_count\": " << keypoints.size() << ",\n";
        file << "  \"total_time_ms\": " << timing.total_ms << ",\n";
        file << "  \"timing_breakdown_ms\": {\n";
        file << "    \"gradient_ms\": " << timing.gradient_ms << ",\n";
        file << "    \"structure_tensor_ms\": " << timing.structure_tensor_ms << ",\n";
        file << "    \"response_map_ms\": " << timing.response_map_ms << ",\n";
        file << "    \"nms_ms\": " << timing.nms_ms << ",\n";
        file << "    \"sorting_ms\": " << timing.sorting_ms << ",\n";
        file << "    \"total_ms\": " << timing.total_ms << "\n";
        file << "  },\n";
        file << "  \"keypoints\": [\n";

        for (size_t i = 0; i < keypoints.size(); ++i) {
            const auto& kp = keypoints[i];
            file << "    {"
                 << "\"x\": " << std::fixed << std::setprecision(4) << kp.x << ", "
                 << "\"y\": " << kp.y << ", "
                 << "\"response\": " << kp.response << ", "
                 << "\"scale\": " << kp.scale << ", "
                 << "\"angle\": " << kp.angle << ", "
                 << "\"image_id\": \"" << kp.image_id << "\""
                 << "}" << (i + 1 < keypoints.size() ? "," : "") << "\n";
        }
        file << "  ]\n";
        file << "}\n";
        return true;
    }
};
