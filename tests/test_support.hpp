#pragma once

#include "V0-homography.hpp"

#include <algorithm>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>

namespace testing {

inline void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

inline void near(double actual, double expected, double tolerance = 1e-4) {
    require(std::isfinite(actual) && std::abs(actual - expected) <= tolerance,
            "Giá trị " + std::to_string(actual) + " khác kỳ vọng " + std::to_string(expected));
}

template <typename Function>
void rejects(Function action) {
    try {
        action();
    } catch (const std::invalid_argument& error) {
        require(std::string(error.what()).size() > 0, "Ngoại lệ thiếu thông báo");
        return;
    }
    throw std::runtime_error("Phải từ chối input/config bằng std::invalid_argument");
}

inline HomographyMatrix translation(double x, double y) {
    HomographyMatrix h;
    h.data[2] = x;
    h.data[5] = y;
    return h;
}

// Oracle tính tọa độ trực tiếp, không gọi H.project() của chương trình.
inline Point2D projected(const HomographyMatrix& h, const Point2D& point) {
    const auto& a = h.data;
    const double w = a[6] * point.x + a[7] * point.y + a[8];
    return {static_cast<float>((a[0] * point.x + a[1] * point.y + a[2]) / w),
            static_cast<float>((a[3] * point.x + a[4] * point.y + a[5]) / w)};
}

inline Stage5Input cloud(const HomographyMatrix& h = translation(12, -7), int count = 40) {
    std::mt19937 generator(2026);
    std::uniform_real_distribution<float> coordinate(5, 180);
    std::vector<PointCorrespondence> pairs;

    for (int i = 0; i < count; ++i) {
        Point2D b(coordinate(generator), coordinate(generator));
        pairs.emplace_back(projected(h, b), b);
    }
    return Stage5Input(pairs, "A", "B", 256, 256, 256, 256);
}

inline HomographyConfig config(int iterations = 1000, double threshold = 3, uint32_t seed = 42) {
    HomographyConfig result;
    result.max_iterations = iterations;
    result.inlier_threshold = threshold;
    result.seed = seed;
    return result;
}

inline void checkProjection(const HomographyMatrix& h, const Stage5Input& input, double tolerance = 1e-4) {
    for (const auto& pair : input.correspondences) {
        const auto point = h.project(pair.pt_b);
        require(std::hypot(double(point.x) - pair.pt_a.x, double(point.y) - pair.pt_a.y) <= tolerance,
                "Sai số chiếu vượt " + std::to_string(tolerance) + " px");
    }
}

// Chạy từng case trong process riêng để runner có thể áp timeout và giữ log FAIL.
inline int run(int argc, char** argv, int count,
               const std::function<void(int, const std::filesystem::path&)>& test) {
    try {
        require(argc == 3, "Cú pháp: <executable> <số TC> <output_dir>");
        const int id = std::stoi(argv[1]);
        require(id >= 1 && id <= count, "Mã test không hợp lệ");
        const std::filesystem::path output(argv[2]);
        std::filesystem::create_directories(output);
        test(id, output);
        std::cout << "[PASS] TC " << id << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
}

}
