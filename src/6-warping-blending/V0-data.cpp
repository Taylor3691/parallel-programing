/**
 * @file V0-data.cpp
 * @brief Data structures, canvas bounding box, and Stage 6 Input/Output implementations.
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-10-25
 */

#include "V0-warping-blending.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

// =========================================================================
// Stage6Input implementation
// =========================================================================

Stage6Input::Stage6Input(const ColorImage& a, const ColorImage& b, const HomographyMatrix& h)
    : image_a(a), image_b(b), homography(h) {
}

Stage6Input::Stage6Input(const ColorImage& a, const ColorImage& b, const Stage5Output& result)
    : Stage6Input(a, b, result.homography) {
    // Stage 5 mặc định trả H đơn vị khi không tìm được mô hình; không ghép kết quả đó.
    if (result.inlier_count < 4) {
        throw std::invalid_argument("Stage 5 khong co du 4 inlier de ghep anh");
    }
}

std::string Stage6Input::printInfo() const {
    std::ostringstream out;
    out << "[Stage6Input] A: " << image_a.width << 'x' << image_a.height
        << ", B: " << image_b.width << 'x' << image_b.height << ", H: B -> A";
    return out.str();
}

Object* Stage6Input::clone() const {
    return new Stage6Input(*this);
}

void Stage6Input::clear() {
    image_a.clear();
    image_b.clear();
    homography = HomographyMatrix{};
}

// =========================================================================
// Stage6Output implementation
// =========================================================================

std::string Stage6Output::printInfo() const {
    std::ostringstream out;
    out << "[Stage6Output] V0 bilinear + feather: " << panorama.width << 'x'
        << panorama.height << ", total: " << timing.total_ms << " ms";
    return out.str();
}

Object* Stage6Output::clone() const {
    return new Stage6Output(*this);
}

void Stage6Output::clear() {
    *this = Stage6Output{};
}

bool Stage6Output::saveToJson(const std::string& path) const {
    std::ofstream out(path);
    if (!out) {
        return false;
    }

    // Lưu metadata riêng; các ảnh panorama/warp/mask được demo xuất thành PNG.
    out << std::setprecision(12)
        << "{\n  \"stage\": 6,\n  \"version\": \"V0\",\n"
        << "  \"method\": \"bilinear + feather\",\n"
        << "  \"width\": " << panorama.width << ",\n"
        << "  \"height\": " << panorama.height << ",\n"
        << "  \"origin_x\": " << origin_x << ",\n"
        << "  \"origin_y\": " << origin_y << ",\n"
        << "  \"translation\": [1, 0, " << -double(origin_x)
        << ", 0, 1, " << -double(origin_y) << ", 0, 0, 1],\n"
        << "  \"timing\": {\n"
        << "    \"canvas_ms\": " << timing.canvas_ms << ",\n"
        << "    \"warping_ms\": " << timing.warping_ms << ",\n"
        << "    \"blending_ms\": " << timing.blending_ms << ",\n"
        << "    \"total_ms\": " << timing.total_ms << "\n  }\n}\n";

    return static_cast<bool>(out);
}
