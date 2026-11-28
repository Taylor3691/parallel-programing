/**
 * @file V0-data.cpp
 * @brief Data structures and container implementations for Stage 2 Input/Output and Keypoint.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-FAST.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// =========================================================================
// 1. Cấu trúc Keypoint
// =========================================================================

Keypoint::Keypoint() = default;

Keypoint::Keypoint(float xCoord, float yCoord, float resp, float sz, float ang, int oct)
    : x(xCoord), y(yCoord), response(resp), size(sz), angle(ang), octave(oct), scale(sz / 7.0f), image_id("") {
}

Keypoint::Keypoint(float xCoord, float yCoord, float resp, float sc, float ang, const std::string& imgId)
    : x(xCoord), y(yCoord), response(resp), size(sc * 7.0f), angle(ang), octave(0), scale(sc), image_id(imgId) {
}


// =========================================================================
// 2. Class Stage2Input Implementation
// =========================================================================

Stage2Input::Stage2Input() = default;

Stage2Input::Stage2Input(const Stage1Output& stage1Output)
    : m_image(stage1Output.getGrayImage()), m_imageId(stage1Output.getImageId()) {
}

Stage2Input::Stage2Input(const GrayImage& grayImage, const std::string& imageId)
    : m_image(grayImage), m_imageId(imageId) {
}

Stage2Input::Stage2Input(const std::string& imagePath, const std::string& imageId)
    : m_image(imagePath), m_imageId(imageId) {
}

Stage2Input::~Stage2Input() = default;

const GrayImage& Stage2Input::getImage() const {
    return m_image;
}

void Stage2Input::setImage(const GrayImage& image) {
    m_image = image;
}

const std::string& Stage2Input::getImageId() const {
    return m_imageId;
}

void Stage2Input::setImageId(const std::string& imageId) {
    m_imageId = imageId;
}

int Stage2Input::getWidth() const {
    return m_image.getWidth();
}

int Stage2Input::getHeight() const {
    return m_image.getHeight();
}

bool Stage2Input::empty() const {
    return m_image.empty();
}

std::string Stage2Input::getType() const {
    return "Stage2Input";
}

std::string Stage2Input::printInfo() const {
    return "Stage2Input [id: " + m_imageId + ", " + m_image.printInfo() + "]";
}

Object* Stage2Input::clone() const {
    return new Stage2Input(*this);
}

void Stage2Input::clear() {
    m_image.clear();
    m_imageId.clear();
}

bool Stage2Input::save(const std::string& filePath) const {
    return m_image.save(filePath);
}


// =========================================================================
// 3. Class Stage2Output Implementation
// =========================================================================

Stage2Output::Stage2Output() = default;

Stage2Output::Stage2Output(const std::vector<Keypoint>& keypoints, const std::string& imageId)
    : m_keypoints(keypoints), m_imageId(imageId) {
}

Stage2Output::Stage2Output(const std::vector<Keypoint>& keypoints, const GrayImage& sourceImage, const std::string& imageId)
    : m_keypoints(keypoints), m_sourceImage(sourceImage), m_imageId(imageId) {
}

Stage2Output::~Stage2Output() = default;

const std::vector<Keypoint>& Stage2Output::getKeypoints() const {
    return m_keypoints;
}

void Stage2Output::setKeypoints(const std::vector<Keypoint>& keypoints) {
    m_keypoints = keypoints;
}

std::size_t Stage2Output::getKeypointCount() const {
    return m_keypoints.size();
}

const std::string& Stage2Output::getImageId() const {
    return m_imageId;
}

void Stage2Output::setImageId(const std::string& imageId) {
    m_imageId = imageId;
}

const GrayImage& Stage2Output::getSourceImage() const {
    return m_sourceImage;
}

void Stage2Output::setSourceImage(const GrayImage& image) {
    m_sourceImage = image;
}

std::string Stage2Output::getType() const {
    return "Stage2Output";
}

std::string Stage2Output::printInfo() const {
    return "Stage2Output [id: " + m_imageId + ", keypoints: " + std::to_string(m_keypoints.size()) + "]";
}

Object* Stage2Output::clone() const {
    return new Stage2Output(*this);
}

void Stage2Output::clear() {
    m_keypoints.clear();
    m_sourceImage.clear();
    m_imageId.clear();
}

bool Stage2Output::save(const std::string& filePath) const {
    if (!m_sourceImage.empty()) {
        return saveVisualization(filePath);
    }
    return saveKeypointsToText(filePath);
}

bool Stage2Output::saveKeypointsToText(const std::string& filePath) const {
    std::ofstream outFile(filePath);
    if (!outFile.is_open()) {
        return false;
    }

    outFile << "# image_id: " << m_imageId << "\n";
    outFile << "# total_keypoints: " << m_keypoints.size() << "\n";
    outFile << "x,y,response,size,angle,octave\n";

    outFile << std::fixed << std::setprecision(2);
    for (const auto& kp : m_keypoints) {
        outFile << kp.x << "," << kp.y << ","
                << kp.response << "," << kp.size << ","
                << kp.angle << "," << kp.octave << "\n";
    }

    outFile.close();
    return true;
}

bool Stage2Output::saveVisualization(const std::string& filePath) const {
    if (m_sourceImage.empty()) {
        return false;
    }

    int w = m_sourceImage.getWidth();
    int h = m_sourceImage.getHeight();
    if (w <= 0 || h <= 0) {
        return false;
    }

    // Chuyển ảnh mức xám sang ảnh màu RGB để vẽ các điểm keypoint màu đỏ
    ColorImage vis(w, h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t g = m_sourceImage.at(x, y);
            vis.setPixel(x, y, g, g, g);
        }
    }

    // Vẽ dấu cộng (+) màu đỏ tại mỗi điểm đặc trưng (bán kính 2 pixel)
    for (const auto& kp : m_keypoints) {
        int kx = static_cast<int>(std::round(kp.x));
        int ky = static_cast<int>(std::round(kp.y));

        for (int d = -2; d <= 2; ++d) {
            if (kx + d >= 0 && kx + d < w && ky >= 0 && ky < h) {
                vis.setPixel(kx + d, ky, 255, 0, 0); // Đỏ
            }
            if (kx >= 0 && kx < w && ky + d >= 0 && ky + d < h) {
                vis.setPixel(kx, ky + d, 255, 0, 0); // Đỏ
            }
        }
    }

    return vis.save(filePath);
}
