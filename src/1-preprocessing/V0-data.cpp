/**
 * @file V0-data.cpp
 * @brief Data structure implementations for Stage 1 Preprocessing Input/Output.
 * @authors Nguyễn Tấn Hùng (23122007), Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-preprocessing.hpp"

// =========================================================================
// Stage1Input Implementation
// =========================================================================

Stage1Input::Stage1Input() = default;

Stage1Input::Stage1Input(const ColorImage& image, const std::string& imageId)
    : m_image(image), m_imageId(imageId) {
}

Stage1Input::Stage1Input(const std::string& imagePath, const std::string& imageId)
    : m_image(imagePath), m_imageId(imageId) {
}

Stage1Input::~Stage1Input() = default;

const ColorImage& Stage1Input::getImage() const {
    return m_image;
}

void Stage1Input::setImage(const ColorImage& image) {
    m_image = image;
}

const std::string& Stage1Input::getImageId() const {
    return m_imageId;
}

void Stage1Input::setImageId(const std::string& imageId) {
    m_imageId = imageId;
}

std::string Stage1Input::getType() const {
    return "Stage1Input";
}

std::string Stage1Input::printInfo() const {
    return "Stage1Input [id: " + m_imageId + ", " + m_image.printInfo() + "]";
}

Object* Stage1Input::clone() const {
    return new Stage1Input(*this);
}

void Stage1Input::clear() {
    m_image.clear();
    m_imageId.clear();
}

bool Stage1Input::save(const std::string& filePath) const {
    return m_image.save(filePath);
}


// =========================================================================
// Stage1Output Implementation
// =========================================================================

Stage1Output::Stage1Output() = default;

Stage1Output::Stage1Output(const GrayImage& blurred, const std::string& imageId)
    : m_image(blurred), m_imageId(imageId) {
}

Stage1Output::Stage1Output(const GrayImage& grayscale, const GrayImage& blurred, const std::string& imageId)
    : m_image(!blurred.empty() ? blurred : grayscale), m_imageId(imageId) {
}

Stage1Output::~Stage1Output() = default;

const GrayImage& Stage1Output::getGrayImage() const {
    return m_image;
}

void Stage1Output::setGrayImage(const GrayImage& grayscale) {
    m_image = grayscale;
}

const std::string& Stage1Output::getImageId() const {
    return m_imageId;
}

void Stage1Output::setImageId(const std::string& imageId) {
    m_imageId = imageId;
}

std::string Stage1Output::getType() const {
    return "Stage1Output";
}

std::string Stage1Output::printInfo() const {
    return "Stage1Output [id: " + m_imageId + ", " + m_image.printInfo() + "]";
}

Object* Stage1Output::clone() const {
    return new Stage1Output(*this);
}

void Stage1Output::clear() {
    m_image.clear();
    m_imageId.clear();
}

bool Stage1Output::save(const std::string& filePath) const {
    return m_image.save(filePath);
}

bool Stage1Output::save(const std::string& grayPath, const std::string& blurPath) const {
    const std::string& targetPath = !blurPath.empty() ? blurPath : grayPath;
    return m_image.save(targetPath);
}

