/**
 * @file image.cpp
 * @brief Implementation of ColorImage (RGB) and GrayImage containers, pixel access, and I/O.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-10-26
 */

#include "image.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <system_error>

#if !HAVE_OPENCV
#ifndef STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#endif
#ifndef STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#endif
#define STBI_NO_SIMD
#if __has_include("../third_party/stb/stb_image.h")
    #include "../third_party/stb/stb_image.h"
    #include "../third_party/stb/stb_image_write.h"
#elif __has_include("../third-party/stb/stb_image.h")
    #include "../third-party/stb/stb_image.h"
    #include "../third-party/stb/stb_image_write.h"
#elif __has_include("stb_image.h")
    #include "stb_image.h"
    #include "stb_image_write.h"
#endif
#endif

// Hàm phụ trợ tĩnh lưu buffer điểm ảnh ra đĩa (dùng chung cho cả ColorImage và GrayImage)
static bool saveBufferToDisk(const std::string& outPath, int width, int height, int channels, const uint8_t* buffer) {
    std::error_code ec;
    auto parent = std::filesystem::path(outPath).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
    }
#if HAVE_OPENCV
    int cvType = (channels == 1) ? CV_8UC1 : CV_8UC3;
    cv::Mat mat(height, width, cvType, const_cast<uint8_t*>(buffer));
    return cv::imwrite(outPath, mat);
#else
    std::string ext = "";
    auto dotPos = outPath.find_last_of('.');
    if (dotPos != std::string::npos) {
        ext = outPath.substr(dotPos + 1);
        for (auto& ch : ext) ch = static_cast<char>(std::tolower(ch));
    }

    if (ext == "png") {
        return stbi_write_png(outPath.c_str(), width, height, channels, buffer, width * channels) != 0;
    } else if (ext == "bmp") {
        return stbi_write_bmp(outPath.c_str(), width, height, channels, buffer) != 0;
    } else {
        return stbi_write_jpg(outPath.c_str(), width, height, channels, buffer, 95) != 0;
    }
#endif
}

// =========================================================================
// ColorImage Implementation
// =========================================================================

ColorImage::ColorImage() = default;

ColorImage::ColorImage(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    resize(w, h, r, g, b);
}

ColorImage::ColorImage(const std::string& path) {
    load(path);
}

ColorImage::ColorImage(const ColorImage& other) = default;
ColorImage::ColorImage(ColorImage&& other) noexcept = default;
ColorImage& ColorImage::operator=(const ColorImage& other) = default;
ColorImage& ColorImage::operator=(ColorImage&& other) noexcept = default;
ColorImage::~ColorImage() = default;

#if HAVE_OPENCV
ColorImage::ColorImage(const cv::Mat& mat, const std::string& path) {
    fromCvMat(mat, path);
}
#endif

std::string ColorImage::getType() const {
    return "ColorImage";
}

std::string ColorImage::printInfo() const {
    return "ColorImage [" + std::to_string(width) + "x" + std::to_string(height) +
           ", channels: " + std::to_string(channels) +
           (filePath.empty() ? "" : ", path: " + filePath) + "]";
}

Object* ColorImage::clone() const {
    return new ColorImage(*this);
}

void ColorImage::clear() {
    width = 0;
    height = 0;
    channels = 3;
    data.clear();
    filePath.clear();
}

bool ColorImage::load(const std::string& path) {
    filePath = path;
#if HAVE_OPENCV
    cv::Mat mat = cv::imread(path, cv::IMREAD_COLOR);
    if (mat.empty()) return false;
    width = mat.cols;
    height = mat.rows;
    channels = mat.channels();
    data.assign(height, std::vector<uint8_t>(width * channels));
    for (int y = 0; y < height; ++y) {
        const uint8_t* rowPtr = mat.ptr<uint8_t>(y);
        std::copy(rowPtr, rowPtr + width * channels, data[y].begin());
    }
    return true;
#else
    int w = 0, h = 0, c = 0;
    unsigned char* raw = stbi_load(path.c_str(), &w, &h, &c, 3);
    if (!raw) return false;
    width = w;
    height = h;
    channels = 3;
    data.assign(height, std::vector<uint8_t>(static_cast<std::size_t>(width) * 3));
    for (int y = 0; y < height; ++y) {
        const uint8_t* rowPtr = raw + static_cast<std::size_t>(y) * width * 3;
        std::copy(rowPtr, rowPtr + width * 3, data[y].begin());
    }
    stbi_image_free(raw);
    return true;
#endif
}

bool ColorImage::save(const std::string& outPath) const {
    if (empty()) return false;
    std::vector<uint8_t> flat(static_cast<std::size_t>(width) * height * channels);
    for (int y = 0; y < height; ++y) {
        std::copy(data[y].begin(), data[y].end(), flat.begin() + static_cast<std::size_t>(y) * width * channels);
    }
    return saveBufferToDisk(outPath, width, height, channels, flat.data());
}

bool ColorImage::empty() const {
    return width <= 0 || height <= 0 || data.empty();
}

std::size_t ColorImage::size() const {
    return static_cast<std::size_t>(width) * height * channels;
}

int ColorImage::getWidth() const {
    return width;
}

int ColorImage::getHeight() const {
    return height;
}

int ColorImage::getChannels() const {
    return channels;
}

const std::string& ColorImage::getFilePath() const {
    return filePath;
}

void ColorImage::setPixel(int x, int y, uint8_t r, uint8_t g, uint8_t b) {
    if (y < 0 || y >= height || x < 0 || x >= width) return;
    data[y][x * 3 + 0] = r;
    data[y][x * 3 + 1] = g;
    data[y][x * 3 + 2] = b;
}

void ColorImage::getPixel(int x, int y, uint8_t& r, uint8_t& g, uint8_t& b) const {
    if (y < 0 || y >= height || x < 0 || x >= width) {
        r = g = b = 0;
        return;
    }
    r = data[y][x * 3 + 0];
    g = data[y][x * 3 + 1];
    b = data[y][x * 3 + 2];
}

void ColorImage::resize(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    if (w < 0 || h < 0) return;
    width = w;
    height = h;
    channels = 3;
    data.assign(height, std::vector<uint8_t>(static_cast<std::size_t>(width) * 3));
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            data[y][x * 3 + 0] = r;
            data[y][x * 3 + 1] = g;
            data[y][x * 3 + 2] = b;
        }
    }
}

#if HAVE_OPENCV
cv::Mat ColorImage::toCvMat() const {
    if (empty()) return cv::Mat();
    cv::Mat mat(height, width, CV_8UC3);
    for (int y = 0; y < height; ++y) {
        std::copy(data[y].begin(), data[y].end(), mat.ptr<uint8_t>(y));
    }
    return mat;
}

void ColorImage::fromCvMat(const cv::Mat& mat, const std::string& path) {
    if (mat.empty()) {
        clear();
        return;
    }
    width = mat.cols;
    height = mat.rows;
    channels = mat.channels();
    filePath = path;
    data.assign(height, std::vector<uint8_t>(width * channels));
    for (int y = 0; y < height; ++y) {
        const uint8_t* rowPtr = mat.ptr<uint8_t>(y);
        std::copy(rowPtr, rowPtr + width * channels, data[y].begin());
    }
}
#endif


// =========================================================================
// GrayImage Implementation (Vector 2 chiều: data[height][width])
// =========================================================================

GrayImage::GrayImage() = default;

GrayImage::GrayImage(int w, int h, uint8_t val) {
    resize(w, h, val);
}

GrayImage::GrayImage(const std::string& path) {
    load(path);
}

GrayImage::GrayImage(const GrayImage& other) = default;
GrayImage::GrayImage(GrayImage&& other) noexcept = default;
GrayImage& GrayImage::operator=(const GrayImage& other) = default;
GrayImage& GrayImage::operator=(GrayImage&& other) noexcept = default;
GrayImage::~GrayImage() = default;

#if HAVE_OPENCV
GrayImage::GrayImage(const cv::Mat& mat, const std::string& path) {
    fromCvMat(mat, path);
}
#endif

std::string GrayImage::getType() const {
    return "GrayImage";
}

std::string GrayImage::printInfo() const {
    return "GrayImage [" + std::to_string(width) + "x" + std::to_string(height) +
           ", channels: " + std::to_string(channels) +
           (filePath.empty() ? "" : ", path: " + filePath) + "]";
}

Object* GrayImage::clone() const {
    return new GrayImage(*this);
}

void GrayImage::clear() {
    width = 0;
    height = 0;
    channels = 1;
    data.clear();
    filePath.clear();
}

bool GrayImage::load(const std::string& path) {
    filePath = path;
#if HAVE_OPENCV
    cv::Mat mat = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (mat.empty()) return false;
    width = mat.cols;
    height = mat.rows;
    channels = 1;
    data.assign(height, std::vector<uint8_t>(width));
    for (int y = 0; y < height; ++y) {
        const uint8_t* rowPtr = mat.ptr<uint8_t>(y);
        std::copy(rowPtr, rowPtr + width, data[y].begin());
    }
    return true;
#else
    int w = 0, h = 0, c = 0;
    unsigned char* raw = stbi_load(path.c_str(), &w, &h, &c, 1); // 1: Ép về 1 kênh grayscale
    if (!raw) return false;
    width = w;
    height = h;
    channels = 1;
    data.assign(height, std::vector<uint8_t>(width));
    for (int y = 0; y < height; ++y) {
        const uint8_t* rowPtr = raw + static_cast<std::size_t>(y) * width;
        std::copy(rowPtr, rowPtr + width, data[y].begin());
    }
    stbi_image_free(raw);
    return true;
#endif
}

bool GrayImage::save(const std::string& outPath) const {
    if (empty()) return false;
    std::vector<uint8_t> flat(static_cast<std::size_t>(width) * height);
    for (int y = 0; y < height; ++y) {
        std::copy(data[y].begin(), data[y].end(), flat.begin() + static_cast<std::size_t>(y) * width);
    }
    return saveBufferToDisk(outPath, width, height, 1, flat.data());
}

bool GrayImage::empty() const {
    return width <= 0 || height <= 0 || data.empty();
}

std::size_t GrayImage::size() const {
    return static_cast<std::size_t>(width) * height;
}

int GrayImage::getWidth() const {
    return width;
}

int GrayImage::getHeight() const {
    return height;
}

int GrayImage::getChannels() const {
    return channels;
}

const std::string& GrayImage::getFilePath() const {
    return filePath;
}

uint8_t GrayImage::getPixel(int x, int y) const {
    if (y < 0 || y >= height || x < 0 || x >= width) return 0;
    return data[y][x];
}

void GrayImage::setPixel(int x, int y, uint8_t val) {
    if (y < 0 || y >= height || x < 0 || x >= width) return;
    data[y][x] = val;
}

uint8_t GrayImage::at(int x, int y) const {
    return data[y][x];
}

uint8_t& GrayImage::at(int x, int y) {
    return data[y][x];
}

void GrayImage::resize(int w, int h, uint8_t val) {
    if (w < 0 || h < 0) return;
    width = w;
    height = h;
    channels = 1;
    data.assign(height, std::vector<uint8_t>(width, val));
}

#if HAVE_OPENCV
cv::Mat GrayImage::toCvMat() const {
    if (empty()) return cv::Mat();
    cv::Mat mat(height, width, CV_8UC1);
    for (int y = 0; y < height; ++y) {
        std::copy(data[y].begin(), data[y].end(), mat.ptr<uint8_t>(y));
    }
    return mat;
}

void GrayImage::fromCvMat(const cv::Mat& mat, const std::string& path) {
    if (mat.empty()) {
        clear();
        return;
    }
    cv::Mat gray = mat;
    if (mat.channels() != 1) {
        cv::cvtColor(mat, gray, cv::COLOR_BGR2GRAY);
    }
    width = gray.cols;
    height = gray.rows;
    channels = 1;
    filePath = path;
    data.assign(height, std::vector<uint8_t>(width));
    for (int y = 0; y < height; ++y) {
        const uint8_t* rowPtr = gray.ptr<uint8_t>(y);
        std::copy(rowPtr, rowPtr + width, data[y].begin());
    }
}
#endif
