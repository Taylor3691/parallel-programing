#include "image.hpp"

#include <algorithm>
#include <cctype>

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

// ==========================================
// Constructors & Destructor
// ==========================================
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

// ==========================================
// Override từ lớp cha Data (Object)
// ==========================================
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

// ==========================================
// Image I/O
// ==========================================
bool ColorImage::load(const std::string& path) {
    filePath = path;
#if HAVE_OPENCV
    cv::Mat mat = cv::imread(path, cv::IMREAD_COLOR);
    if (mat.empty()) return false;
    width = mat.cols;
    height = mat.rows;
    channels = mat.channels();
    data.assign(mat.data, mat.data + (width * height * channels));
    return true;
#else
    int w = 0, h = 0, c = 0;
    unsigned char* raw = stbi_load(path.c_str(), &w, &h, &c, 3);
    if (!raw) return false;
    width = w;
    height = h;
    channels = 3;
    data.assign(raw, raw + (w * h * 3));
    stbi_image_free(raw);
    return true;
#endif
}

bool ColorImage::save(const std::string& outPath) const {
    if (empty()) return false;
#if HAVE_OPENCV
    cv::Mat mat(height, width, CV_8UC3, const_cast<uint8_t*>(data.data()));
    return cv::imwrite(outPath, mat);
#else
    std::string ext = "";
    auto dotPos = outPath.find_last_of('.');
    if (dotPos != std::string::npos) {
        ext = outPath.substr(dotPos + 1);
        for (auto& ch : ext) ch = static_cast<char>(std::tolower(ch));
    }

    if (ext == "png") {
        return stbi_write_png(outPath.c_str(), width, height, channels, data.data(), width * channels) != 0;
    } else if (ext == "bmp") {
        return stbi_write_bmp(outPath.c_str(), width, height, channels, data.data()) != 0;
    } else {
        return stbi_write_jpg(outPath.c_str(), width, height, channels, data.data(), 95) != 0;
    }
#endif
}

// ==========================================
// Getters & Pixel Access
// ==========================================
bool ColorImage::empty() const {
    return width <= 0 || height <= 0 || data.empty();
}

std::size_t ColorImage::size() const {
    return data.size();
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

uint8_t* ColorImage::getData() {
    return data.data();
}

const uint8_t* ColorImage::getData() const {
    return data.data();
}

void ColorImage::setPixel(int x, int y, uint8_t r, uint8_t g, uint8_t b) {
    if (x < 0 || y < 0 || x >= width || y >= height) return;
    auto i = (static_cast<std::size_t>(y) * width + x) * 3;
    data[i] = r;
    data[i + 1] = g;
    data[i + 2] = b;
}

void ColorImage::getPixel(int x, int y, uint8_t& r, uint8_t& g, uint8_t& b) const {
    if (x < 0 || y < 0 || x >= width || y >= height) {
        r = g = b = 0;
        return;
    }
    auto i = (static_cast<std::size_t>(y) * width + x) * 3;
    r = data[i];
    g = data[i + 1];
    b = data[i + 2];
}

void ColorImage::resize(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    if (w < 0 || h < 0) return;
    width = w;
    height = h;
    channels = 3;
    data.resize(static_cast<std::size_t>(w) * h * 3);
    for (std::size_t i = 0; i < data.size(); i += 3) {
        data[i] = r;
        data[i + 1] = g;
        data[i + 2] = b;
    }
}

// ==========================================
// OpenCV Interop
// ==========================================
#if HAVE_OPENCV
cv::Mat ColorImage::toCvMat() const {
    if (empty()) return cv::Mat();
    return cv::Mat(height, width, CV_8UC3, const_cast<uint8_t*>(data.data())).clone();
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
    data.assign(mat.data, mat.data + (width * height * channels));
}
#endif

