/**
 * @file flat_image.cpp
 * @brief Implementation of contiguous 1D row-major flat buffer containers and 2D <-> 1D conversions.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-11-29
 */

#include "flat_image.hpp"

#include <cstring>
#include <stdexcept>

namespace {

void validateColorImage2D(const ColorImage& src) {
    if (src.empty()) {
        return;
    }
    if (src.channels != 3) {
        throw std::invalid_argument("ColorImage phai co dung 3 kenh RGB");
    }
    if (src.data.size() != static_cast<std::size_t>(src.height)) {
        throw std::invalid_argument("So hang cua ColorImage khong khop chieu cao");
    }
    const std::size_t expectedRowBytes = static_cast<std::size_t>(src.width) * 3;
    for (int y = 0; y < src.height; ++y) {
        if (src.data[y].size() != expectedRowBytes) {
            throw std::invalid_argument("Kich thuoc hang cua ColorImage khong dong nhat");
        }
    }
}

void validateGrayImage2D(const GrayImage& src) {
    if (src.empty()) {
        return;
    }
    if (src.channels != 1) {
        throw std::invalid_argument("GrayImage phai co dung 1 kenh");
    }
    if (src.data.size() != static_cast<std::size_t>(src.height)) {
        throw std::invalid_argument("So hang cua GrayImage khong khop chieu cao");
    }
    const std::size_t expectedRowBytes = static_cast<std::size_t>(src.width);
    for (int y = 0; y < src.height; ++y) {
        if (src.data[y].size() != expectedRowBytes) {
            throw std::invalid_argument("Kich thuoc hang cua GrayImage khong dong nhat");
        }
    }
}

} // namespace

// =========================================================================
// FlatImage Implementation
// =========================================================================

FlatImage::FlatImage() = default;

FlatImage::FlatImage(int w, int h, int c, std::uint8_t initVal) {
    resize(w, h, c, initVal);
}

bool FlatImage::empty() const {
    return width <= 0 || height <= 0 || channels <= 0 || data.empty();
}

std::size_t FlatImage::pixelCount() const {
    if (width <= 0 || height <= 0) {
        return 0;
    }
    return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
}

std::size_t FlatImage::byteSize() const {
    if (channels <= 0) {
        return 0;
    }
    return pixelCount() * static_cast<std::size_t>(channels);
}

std::size_t FlatImage::linearIndex(int x, int y, int c) const {
    return (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(x)) * static_cast<std::size_t>(channels) +
           static_cast<std::size_t>(c);
}

std::uint8_t* FlatImage::rawData() {
    return data.empty() ? nullptr : data.data();
}

const std::uint8_t* FlatImage::rawData() const {
    return data.empty() ? nullptr : data.data();
}

void FlatImage::clear() {
    width = 0;
    height = 0;
    channels = 0;
    data.clear();
}

void FlatImage::resize(int w, int h, int c, std::uint8_t initVal) {
    if (w < 0 || h < 0 || c < 0) {
        throw std::invalid_argument("Kich thuoc FlatImage khong duoc am");
    }
    if (w == 0 || h == 0 || c == 0) {
        clear();
        return;
    }
    width = w;
    height = h;
    channels = c;
    const std::size_t totalBytes =
        static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * static_cast<std::size_t>(c);
    data.assign(totalBytes, initVal);
}

// =========================================================================
// FlatFloatMap Implementation
// =========================================================================

FlatFloatMap::FlatFloatMap() = default;

FlatFloatMap::FlatFloatMap(int w, int h, float initVal) {
    resize(w, h, initVal);
}

bool FlatFloatMap::empty() const {
    return width <= 0 || height <= 0 || data.empty();
}

std::size_t FlatFloatMap::elementCount() const {
    if (width <= 0 || height <= 0) {
        return 0;
    }
    return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
}

std::size_t FlatFloatMap::byteSize() const {
    return elementCount() * sizeof(float);
}

std::size_t FlatFloatMap::linearIndex(int x, int y) const {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
           static_cast<std::size_t>(x);
}

float* FlatFloatMap::rawData() {
    return data.empty() ? nullptr : data.data();
}

const float* FlatFloatMap::rawData() const {
    return data.empty() ? nullptr : data.data();
}

void FlatFloatMap::clear() {
    width = 0;
    height = 0;
    data.clear();
}

void FlatFloatMap::resize(int w, int h, float initVal) {
    if (w < 0 || h < 0) {
        throw std::invalid_argument("Kich thuoc FlatFloatMap khong duoc am");
    }
    if (w == 0 || h == 0) {
        clear();
        return;
    }
    width = w;
    height = h;
    data.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), initVal);
}

// =========================================================================
// FlatIntMap Implementation
// =========================================================================

FlatIntMap::FlatIntMap() = default;

FlatIntMap::FlatIntMap(int w, int h, int initVal) {
    resize(w, h, initVal);
}

bool FlatIntMap::empty() const {
    return width <= 0 || height <= 0 || data.empty();
}

std::size_t FlatIntMap::elementCount() const {
    if (width <= 0 || height <= 0) {
        return 0;
    }
    return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
}

std::size_t FlatIntMap::byteSize() const {
    return elementCount() * sizeof(int);
}

std::size_t FlatIntMap::linearIndex(int x, int y) const {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
           static_cast<std::size_t>(x);
}

int* FlatIntMap::rawData() {
    return data.empty() ? nullptr : data.data();
}

const int* FlatIntMap::rawData() const {
    return data.empty() ? nullptr : data.data();
}

void FlatIntMap::clear() {
    width = 0;
    height = 0;
    data.clear();
}

void FlatIntMap::resize(int w, int h, int initVal) {
    if (w < 0 || h < 0) {
        throw std::invalid_argument("Kich thuoc FlatIntMap khong duoc am");
    }
    if (w == 0 || h == 0) {
        clear();
        return;
    }
    width = w;
    height = h;
    data.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), initVal);
}

// =========================================================================
// ColorImage <-> FlatImage Conversions
// =========================================================================

FlatImage flattenColorImage(const ColorImage& src) {
    if (src.empty()) {
        return FlatImage();
    }
    validateColorImage2D(src);

    FlatImage flat(src.width, src.height, 3);
    const std::size_t rowBytes = static_cast<std::size_t>(src.width) * 3;
    for (int y = 0; y < src.height; ++y) {
        std::memcpy(
            flat.data.data() + static_cast<std::size_t>(y) * rowBytes,
            src.data[y].data(),
            rowBytes
        );
    }
    return flat;
}

FlatImage flattenColorImageToRGBA(const ColorImage& src, std::uint8_t alpha) {
    if (src.empty()) {
        return FlatImage();
    }
    validateColorImage2D(src);

    FlatImage flat(src.width, src.height, 4);
    for (int y = 0; y < src.height; ++y) {
        const std::uint8_t* srcRow = src.data[y].data();
        std::uint8_t* dstRow = flat.data.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(src.width) * 4;
        for (int x = 0; x < src.width; ++x) {
            dstRow[x * 4 + 0] = srcRow[x * 3 + 0];
            dstRow[x * 4 + 1] = srcRow[x * 3 + 1];
            dstRow[x * 4 + 2] = srcRow[x * 3 + 2];
            dstRow[x * 4 + 3] = alpha;
        }
    }
    return flat;
}

ColorImage unflattenColorBuffer(const std::uint8_t* raw, int width, int height, int channels) {
    if (width == 0 || height == 0) {
        return ColorImage();
    }
    if (raw == nullptr) {
        throw std::invalid_argument("Con tro raw buffer khong duoc rong");
    }
    if (width < 0 || height < 0 || (channels != 3 && channels != 4)) {
        throw std::invalid_argument("Thong so unflattenColorBuffer khong hop le (chi ho tro 3 hoac 4 kenh)");
    }

    ColorImage img(width, height);
    if (channels == 3) {
        const std::size_t rowBytes = static_cast<std::size_t>(width) * 3;
        for (int y = 0; y < height; ++y) {
            std::memcpy(
                img.data[y].data(),
                raw + static_cast<std::size_t>(y) * rowBytes,
                rowBytes
            );
        }
    } else {
        for (int y = 0; y < height; ++y) {
            const std::uint8_t* srcRow = raw + static_cast<std::size_t>(y) * static_cast<std::size_t>(width) * 4;
            std::uint8_t* dstRow = img.data[y].data();
            for (int x = 0; x < width; ++x) {
                dstRow[x * 3 + 0] = srcRow[x * 4 + 0];
                dstRow[x * 3 + 1] = srcRow[x * 4 + 1];
                dstRow[x * 3 + 2] = srcRow[x * 4 + 2];
            }
        }
    }
    return img;
}

ColorImage unflattenToColorImage(const FlatImage& src) {
    if (src.empty()) {
        return ColorImage();
    }
    if (src.channels != 3 && src.channels != 4) {
        throw std::invalid_argument("FlatImage phai co 3 (RGB) hoac 4 (RGBA) kenh de chuyen sang ColorImage");
    }
    if (src.data.size() != src.byteSize()) {
        throw std::invalid_argument("Kich thuoc buffer FlatImage khong khop W*H*C");
    }
    return unflattenColorBuffer(src.data.data(), src.width, src.height, src.channels);
}

// =========================================================================
// GrayImage <-> FlatImage Conversions
// =========================================================================

FlatImage flattenGrayImage(const GrayImage& src) {
    if (src.empty()) {
        return FlatImage();
    }
    validateGrayImage2D(src);

    FlatImage flat(src.width, src.height, 1);
    const std::size_t rowBytes = static_cast<std::size_t>(src.width);
    for (int y = 0; y < src.height; ++y) {
        std::memcpy(
            flat.data.data() + static_cast<std::size_t>(y) * rowBytes,
            src.data[y].data(),
            rowBytes
        );
    }
    return flat;
}

GrayImage unflattenGrayBuffer(const std::uint8_t* raw, int width, int height) {
    if (width == 0 || height == 0) {
        return GrayImage();
    }
    if (raw == nullptr) {
        throw std::invalid_argument("Con tro raw buffer khong duoc rong");
    }
    if (width < 0 || height < 0) {
        throw std::invalid_argument("Kich thuoc unflattenGrayBuffer khong hop le");
    }

    GrayImage img(width, height);
    const std::size_t rowBytes = static_cast<std::size_t>(width);
    for (int y = 0; y < height; ++y) {
        std::memcpy(
            img.data[y].data(),
            raw + static_cast<std::size_t>(y) * rowBytes,
            rowBytes
        );
    }
    return img;
}

GrayImage unflattenToGrayImage(const FlatImage& src) {
    if (src.empty()) {
        return GrayImage();
    }
    if (src.channels != 1) {
        throw std::invalid_argument("FlatImage phai co 1 kenh de chuyen sang GrayImage");
    }
    if (src.data.size() != src.byteSize()) {
        throw std::invalid_argument("Kich thuoc buffer FlatImage khong khop W*H");
    }
    return unflattenGrayBuffer(src.data.data(), src.width, src.height);
}

// =========================================================================
// Generic 2D float / int maps <-> Flat 1D maps
// =========================================================================

FlatFloatMap flattenFloat2D(const std::vector<std::vector<float>>& grid) {
    if (grid.empty() || grid[0].empty()) {
        return FlatFloatMap();
    }
    const int height = static_cast<int>(grid.size());
    const int width = static_cast<int>(grid[0].size());
    for (int y = 0; y < height; ++y) {
        if (static_cast<int>(grid[y].size()) != width) {
            throw std::invalid_argument("Mang 2D float khong dong nhat kich thuoc hang");
        }
    }

    FlatFloatMap flat(width, height);
    const std::size_t rowBytes = static_cast<std::size_t>(width) * sizeof(float);
    for (int y = 0; y < height; ++y) {
        std::memcpy(
            flat.data.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(width),
            grid[y].data(),
            rowBytes
        );
    }
    return flat;
}

std::vector<std::vector<float>> unflattenFloat2D(const FlatFloatMap& flat) {
    if (flat.empty()) {
        return {};
    }
    if (flat.data.size() != flat.elementCount()) {
        throw std::invalid_argument("Kich thuoc FlatFloatMap khong khop W*H");
    }
    std::vector<std::vector<float>> grid(
        static_cast<std::size_t>(flat.height),
        std::vector<float>(static_cast<std::size_t>(flat.width))
    );
    const std::size_t rowBytes = static_cast<std::size_t>(flat.width) * sizeof(float);
    for (int y = 0; y < flat.height; ++y) {
        std::memcpy(
            grid[y].data(),
            flat.data.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(flat.width),
            rowBytes
        );
    }
    return grid;
}

FlatIntMap flattenInt2D(const std::vector<std::vector<int>>& grid) {
    if (grid.empty() || grid[0].empty()) {
        return FlatIntMap();
    }
    const int height = static_cast<int>(grid.size());
    const int width = static_cast<int>(grid[0].size());
    for (int y = 0; y < height; ++y) {
        if (static_cast<int>(grid[y].size()) != width) {
            throw std::invalid_argument("Mang 2D int khong dong nhat kich thuoc hang");
        }
    }

    FlatIntMap flat(width, height);
    const std::size_t rowBytes = static_cast<std::size_t>(width) * sizeof(int);
    for (int y = 0; y < height; ++y) {
        std::memcpy(
            flat.data.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(width),
            grid[y].data(),
            rowBytes
        );
    }
    return flat;
}

std::vector<std::vector<int>> unflattenInt2D(const FlatIntMap& flat) {
    if (flat.empty()) {
        return {};
    }
    if (flat.data.size() != flat.elementCount()) {
        throw std::invalid_argument("Kich thuoc FlatIntMap khong khop W*H");
    }
    std::vector<std::vector<int>> grid(
        static_cast<std::size_t>(flat.height),
        std::vector<int>(static_cast<std::size_t>(flat.width))
    );
    const std::size_t rowBytes = static_cast<std::size_t>(flat.width) * sizeof(int);
    for (int y = 0; y < flat.height; ++y) {
        std::memcpy(
            grid[y].data(),
            flat.data.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(flat.width),
            rowBytes
        );
    }
    return grid;
}
