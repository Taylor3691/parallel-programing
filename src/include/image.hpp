#pragma once

#include <vector>
#include <cstdint>
#include <cstddef>
#include <algorithm>


/**
 * @brief 1-channel 8-bit unsigned char image (Grayscale).
 * Memory layout is row-major contiguous buffer [y * width + x].
 */
struct GrayImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data;

    GrayImage() = default;
    GrayImage(int w, int h, uint8_t fillVal = 0)
        : width(w), height(h), data(static_cast<size_t>(w * h), fillVal) {
    }

    bool empty() const { return data.empty() || width <= 0 || height <= 0; }
    size_t size() const { return data.size(); }

    uint8_t at(int x, int y) const {
        return data[y * width + x];
    }

    uint8_t& at(int x, int y) {
        return data[y * width + x];
    }

    void resize(int w, int h, uint8_t fillVal = 0) {
        width = w;
        height = h;
        data.assign(static_cast<size_t>(w * h), fillVal);
    }

    void clear() {
        width = 0;
        height = 0;
        data.clear();
    }
};


/**
 * @brief 1-channel 32-bit floating point image.
 * Ideal for spatial gradients (Ix, Iy), structure tensor components,
 * and Harris response maps.
 */
struct FloatImage {
    int width = 0;
    int height = 0;
    std::vector<float> data;

    FloatImage() = default;
    FloatImage(int w, int h, float fillVal = 0.0f)
        : width(w), height(h), data(static_cast<size_t>(w * h), fillVal) {
    }

    bool empty() const { return data.empty() || width <= 0 || height <= 0; }
    size_t size() const { return data.size(); }

    float at(int x, int y) const {
        return data[y * width + x];
    }

    float& at(int x, int y) {
        return data[y * width + x];
    }

    void resize(int w, int h, float fillVal = 0.0f) {
        width = w;
        height = h;
        data.assign(static_cast<size_t>(w * h), fillVal);
    }

    void clear() {
        width = 0;
        height = 0;
        data.clear();
    }
};


/**
 * @brief 3-channel 8-bit RGB color image.
 * Stored as contiguous interleaved RGB bytes [R0, G0, B0, R1, G1, B1, ...].
 * Buffer size is width * height * 3.
 */
struct ColorImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data;

    ColorImage() = default;
    ColorImage(int w, int h, uint8_t r = 0, uint8_t g = 0, uint8_t b = 0)
        : width(w), height(h), data(static_cast<size_t>(w * h * 3)) {
        for (size_t i = 0; i < static_cast<size_t>(w * h); ++i) {
            data[i * 3 + 0] = r;
            data[i * 3 + 1] = g;
            data[i * 3 + 2] = b;
        }
    }

    bool empty() const { return data.empty() || width <= 0 || height <= 0; }
    size_t size() const { return data.size(); }

    void setPixel(int x, int y, uint8_t r, uint8_t g, uint8_t b) {
        if (x < 0 || x >= width || y < 0 || y >= height) return;
        size_t idx = static_cast<size_t>((y * width + x) * 3);
        data[idx + 0] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
    }

    void getPixel(int x, int y, uint8_t& r, uint8_t& g, uint8_t& b) const {
        if (x < 0 || x >= width || y < 0 || y >= height) {
            r = g = b = 0;
            return;
        }
        size_t idx = static_cast<size_t>((y * width + x) * 3);
        r = data[idx + 0];
        g = data[idx + 1];
        b = data[idx + 2];
    }

    void resize(int w, int h, uint8_t r = 0, uint8_t g = 0, uint8_t b = 0) {
        width = w;
        height = h;
        data.assign(static_cast<size_t>(w * h * 3), 0);
        for (size_t i = 0; i < static_cast<size_t>(w * h); ++i) {
            data[i * 3 + 0] = r;
            data[i * 3 + 1] = g;
            data[i * 3 + 2] = b;
        }
    }

    void clear() {
        width = 0;
        height = 0;
        data.clear();
    }
};
