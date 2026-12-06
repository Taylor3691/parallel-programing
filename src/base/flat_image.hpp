/**
 * @file flat_image.hpp
 * @brief Contiguous 1D row-major flat buffer containers and 2D <-> 1D conversion helpers for GPU mapping.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-11-29
 */

#pragma once

#include "image.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

/**
 * @struct FlatImage
 * @brief Contiguous 1D row-major image buffer (W * H * C bytes) ready for cudaMemcpy H2D/D2H.
 *
 * Indexing convention (matching CUDA thread mapping):
 * - 1D grid: idx = blockIdx.x * blockDim.x + threadIdx.x  (0 <= idx < W * H)
 * - 2D grid: x = blockIdx.x * blockDim.x + threadIdx.x;
 *            y = blockIdx.y * blockDim.y + threadIdx.y;
 *            pixel_idx = y * width + x;
 *            byte_idx  = (y * width + x) * channels + c;
 */
struct FlatImage {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<std::uint8_t> data;

    FlatImage();
    FlatImage(int w, int h, int c, std::uint8_t initVal = 0);

    bool empty() const;
    std::size_t pixelCount() const;
    std::size_t byteSize() const;
    std::size_t linearIndex(int x, int y, int c = 0) const;

    std::uint8_t* rawData();
    const std::uint8_t* rawData() const;

    void clear();
    void resize(int w, int h, int c, std::uint8_t initVal = 0);
};

/**
 * @struct FlatFloatMap
 * @brief Contiguous 1D row-major float map (e.g., Stage 2 FAST scoreMap) for GPU transfer.
 *        Linear index: idx = y * width + x.
 */
struct FlatFloatMap {
    int width = 0;
    int height = 0;
    std::vector<float> data;

    FlatFloatMap();
    FlatFloatMap(int w, int h, float initVal = 0.0f);

    bool empty() const;
    std::size_t elementCount() const;
    std::size_t byteSize() const;
    std::size_t linearIndex(int x, int y) const;

    float* rawData();
    const float* rawData() const;

    void clear();
    void resize(int w, int h, float initVal = 0.0f);
};

/**
 * @struct FlatIntMap
 * @brief Contiguous 1D row-major int map (e.g., Stage 6 L1 distance transform map) for GPU transfer.
 *        Linear index: idx = y * width + x.
 */
struct FlatIntMap {
    int width = 0;
    int height = 0;
    std::vector<int> data;

    FlatIntMap();
    FlatIntMap(int w, int h, int initVal = 0);

    bool empty() const;
    std::size_t elementCount() const;
    std::size_t byteSize() const;
    std::size_t linearIndex(int x, int y) const;

    int* rawData();
    const int* rawData() const;

    void clear();
    void resize(int w, int h, int initVal = 0);
};

// =========================================================================
// ColorImage (2D vector) <-> FlatImage (1D contiguous)
// =========================================================================

FlatImage flattenColorImage(const ColorImage& src);
FlatImage flattenColorImageToRGBA(const ColorImage& src, std::uint8_t alpha = 255);
ColorImage unflattenToColorImage(const FlatImage& src);
ColorImage unflattenColorBuffer(const std::uint8_t* raw, int width, int height, int channels = 3);

// =========================================================================
// GrayImage (2D vector) <-> FlatImage (1D contiguous)
// =========================================================================

FlatImage flattenGrayImage(const GrayImage& src);
GrayImage unflattenToGrayImage(const FlatImage& src);
GrayImage unflattenGrayBuffer(const std::uint8_t* raw, int width, int height);

// =========================================================================
// Generic 2D float / int maps <-> Flat 1D maps
// =========================================================================

FlatFloatMap flattenFloat2D(const std::vector<std::vector<float>>& grid);
std::vector<std::vector<float>> unflattenFloat2D(const FlatFloatMap& flat);

FlatIntMap flattenInt2D(const std::vector<std::vector<int>>& grid);
std::vector<std::vector<int>> unflattenInt2D(const FlatIntMap& flat);
