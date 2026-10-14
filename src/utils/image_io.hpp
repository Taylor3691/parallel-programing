#pragma once

#include "image.hpp"

#include <string>
#include <vector>


// Forward declaration of Keypoint from stage2_types.hpp
struct Keypoint;

namespace ImageIO {
    /**
     * @brief Saves an RGB ColorImage to an uncompressed 24-bit Windows BMP file.
     */
    bool saveBMP(const std::string& filename, const ColorImage& img);

    /**
     * @brief Saves a GrayImage to an 8-bit grayscale BMP file (with grayscale palette).
     */
    bool saveBMP(const std::string& filename, const GrayImage& img);

    /**
     * @brief Saves a FloatImage to BMP, automatically normalizing values to [0, 255].
     * If highlight_positive is true, maps [0, max] to [0, 255] (ideal for Harris response map).
     * @param gamma Power-law compression exponent (default 0.25f, fourth root mapping to balance Delta I^4 dynamic range).
     */
    bool saveNormalizedFloatBMP(const std::string& filename, const FloatImage& img, bool highlight_positive = true, float gamma = 0.25f);

    /**
     * @brief Loads a 24-bit or 8-bit BMP file into a GrayImage.
     */
    bool loadBMP(const std::string& filename, GrayImage& img);

    /**
     * @brief Loads a 24-bit BMP file into a ColorImage.
     */
    bool loadBMP(const std::string& filename, ColorImage& img);

    /**
     * @brief Draws a circle marker of given radius and color on a ColorImage.
     */
    void drawCircle(ColorImage& img, int cx, int cy, int radius, uint8_t r, uint8_t g, uint8_t b);

    /**
     * @brief Draws a cross marker of given radius and color on a ColorImage.
     */
    void drawCross(ColorImage& img, int cx, int cy, int radius, uint8_t r, uint8_t g, uint8_t b);

    /**
     * @brief Draws keypoint markers on a copy of the input color image.
     * @param srcColor The base image (can be the original color photo)
     * @param keypoints List of keypoints to draw
     * @param radius Marker radius
     * @return ColorImage New image with keypoints drawn
     */
    ColorImage drawKeypoints(
        const ColorImage& srcColor,
        const std::vector<Keypoint>& keypoints,
        int radius = 3
    );

    /**
     * @brief Draws keypoint markers on a grayscale image by first converting it to color.
     */
    ColorImage drawKeypoints(
        const GrayImage& srcGray,
        const std::vector<Keypoint>& keypoints,
        int radius = 3
    );

    /**
     * @brief Creates synthetic test pattern 1 (checkerboard, rectangle, and diamond).
     */
    GrayImage createSyntheticCornerTestImage(int width = 400, int height = 300);

    /**
     * @brief Creates synthetic test pattern 2 (triangle, plus/cross shape, hexagon, and step-contrast bars).
     */
    GrayImage createSyntheticMultiShapeImage(int width = 400, int height = 300);

} // namespace ImageIO
