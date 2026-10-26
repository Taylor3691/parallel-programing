/**
 * @file image.hpp
 * @brief Declarations of ColorImage, GrayImage, and fundamental image container interfaces.
 * @authors Hoàng Ngọc (23120146), Lê Đức Thành (23120165), Nguyễn Tấn Hùng (23122007)
 * @date 2026-10-24
 */

#pragma once

#include "data.hpp"

#include <cstdint>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Tự động kiểm tra hệ thống có OpenCV hay không
#if __has_include(<opencv2/opencv.hpp>)
    #include <opencv2/opencv.hpp>
    #define HAVE_OPENCV 1
#else
    #define HAVE_OPENCV 0
#endif
/**
 * @class ColorImage
 * @brief Lớp ảnh màu 3 kênh (RGB), kế thừa từ Data (Object).
 * Lưu trữ dữ liệu bằng vector 2 chiều: data[y][x * 3 + c]
 */
class ColorImage : public Data {
public:
    int width = 0;
    int height = 0;
    int channels = 3;
    std::vector<std::vector<uint8_t>> data; // Vector 2 chiều: [height][width * 3]
    std::string filePath;

public:
    // ==========================================
    // Constructors & Destructor
    // ==========================================
    ColorImage();
    ColorImage(int w, int h, uint8_t r = 0, uint8_t g = 0, uint8_t b = 0);
    explicit ColorImage(const std::string& path);
    ColorImage(const ColorImage& other);
    ColorImage(ColorImage&& other) noexcept;
    ColorImage& operator=(const ColorImage& other);
    ColorImage& operator=(ColorImage&& other) noexcept;
    ~ColorImage() override;

#if HAVE_OPENCV
    explicit ColorImage(const cv::Mat& mat, const std::string& path = "");
#endif

    // ==========================================
    // Override từ lớp cha Data (Object)
    // ==========================================
    std::string getType() const override;
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

    // ==========================================
    // Image I/O
    // ==========================================
    bool load(const std::string& path);
    bool save(const std::string& outPath) const;

    // ==========================================
    // Getters & Pixel Access
    // ==========================================
    bool empty() const;
    std::size_t size() const;
    int getWidth() const;
    int getHeight() const;
    int getChannels() const;
    const std::string& getFilePath() const;

    void setPixel(int x, int y, uint8_t r, uint8_t g, uint8_t b);
    void getPixel(int x, int y, uint8_t& r, uint8_t& g, uint8_t& b) const;
    void resize(int w, int h, uint8_t r = 0, uint8_t g = 0, uint8_t b = 0);

#if HAVE_OPENCV
    // OpenCV Interop
    cv::Mat toCvMat() const;
    void fromCvMat(const cv::Mat& mat, const std::string& path = "");
#endif
};

/**
 * @class GrayImage
 * @brief Lớp ảnh mức xám 1 kênh, kế thừa từ Data (Object).
 * Lưu trữ dữ liệu bằng vector 2 chiều: data[y][x]
 */
class GrayImage : public Data {
public:
    int width = 0;
    int height = 0;
    int channels = 1;
    std::vector<std::vector<uint8_t>> data;
    std::string filePath;

public:
    // ==========================================
    // Constructors & Destructor
    // ==========================================
    GrayImage();
    GrayImage(int w, int h, uint8_t val = 0);
    explicit GrayImage(const std::string& path);
    GrayImage(const GrayImage& other);
    GrayImage(GrayImage&& other) noexcept;
    GrayImage& operator=(const GrayImage& other);
    GrayImage& operator=(GrayImage&& other) noexcept;
    ~GrayImage() override;

#if HAVE_OPENCV
    explicit GrayImage(const cv::Mat& mat, const std::string& path = "");
#endif

    // ==========================================
    // Override từ lớp cha Data (Object)
    // ==========================================
    std::string getType() const override;
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

    // ==========================================
    // Image I/O
    // ==========================================
    bool load(const std::string& path);
    bool save(const std::string& outPath) const;

    // ==========================================
    // Getters & Pixel Access
    // ==========================================
    bool empty() const;
    std::size_t size() const;
    int getWidth() const;
    int getHeight() const;
    int getChannels() const;
    const std::string& getFilePath() const;

    uint8_t getPixel(int x, int y) const;
    void setPixel(int x, int y, uint8_t val);

    uint8_t at(int x, int y) const;
    uint8_t& at(int x, int y);

    void resize(int w, int h, uint8_t val = 0);

#if HAVE_OPENCV
    // OpenCV Interop
    cv::Mat toCvMat() const;
    void fromCvMat(const cv::Mat& mat, const std::string& path = "");
#endif
};
