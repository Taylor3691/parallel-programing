/**
 * @file V0-preprocessing.hpp
 * @brief Khai báo giao diện Stage 1 (V0 CPU): tiền xử lý ảnh xám BT.601 và lọc Gaussian 5x5.
 * @authors Nguyễn Tấn Hùng (23122007), Hoàng Ngọc (23120146), Lê Đức Thành (23120165)
 * @date 2026-10-26
 * @history
 *   - 2026-10-23 | Hoàng Ngọc (23120146): Khởi tạo file header Stage 1 Preprocessing.
 *   - 2026-10-24 | Nguyễn Tấn Hùng (23122007), Hoàng Ngọc (23120146): Định nghĩa `Stage1Input`, `Stage1Output` và `V0PreprocessingController` (Grayscale & Gaussian Blur).
 *   - 2026-10-26 | Lê Đức Thành (23120165): Chuẩn hóa metadata tác giả và mô tả đầu file.
 */

#pragma once

#include "image.hpp"
#include "service.hpp"
#include <string>

class Stage1Input : public Input {
public:
    // Constructors & Destructor
    Stage1Input();
    explicit Stage1Input(const ColorImage& image, const std::string& imageId = "");
    explicit Stage1Input(const std::string& imagePath, const std::string& imageId = "");
    ~Stage1Input() override;

    // Getters & Setters
    const ColorImage& getImage() const;
    void setImage(const ColorImage& image);
    const std::string& getImageId() const;
    void setImageId(const std::string& imageId);

public:
    // Các hàm khuôn mẫu (Override từ Object/Input)
    std::string getType() const override;
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

    // Hàm chức năng của class
    bool save(const std::string& filePath) const;

private:
    ColorImage m_image;
    std::string m_imageId;
};


class Stage1Output : public Output {
public:
    // Constructors & Destructor
    Stage1Output();
    explicit Stage1Output(const GrayImage& blurred, const std::string& imageId = "");
    Stage1Output(const GrayImage& grayscale, const GrayImage& blurred, const std::string& imageId = "");
    ~Stage1Output() override;

    // Getters & Setters
    const GrayImage& getGrayImage() const;
    void setGrayImage(const GrayImage& grayscale);
    const std::string& getImageId() const;
    void setImageId(const std::string& imageId);

public:
    // Các hàm khuôn mẫu (Override từ Object/Output)
    std::string getType() const override;
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

    // Hàm chức năng của class
    bool save(const std::string& filePath) const;
    bool save(const std::string& grayPath, const std::string& blurPath) const;

private:
    GrayImage m_image;
    std::string m_imageId;
};


/**
 * @struct PreprocessingTiming
 * @brief Struct đo thời gian thực thi (cộng dồn) của các hàm tiền xử lý.
 */
struct PreprocessingTiming {
    double grayscale_time_ms = 0.0; ///< Thời gian chuyển đổi ảnh xám (ms, cộng dồn)
    double blur_time_ms = 0.0;      ///< Thời gian làm mờ ảnh (ms, cộng dồn)
};


/**
 * @class V0PreprocessingController
 * @brief Controller điều khiển các hành vi trong stage tiền xử lý (Stage 1), kế thừa từ Service.
 */
class V0PreprocessingController : public Service {
public:
    // ==========================================
    // Constructors & Destructor
    // ==========================================
    V0PreprocessingController();
    ~V0PreprocessingController() override;

    // ==========================================
    // Getters & Setters quản lý thời gian
    // ==========================================
    const PreprocessingTiming& getTiming() const;
    void setTiming(const PreprocessingTiming& timing);

    double getGrayscaleTime() const;
    double getBlurTime() const;
    double getTotalTime() const;
    void resetTiming();

public:
    // ==========================================
    // Các hàm khuôn mẫu 
    // ==========================================
    Output* execute(const Input* input) const override;
    std::string getName() const override;
    double getExecutionTime() const override;

    // ==========================================
    // Các hàm cá nhân của Controller (Phiên bản V0)
    // ==========================================
    // Chuyển đổi ảnh màu Stage1Input thành ảnh xám Stage1Output
    Stage1Output V0_grayscale(const Stage1Input& input);

    // Làm mờ ảnh từ ảnh màu Stage1Input (chuyển xám -> làm mờ)
    Stage1Output V0_blur(const Stage1Input& input);

    // Làm mờ ảnh từ ảnh xám Stage1Output
    Stage1Output V0_blur(const Stage1Output& input);

    // Vừa grayscale vừa blur (chuyển xám trước, rồi làm mờ)
    Stage1Output V0_grayscaleThenBlur(const Stage1Input& input);

    // Vừa grayscale vừa blur (làm mờ ảnh màu trước, rồi chuyển xám)
    Stage1Output V0_blurThenGrayscale(const Stage1Input& input);

private:
    mutable PreprocessingTiming m_timing; // Struct đo và cộng dồn thời gian chạy
};