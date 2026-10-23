#pragma once

#include "image.hpp"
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
    const GrayImage& getGrayscale() const;
    void setGrayscale(const GrayImage& grayscale);
    const GrayImage& getBlurred() const;
    void setBlurred(const GrayImage& blurred);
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
    GrayImage m_grayscale;
    GrayImage m_blurred;
    std::string m_imageId;
};
