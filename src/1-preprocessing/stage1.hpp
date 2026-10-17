// Author: Nguyen Tan Hung (23122007), assisted by OpenAI Codex.
// Formulas: luminance/Gaussian specified in the team's Stage 1 task.
#pragma once
#include "image.hpp"
#include "service.hpp"
#include <sstream>
#include <utility>
enum class PixelFormat { RGB8,BGR8 };
enum class BorderMode { Reflect101,Replicate };
class Stage1Config : public Data {
public:
    int kernel_size=5;
    double sigma=1.0;
    BorderMode border_mode=BorderMode::Reflect101;
    PixelFormat input_format=PixelFormat::RGB8;
    int output_min=0,output_max=255;
    std::string getType() const override { return "Stage1Config"; }
    std::string printInfo() const override;
    Stage1Config* clone() const override { return new Stage1Config(*this); }
    void clear() override { *this=Stage1Config{}; }
};
class Stage1Timing : public Data {
public:
    double grayscale_ms=0,kernel_ms=0,blur_ms=0,total_ms=0;
    std::string getType() const override { return "Stage1Timing"; }
    std::string printInfo() const override;
    Stage1Timing* clone() const override { return new Stage1Timing(*this); }
    void clear() override { *this=Stage1Timing{}; }
};
class Stage1Input : public Input {
public:
    ColorImage image;
    std::string image_id;
    Stage1Input()=default;
    Stage1Input(ColorImage img,std::string id) : image(std::move(img)),image_id(std::move(id)) {}
    std::string getType() const override { return "Stage1Input"; }
    std::string printInfo() const override { return image_id+" "+std::to_string(image.width)+"x"+std::to_string(image.height); }
    Stage1Input* clone() const override { return new Stage1Input(*this); }
    void clear() override { image.clear();image_id.clear(); }
};
class Stage1Result : public Output {
public:
    GrayImage grayscale,blurred;
    Stage1Timing timing;
    Stage1Config config;
    std::string image_id,version="V0",output_dtype="uint8";
    int input_width=0,input_height=0;
    std::string getType() const override { return "Stage1Result"; }
    std::string printInfo() const override { return version+" "+image_id+" "+config.printInfo()+" "+timing.printInfo(); }
    Stage1Result* clone() const override { return new Stage1Result(*this); }
    void clear() override { *this=Stage1Result{}; }
};
Stage1Result V0__preprocessing_process(const Stage1Input&,const Stage1Config&);
GrayImage V0__preprocessing_convert_grayscale(const ColorImage&,const Stage1Config&);
GrayImage V0__preprocessing_gaussian_blur(const GrayImage&,const Stage1Config&);
class Stage1Service : public Service {
    Stage1Config config_;
    mutable double last_ms_=0;
public:
    explicit Stage1Service(Stage1Config config={}) : config_(std::move(config)) {}
    Output* execute(const Input*) const override;
    std::string getName() const override { return "V0__preprocessing"; }
    double getExecutionTime() const override { return last_ms_; }
};
