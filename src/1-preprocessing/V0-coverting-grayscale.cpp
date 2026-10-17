// Author: Nguyen Tan Hung (23122007), assisted by OpenAI Codex.
// Luminance formula from the team's Stage 1 specification (BT.601 weights).
#include "stage1_internal.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace stage1_detail {
void validate_config(const Stage1Config& c) {
    if(c.kernel_size<=0||c.kernel_size%2==0||c.kernel_size>255)
        throw std::invalid_argument("kernel_size must be odd and in [1,255]");
    if(!std::isfinite(c.sigma)||c.sigma<=0) throw std::invalid_argument("sigma must be finite and positive");
    if(c.border_mode!=BorderMode::Reflect101&&c.border_mode!=BorderMode::Replicate)
        throw std::invalid_argument("Unsupported border_mode");
    if(c.input_format!=PixelFormat::RGB8&&c.input_format!=PixelFormat::BGR8)
        throw std::invalid_argument("Unsupported input_format");
    if(c.output_min!=0||c.output_max!=255) throw std::invalid_argument("V0 output range must be [0,255]");
}
void validate_color(const ColorImage& im) {
    if(im.empty()||im.data.size()!=image_detail::count(im.width,im.height,3))
        throw std::invalid_argument("Expected nonempty three-channel uint8 image");
}
void validate_gray(const GrayImage& im) {
    if(im.empty()||im.data.size()!=image_detail::count(im.width,im.height))
        throw std::invalid_argument("Expected nonempty one-channel uint8 image");
}
std::uint8_t quantize(double v) {
    if(!std::isfinite(v)) throw std::runtime_error("Non-finite output pixel");
    return static_cast<std::uint8_t>(std::clamp(std::floor(v+0.5),0.0,255.0));
}
}
GrayImage V0__preprocessing_convert_grayscale(const ColorImage& im,const Stage1Config& c) {
    stage1_detail::validate_config(c);stage1_detail::validate_color(im);
    GrayImage out(im.width,im.height);
    bool rgb=c.input_format==PixelFormat::RGB8;
    for(std::size_t p=0;p<out.data.size();++p) {
        auto i=p*3;
        double r=im.data[i+(rgb?0:2)],g=im.data[i+1],b=im.data[i+(rgb?2:0)];
        out.data[p]=stage1_detail::quantize(0.299*r+0.587*g+0.114*b);
    }
    return out;
}
