// Author: Nguyen Tan Hung (23122007), assisted by OpenAI Codex.
// Direct Gaussian convolution; border semantics match OpenCV REFLECT_101/REPLICATE.
#include "stage1_internal.hpp"
#include <algorithm>
#include <cmath>
namespace stage1_detail {
std::vector<double> kernel(const Stage1Config& c) {
    validate_config(c);
    int radius=c.kernel_size/2;
    std::vector<double> weights(static_cast<std::size_t>(c.kernel_size)*c.kernel_size);
    double sum=0;
    for(int y=-radius;y<=radius;++y) for(int x=-radius;x<=radius;++x) {
        double dx=x/c.sigma,dy=y/c.sigma;
        // The Gaussian prefactor cancels during normalization.
        // Division before squaring avoids underflow of sigma*sigma.
        double w=std::exp(-0.5*(dx*dx+dy*dy));
        weights[static_cast<std::size_t>(y+radius)*c.kernel_size+x+radius]=w;sum+=w;
    }
    for(auto& w:weights) w/=sum;
    return weights;
}
int border_index(int index,int length,BorderMode mode) {
    if(index>=0 && index<length) return index;
    if(length==1) return 0;
    if(mode==BorderMode::Replicate) return std::clamp(index,0,length-1);
    long long period=2LL*(length-1),p=index%period;
    if(p<0) p+=period;
    return static_cast<int>(p<length?p:period-p);
}
GrayImage blur_with_kernel(const GrayImage& gray,const Stage1Config& c,const std::vector<double>& weights) {
    validate_gray(gray);
    GrayImage out(gray.width,gray.height);
    int radius=c.kernel_size/2;
    for(int y=0;y<gray.height;++y) for(int x=0;x<gray.width;++x) {
        double value=0;
        for(int ky=0;ky<c.kernel_size;++ky) {
            int sy=border_index(y+ky-radius,gray.height,c.border_mode);
            auto row=static_cast<std::size_t>(sy)*gray.width;
            for(int kx=0;kx<c.kernel_size;++kx) {
                int sx=border_index(x+kx-radius,gray.width,c.border_mode);
                value+=gray.data[row+sx]*weights[static_cast<std::size_t>(ky)*c.kernel_size+kx];
            }
        }
        out.data[static_cast<std::size_t>(y)*gray.width+x]=quantize(value);
    }
    return out;
}
}
GrayImage V0__preprocessing_gaussian_blur(const GrayImage& gray,const Stage1Config& c) {
    auto weights=stage1_detail::kernel(c);
    return stage1_detail::blur_with_kernel(gray,c,weights);
}
