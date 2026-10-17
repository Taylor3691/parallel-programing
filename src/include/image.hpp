// Author: Nguyen Tan Hung (23122007), assisted by OpenAI Codex.
// Layout/API adapted from this team's feature/stage2-Harris image.hpp,
// commit 2e9aaed56f8cb3f9bee890c6ad094800364a2546; checked arithmetic added.
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
namespace image_detail {
inline std::size_t count(int w,int h,std::size_t channels=1) {
    if(w<0 || h<0) throw std::invalid_argument("Negative image dimension");
    auto width=static_cast<std::size_t>(w),height=static_cast<std::size_t>(h);
    if(height && width>std::numeric_limits<std::size_t>::max()/height/channels)
        throw std::overflow_error("Image dimensions overflow");
    return width*height*channels;
}
}
template<class T> struct SingleChannelImage {
    int width=0,height=0;
    std::vector<T> data;
    SingleChannelImage()=default;
    SingleChannelImage(int w,int h,T fill=T{}) : width(w),height(h),data(image_detail::count(w,h),fill) {}
    bool empty() const { return width<=0 || height<=0 || data.empty(); }
    std::size_t size() const { return data.size(); }
    T at(int x,int y) const { return data.at(static_cast<std::size_t>(y)*width+x); }
    T& at(int x,int y) { return data.at(static_cast<std::size_t>(y)*width+x); }
    void resize(int w,int h,T fill=T{}) { auto n=image_detail::count(w,h);data.assign(n,fill);width=w;height=h; }
    void clear() { width=height=0;data.clear(); }
};
using GrayImage=SingleChannelImage<std::uint8_t>;
using FloatImage=SingleChannelImage<float>;
struct ColorImage {
    int width=0,height=0;
    std::vector<std::uint8_t> data;
    ColorImage()=default;
    ColorImage(int w,int h,std::uint8_t r=0,std::uint8_t g=0,std::uint8_t b=0) { resize(w,h,r,g,b); }
    bool empty() const { return width<=0 || height<=0 || data.empty(); }
    std::size_t size() const { return data.size(); }
    void setPixel(int x,int y,std::uint8_t r,std::uint8_t g,std::uint8_t b) {
        if(x<0||y<0||x>=width||y>=height) return;
        auto i=(static_cast<std::size_t>(y)*width+x)*3;data[i]=r;data[i+1]=g;data[i+2]=b;
    }
    void getPixel(int x,int y,std::uint8_t& r,std::uint8_t& g,std::uint8_t& b) const {
        if(x<0||y<0||x>=width||y>=height) { r=g=b=0;return; }
        auto i=(static_cast<std::size_t>(y)*width+x)*3;r=data[i];g=data[i+1];b=data[i+2];
    }
    void resize(int w,int h,std::uint8_t r=0,std::uint8_t g=0,std::uint8_t b=0) {
        data.resize(image_detail::count(w,h,3));width=w;height=h;
        for(std::size_t i=0;i<data.size();i+=3) { data[i]=r;data[i+1]=g;data[i+2]=b; }
    }
    void clear() { width=height=0;data.clear(); }
};
