// Author: Nguyen Tan Hung (23122007), assisted by OpenAI Codex.
// Independent small expected values, invariants and API integration checks.
#include "stage1_internal.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <type_traits>

int assertions=0;
void check(bool ok,const char* message) {
    ++assertions;if(!ok) throw std::runtime_error(message);
}
template<class F> void rejects(F action) {
    bool threw=false;try { action(); } catch(const std::exception&) { threw=true; }
    check(threw,"Expected exception");
}
void test_grayscale() {
    Stage1Config c;ColorImage rgb(5,1);
    rgb.data={0,0,0,255,255,255,255,0,0,0,255,0,0,0,255};
    auto original=rgb.data;
    check(V0__preprocessing_convert_grayscale(rgb,c).data==std::vector<std::uint8_t>({0,255,76,150,29}),"Known luminance values");
    check(rgb.data==original,"Input remains unchanged");
    for(std::size_t i=0;i<rgb.size();i+=3) std::swap(rgb.data[i],rgb.data[i+2]);
    c.input_format=PixelFormat::BGR8;
    check(V0__preprocessing_convert_grayscale(rgb,c).data==std::vector<std::uint8_t>({0,255,76,150,29}),"BGR conversion");
}
void test_kernel_and_borders() {
    Stage1Config c;
    for(int size:{1,3,5,9,31}) for(double sigma:{0.1,1.0,5.0,1e-300,1e300}) {
        c.kernel_size=size;c.sigma=sigma;auto k=stage1_detail::kernel(c);
        check(std::abs(std::accumulate(k.begin(),k.end(),0.0)-1)<1e-12,"Kernel normalization");
        for(std::size_t i=0;i<k.size();++i) {
            check(std::isfinite(k[i])&&k[i]>=0,"Finite nonnegative weights");
            check(k[i]==k[k.size()-i-1],"Kernel symmetry");
        }
    }
    check(stage1_detail::border_index(-1,3,BorderMode::Reflect101)==1,"Reflect left");
    check(stage1_detail::border_index(3,3,BorderMode::Reflect101)==1,"Reflect right");
    check(stage1_detail::border_index(-100,1,BorderMode::Reflect101)==0,"Singleton border");
    check(stage1_detail::border_index(-9,3,BorderMode::Replicate)==0,"Replicate left");
    check(stage1_detail::border_index(9,3,BorderMode::Replicate)==2,"Replicate right");
    // sigma yields 1D ratios 1:2:1, so exact discrete 2D weights are /16.
    c.kernel_size=3;c.sigma=std::sqrt(1/(2*std::log(2.0)));c.border_mode=BorderMode::Replicate;
    GrayImage impulse(5,5);impulse.at(2,2)=16;
    auto blurred=V0__preprocessing_gaussian_blur(impulse,c);
    check(blurred.data==std::vector<std::uint8_t>({0,0,0,0,0,0,1,2,1,0,0,2,4,2,0,0,1,2,1,0,0,0,0,0,0}),"Hand-computed impulse");
    GrayImage line(3,1);line.data={0,16,0};
    check(V0__preprocessing_gaussian_blur(line,c).data==std::vector<std::uint8_t>({4,8,4}),"Hand-computed replicate");
    c.border_mode=BorderMode::Reflect101;
    check(V0__preprocessing_gaussian_blur(line,c).data==std::vector<std::uint8_t>({8,8,8}),"Hand-computed reflect101");
}
void test_patterns_and_api() {
    static_assert(std::is_base_of_v<Data,Stage1Config>);
    static_assert(std::is_base_of_v<Data,Stage1Timing>);
    static_assert(std::is_base_of_v<Input,Stage1Input>);
    static_assert(std::is_base_of_v<Output,Stage1Result>);
    static_assert(std::is_base_of_v<Service,Stage1Service>);
    Stage1Config c;
    for(auto size:{std::pair{1,1},std::pair{1,7},std::pair{7,1},std::pair{2,2}})
        for(auto border:{BorderMode::Reflect101,BorderMode::Replicate}) {
            c.border_mode=border;
            for(int value:{0,127,255}) {
                GrayImage g(size.first,size.second,static_cast<std::uint8_t>(value));
                check(V0__preprocessing_gaussian_blur(g,c).data==g.data,"Constant and tiny images preserved");
            }
        }
    c=Stage1Config{};std::mt19937 rng(23122007);
    for(int pattern=0;pattern<3;++pattern) {
        GrayImage g(23,17);
        for(int y=0;y<17;++y) for(int x=0;x<23;++x)
            g.at(x,y)=static_cast<std::uint8_t>(pattern==0?x*10:pattern==1?((x+y)%2)*255:rng()%256);
        c.kernel_size=1;check(V0__preprocessing_gaussian_blur(g,c).data==g.data,"Kernel one is identity");
        c.kernel_size=5;auto out=V0__preprocessing_gaussian_blur(g,c);
        check(out.width==g.width&&out.height==g.height,"Shape preserved");
    }
    Stage1Input input(ColorImage(7,5,90,130,170),"handoff");auto saved=input.image.data;
    Stage1Service service(c);std::unique_ptr<Output> base(service.execute(&input));
    auto* out=dynamic_cast<Stage1Result*>(base.get());check(out!=nullptr,"Service returns Stage1Result");
    // Same public data fields/constructor used by Harris Stage2Input, no rescale.
    struct Stage2InputLike { GrayImage image;std::string image_id; };
    Stage2InputLike stage2{out->blurred,out->image_id};
    check(stage2.image.size()==35&&stage2.image.at(0,0)==123,"Stage2 handoff uint8 pixel");
    check(stage2.image_id=="handoff"&&input.image.data==saved,"Identifier and immutable input");
    auto& t=out->timing;
    check(std::isfinite(t.total_ms)&&t.total_ms>=0,"Finite timing");
    check(std::abs(t.grayscale_ms+t.kernel_ms+t.blur_ms-t.total_ms)<1e-6,"Timing partitions");
    check(service.getExecutionTime()==t.total_ms,"Service execution time");
    std::unique_ptr<Stage1Result> copy(out->clone());copy->blurred.at(0,0)=0;
    check(out->blurred.at(0,0)==123,"Deep output clone");copy->clear();check(copy->blurred.empty(),"Output clear");
    std::unique_ptr<Stage1Input> input_copy(input.clone());input_copy->image.data[0]=0;
    check(input.image.data[0]==90,"Deep input clone");input_copy->clear();check(input_copy->image.empty(),"Input clear");
    rejects([&] { service.execute(nullptr); });
    struct OtherInput : Input {
        std::string getType() const override { return "OtherInput"; }
        std::string printInfo() const override { return ""; }
        OtherInput* clone() const override { return new OtherInput; }
        void clear() override {}
    } other;
    rejects([&] { service.execute(&other); });
}
void test_errors() {
    Stage1Config c;ColorImage image(2,2);
    rejects([&] { V0__preprocessing_convert_grayscale(ColorImage{},c); });
    for(int length:{4,15,17}) { image.data.resize(length);rejects([&] { V0__preprocessing_convert_grayscale(image,c); }); }
    image=ColorImage(2,2);
    for(int k:{-1,0,2,256,257}) { c.kernel_size=k;rejects([&] { V0__preprocessing_process({image,"bad"},c); }); }
    c=Stage1Config{};
    for(double s:{0.0,-1.0,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()}) {
        c.sigma=s;rejects([&] { V0__preprocessing_gaussian_blur(GrayImage(2,2),c); });
    }
    c=Stage1Config{};c.input_format=static_cast<PixelFormat>(99);
    rejects([&] { V0__preprocessing_convert_grayscale(image,c); });
    c=Stage1Config{};c.border_mode=static_cast<BorderMode>(99);
    rejects([&] { V0__preprocessing_gaussian_blur(GrayImage(2,2),c); });
    c=Stage1Config{};c.output_max=1;rejects([&] { V0__preprocessing_convert_grayscale(image,c); });
    c=Stage1Config{};rejects([&] { V0__preprocessing_gaussian_blur(GrayImage{},c); });
    auto gray=GrayImage(2,2);gray.data.pop_back();rejects([&] { V0__preprocessing_gaussian_blur(gray,c); });
    rejects([&] { ColorImage(-1,1); });
    rejects([&] { stage1_detail::quantize(std::numeric_limits<double>::quiet_NaN()); });
    rejects([&] { stage1_detail::quantize(std::numeric_limits<double>::infinity()); });
}
int main() {
    try { test_grayscale();test_kernel_and_borders();test_patterns_and_api();test_errors();
        std::cout<<"PASS: "<<assertions<<" C++ assertions (luminance, Gaussian, borders, patterns, errors, ownership, Stage2 handoff)\n";return 0;
    } catch(const std::exception& e) { std::cerr<<"FAIL after "<<assertions<<": "<<e.what()<<'\n';return 1; }
}
