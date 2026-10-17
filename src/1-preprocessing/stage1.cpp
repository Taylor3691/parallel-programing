// Author: Nguyen Tan Hung (23122007), assisted by OpenAI Codex.
// Sequential orchestration; chrono boundaries exclude file I/O.
#include "stage1_internal.hpp"
#include <chrono>
#include <memory>
#include <stdexcept>
std::string Stage1Config::printInfo() const {
    std::ostringstream s;s<<"kernel="<<kernel_size<<", sigma="<<sigma
        <<", border="<<(border_mode==BorderMode::Reflect101?"reflect101":"replicate")
        <<", format="<<(input_format==PixelFormat::RGB8?"RGB":"BGR")<<", uint8 [0,255]";return s.str();
}
std::string Stage1Timing::printInfo() const {
    std::ostringstream s;s<<"ms: grayscale="<<grayscale_ms<<", kernel="<<kernel_ms<<", blur="<<blur_ms<<", total="<<total_ms;return s.str();
}
Stage1Result V0__preprocessing_process(const Stage1Input& input,const Stage1Config& config) {
    stage1_detail::validate_config(config);stage1_detail::validate_color(input.image);
    Stage1Result result;result.image_id=input.image_id;result.config=config;
    result.input_width=input.image.width;result.input_height=input.image.height;
    using Clock=std::chrono::high_resolution_clock;
    auto t0=Clock::now();
    result.grayscale=V0__preprocessing_convert_grayscale(input.image,config);
    auto t1=Clock::now();
    auto weights=stage1_detail::kernel(config);
    auto t2=Clock::now();
    result.blurred=stage1_detail::blur_with_kernel(result.grayscale,config,weights);
    auto t3=Clock::now();
    result.timing.grayscale_ms=std::chrono::duration<double,std::milli>(t1-t0).count();
    result.timing.kernel_ms=std::chrono::duration<double,std::milli>(t2-t1).count();
    result.timing.blur_ms=std::chrono::duration<double,std::milli>(t3-t2).count();
    result.timing.total_ms=std::chrono::duration<double,std::milli>(t3-t0).count();
    stage1_detail::validate_gray(result.grayscale);stage1_detail::validate_gray(result.blurred);
    return result;
}
Output* Stage1Service::execute(const Input* input) const {
    auto typed=dynamic_cast<const Stage1Input*>(input);
    if(!typed) throw std::invalid_argument("Stage1Service requires Stage1Input");
    auto result=std::make_unique<Stage1Result>(V0__preprocessing_process(*typed,config_));
    last_ms_=result->timing.total_ms;
    return result.release();
}
