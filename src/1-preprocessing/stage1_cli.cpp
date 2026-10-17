// Author: Nguyen Tan Hung (23122007), assisted by OpenAI Codex.
// stb is used only for I/O. Core algorithms live in the V0 source files.
#include "stage1_internal.hpp"
#include "../third_party/stb/stb_image.h"
#include "../third_party/stb/stb_image_write.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>

namespace fs=std::filesystem;
std::string trim(const std::string& s) {
    auto first=s.find_first_not_of(" \t\r\n");
    return first==std::string::npos?"":s.substr(first,s.find_last_not_of(" \t\r\n")-first+1);
}
int integer(const std::string& s) {
    std::size_t n=0;int v=std::stoi(s,&n);
    if(n!=s.size()) throw std::invalid_argument("Invalid integer: "+s);
    return v;
}
Stage1Config load_config(const fs::path& path) {
    std::ifstream file(path);
    if(!file) throw std::runtime_error("Cannot read config: "+path.string());
    std::map<std::string,std::string> values;
    std::string line;bool section=false;
    while(std::getline(file,line)) {
        line=trim(line.substr(0,line.find('#')));
        if(line.empty()) continue;
        if(line=="[preprocessing]") { section=true;continue; }
        auto eq=line.find('=');
        if(!section||eq==std::string::npos) throw std::invalid_argument("Invalid INI line: "+line);
        auto key=trim(line.substr(0,eq));
        if(!values.emplace(key,trim(line.substr(eq+1))).second) throw std::invalid_argument("Duplicate config key: "+key);
    }
    std::set<std::string> required={"kernel_size","sigma","border_mode","input_format","output_min","output_max"};
    if(values.size()!=required.size()) throw std::invalid_argument("Config requires exactly six preprocessing keys");
    for(auto& key:required) if(!values.count(key)) throw std::invalid_argument("Missing config key: "+key);
    Stage1Config c;c.kernel_size=integer(values.at("kernel_size"));
    std::size_t used=0;c.sigma=std::stod(values.at("sigma"),&used);
    if(used!=values.at("sigma").size()) throw std::invalid_argument("Invalid sigma");
    auto border=values.at("border_mode"),format=values.at("input_format");
    if(border=="reflect101") c.border_mode=BorderMode::Reflect101;
    else if(border=="replicate") c.border_mode=BorderMode::Replicate;
    else throw std::invalid_argument("Unsupported border_mode: "+border);
    if(format=="RGB") c.input_format=PixelFormat::RGB8;
    else if(format=="BGR") c.input_format=PixelFormat::BGR8;
    else throw std::invalid_argument("Unsupported input_format: "+format);
    c.output_min=integer(values.at("output_min"));c.output_max=integer(values.at("output_max"));
    stage1_detail::validate_config(c);return c;
}
std::string quoted(const std::string& s) {
    std::ostringstream out;out<<'"';
    for(unsigned char c:s) {
        if(c=='"'||c=='\\') out<<'\\'<<c;
        else if(c<32) out<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<int(c)<<std::dec;
        else out<<c;
    }
    out<<'"';return out.str();
}
void save_png(const fs::path& path,int w,int h,int channels,const unsigned char* pixels) {
    if(!stbi_write_png(path.string().c_str(),w,h,channels,pixels,w*channels))
        throw std::runtime_error("Cannot write image: "+path.string());
}
int main(int argc,char** argv) {
    try {
        if(argc<2) throw std::invalid_argument("Usage: stage1 IMAGE --config FILE --output-dir DIR [--runs 5] [--version 0] [--dump-input]");
        fs::path image=argv[1],config="configs/stage1.ini",output="output/stage1/full";
        int runs=5;bool dump_input=false;
        for(int i=2;i<argc;++i) {
            std::string option=argv[i];
            if(option=="--dump-input") { dump_input=true;continue; }
            if(i+1>=argc) throw std::invalid_argument("Missing value for "+option);
            std::string value=argv[++i];
            if(option=="--config") config=value;
            else if(option=="--output-dir") output=value;
            else if(option=="--runs") runs=integer(value);
            else if(option=="--version") { if(value!="0") throw std::invalid_argument("Only V0 is implemented"); }
            else throw std::invalid_argument("Unknown option: "+option);
        }
        if(runs<1) throw std::invalid_argument("runs must be positive");
        auto c=load_config(config);
        int w=0,h=0,channels=0;
        std::unique_ptr<unsigned char,decltype(&stbi_image_free)> decoded(
            stbi_load(image.string().c_str(),&w,&h,&channels,0),stbi_image_free);
        if(!decoded) throw std::runtime_error("Cannot decode image: "+image.string());
        if(channels!=3) throw std::invalid_argument("Input must have exactly 3 channels; grayscale and RGBA are rejected");
        ColorImage color(w,h);std::copy_n(decoded.get(),color.size(),color.data.begin());decoded.reset();
        fs::create_directories(output);
        std::string id=image.stem().string();
        // This lossless RGB image is the exact decoded input used by reference checks.
        if(dump_input) save_png(output/(id+"_input.png"),w,h,3,color.data.data());
        if(c.input_format==PixelFormat::BGR8)
            for(std::size_t i=0;i<color.size();i+=3) std::swap(color.data[i],color.data[i+2]);
        Stage1Input input(std::move(color),id);
        (void)V0__preprocessing_process(input,c); // One untimed warm-up.
        std::vector<Stage1Timing> timings;Stage1Result result;
        for(int r=0;r<runs;++r) {
            result=V0__preprocessing_process(input,c);timings.push_back(result.timing);
        }
        save_png(output/(id+"_grayscale.png"),w,h,1,result.grayscale.data.data());
        save_png(output/(id+"_blur.png"),w,h,1,result.blurred.data.data());
        std::ofstream json(output/(id+".json"));
        if(!json) throw std::runtime_error("Cannot write output metadata");
        json<<std::setprecision(17)<<"{\"image_id\":"<<quoted(id)<<",\"version\":\"V0\",\"width\":"<<w
            <<",\"height\":"<<h<<",\"dtype\":\"uint8\",\"channels\":1,\"output_range\":[0,255],\"input_format\":"
            <<quoted(c.input_format==PixelFormat::RGB8?"RGB":"BGR")<<",\"kernel_size\":"<<c.kernel_size<<",\"sigma\":"<<c.sigma
            <<",\"border_mode\":"<<quoted(c.border_mode==BorderMode::Reflect101?"reflect101":"replicate")
            <<",\"warmup_runs\":1,\"timings\":[";
        for(std::size_t i=0;i<timings.size();++i) {
            if(i) json<<',';
            auto& t=timings[i];
            json<<"{\"grayscale_ms\":"<<t.grayscale_ms<<",\"kernel_ms\":"<<t.kernel_ms
                <<",\"blur_ms\":"<<t.blur_ms<<",\"total_ms\":"<<t.total_ms<<'}';
        }
        json<<"]}\n";json.close();
        if(!json) throw std::runtime_error("Failed writing output metadata");
        std::cout<<id<<" "<<result.config.printInfo()<<" "<<result.timing.printInfo()<<'\n';
        return 0;
    } catch(const std::exception& e) { std::cerr<<"Stage1 error: "<<e.what()<<'\n';return 1; }
}
