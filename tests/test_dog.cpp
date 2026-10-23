// Tác giả: nhóm Stage 2 (có AI hỗ trợ; xem documents/stage2-dog.md).
#include "2-keypoint-detection/service.h"
#include "2-keypoint-detection/dog_internal.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
template<class F> void rejects(F run) {
    bool rejected = false;
    try { run(); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected,"Invalid input/config was accepted");
}

Stage2Input constant(int w, int h, float value = 0.5f) {
    Stage2Input in;
    in.image = {w,h,std::vector<float>(static_cast<std::size_t>(w)*h,value)};
    in.image_id = "synthetic";

    return in;
}

struct Blob { float x, y, sigma, amplitude; };
const Blob blobs[] = {{35.3f,38.2f,2.8f,0.4f}, {105.2f,43.4f,5.0f,-0.4f}, {70.4f,115.3f,8.0f,0.4f}};
Stage2Input blob_image() {
    auto in = constant(192,160);

    for (int y = 0; y < in.image.height; ++y)
        for (int x = 0; x < in.image.width; ++x) {
            float value = 0.5f;

            for (const auto& blob : blobs) {
                float dx = x-blob.x, dy = y-blob.y;
                value += blob.amplitude*std::exp(-(dx*dx+dy*dy)/(2*blob.sigma*blob.sigma));
            }

            in.image.pixels[static_cast<std::size_t>(y)*in.image.width+x] = std::clamp(value,0.0f,1.0f);
        }

    return in;
}

void same(const Stage2Result& a, const Stage2Result& b, float tolerance = 0) {
    require(a.keypoints.size() == b.keypoints.size(),"Keypoint count mismatch");

    for (std::size_t i = 0; i < a.keypoints.size(); ++i) {
        const auto& x = a.keypoints[i]; const auto& y = b.keypoints[i];
        require(std::fabs(x.x-y.x) <= tolerance && std::fabs(x.y-y.y) <= tolerance
            && std::fabs(x.scale-y.scale) <= tolerance && std::fabs(x.response-y.response) <= tolerance
            && std::fabs(x.layer-y.layer) <= tolerance && x.octave == y.octave,"Ordered keypoint mismatch");
    }

    require(a.response_map.pixels.size() == b.response_map.pixels.size(),"Response map size mismatch");

    for (std::size_t i = 0; i < a.response_map.pixels.size(); ++i)
        require(std::fabs(a.response_map.pixels[i]-b.response_map.pixels[i]) <= tolerance,"Response map mismatch");
}

Stage2Result process(const Stage2Input& in, const Stage2Config& c, bool cuda) {
#ifdef DOG_WITH_CUDA
    if (cuda) return V1__keypoint_detection_process(in,c);
#else
    require(!cuda,"CUDA tests require a CUDA build");
#endif
    return V0__keypoint_detection_process(in,c);
}

void suite(bool cuda) {
    Stage2Config c;

    // Các ảnh được tạo từ công thức này chưa được làm mượt trước.
    c.input_sigma = 0;
    auto blank = constant(64,48);
    require(process(blank,c,cuda).keypoints.empty(),"Constant image has keypoints");

    for (auto size : {1,2,3,7}) require(process(constant(size,size),c,cuda).keypoints.empty(),"Tiny constant image has keypoints");
    auto edge = constant(80,64);

    for (int y = 0; y < edge.image.height; ++y)
        for (int x = 0; x < edge.image.width; ++x) edge.image.pixels[y*edge.image.width+x] = x < 40 ? 0.1f : 0.9f;
    require(process(edge,c,cuda).keypoints.empty(),"Straight edge accepted as isolated feature");
    auto in = blob_image();
    auto result = process(in,c,cuda);
    dog::validate_result(result,in,c);
    require(result.keypoints.size() >= 3,"Synthetic bright/dark blobs were not detected");

    for (const auto& blob : blobs) {
        const Keypoint* nearest = nullptr;
        float minimum = std::numeric_limits<float>::max();

        for (const auto& k : result.keypoints) {
            float distance = std::hypot(k.x-blob.x,k.y-blob.y);

            if (distance < minimum) { minimum = distance; nearest = &k; }
        }

        require(minimum < 0.8f,"Subpixel localization inaccurate on Gaussian blob");

        // Cực trị DoG liên tục theo công thức: sigma_lower = blob_sigma/sqrt(k).
        float expected = blob.sigma/std::sqrt(std::pow(2.0f,1.0f/c.scales_per_octave));
        require(std::fabs(nearest->scale/expected-1) < 0.15f,"Blob scale outside 15% analytic tolerance");
        require(nearest->response*blob.amplitude < 0,"Bright/dark response sign incorrect");
    }

    same(result,process(in,c,cuda));
    Stage2Config limit = c; limit.max_keypoints = 1;
    auto limited = process(in,limit,cuda);
    require(limited.keypoints.size() == 1,"max_keypoints not enforced");
    require(limited.keypoints[0].response == result.keypoints[0].response,"Top-ranked point changed");
    limit.max_keypoints = 0;
    require(process(in,limit,cuda).keypoints.empty(),"Zero keypoint limit not enforced");
    limit = c; limit.border_size = 200;
    require(process(in,limit,cuda).keypoints.empty(),"Border exclusion not enforced");
    limit = c; limit.response_threshold = 1;
    require(process(in,limit,cuda).keypoints.empty(),"Contrast threshold not enforced");
    auto invalid = in; invalid.image.pixels[0] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { process(invalid,c,cuda); });
    invalid = in; invalid.image.pixels[0] = 1.1f;
    rejects([&] { process(invalid,c,cuda); });
    invalid = in; invalid.image.pixels.pop_back();
    rejects([&] { process(invalid,c,cuda); });
    invalid = in; invalid.image.width = 0;
    rejects([&] { process(invalid,c,cuda); });
    limit = c; limit.input_sigma = 2;
    rejects([&] { process(in,limit,cuda); });
    limit = c; limit.scales_per_octave = 0;
    rejects([&] { process(in,limit,cuda); });
    limit = c; limit.max_keypoints = -1;
    rejects([&] { process(in,limit,cuda); });
    limit = c; limit.edge_threshold = std::numeric_limits<float>::infinity();
    rejects([&] { process(in,limit,cuda); });
    DoGService service(c,cuda ? 1 : 0);
    std::unique_ptr<Output> output(service.excute(&in));
    auto* stage = dynamic_cast<Stage2Result*>(output.get());
    require(stage != nullptr,"Service output type mismatch");
    same(result,*stage);
    rejects([&] { service.excute(nullptr); });

    if (cuda) {
        same(V0__keypoint_detection_process(in,c),result,1e-3f);

        for (int scales : {2,4}) {
            Stage2Config alternate = c;
            alternate.scales_per_octave = scales;
            alternate.nms_radius = 0;
            alternate.input_sigma = 0.5f;
            same(V0__keypoint_detection_process(in,alternate),process(in,alternate,true),1e-3f);
        }

        std::cout << "V0/V1 agreement: count/order exact, coordinates/scale/map within 1e-3; GPU: " << result.device_name << '\n';
    }

    std::cout << (cuda ? "V1" : "V0") << " tests passed; " << result.keypoints.size() << " synthetic keypoints\n";
}
}

int main(int argc, char** argv) {
    try {
        bool cuda = argc == 2 && std::string(argv[1]) == "--cuda";
        require(argc == 1 || cuda,"Use test_dog [--cuda]");
        float a[3][4] = {{2,0,0,4},{0,3,0,9},{0,0,4,16}}, solution[3] = {};
        require(dog::solve(a,solution) && solution[0] == 2 && solution[1] == 3 && solution[2] == 4,"Taylor solver failed");
        float singular[3][4] = {};
        require(!dog::solve(singular,solution),"Singular Hessian accepted");

        // Đỉnh bậc hai trong không gian–scale dùng để kiểm tra riêng việc định vị và loại đáp ứng cạnh.
        dog::Params p{3,5,0,0,100,1.6f,0.01f,10};
        std::vector<float> d(9*9*5);
        auto quadratic = [&](float ax, float ay) {
            for (int s = 0; s < 5; ++s)
                for (int y = 0; y < 9; ++y)
                    for (int x = 0; x < 9; ++x)
                        d[(s*9+y)*9+x] = 0.2f-ax*(x-4)*(x-4)-ay*(y-4)*(y-4)-0.03f*(s-2)*(s-2);
        };
        quadratic(0.01f,0.01f);
        require(dog::detect(d.data(),9,9,0,9,9,81+4*9+4,p).valid,"Isotropic quadratic peak rejected");
        quadratic(0.001f,0.1f);
        require(!dog::detect(d.data(),9,9,0,9,9,81+4*9+4,p).valid,"Elongated Hessian edge accepted");
        quadratic(0.01f,0.01f);
        d[(2*9+4)*9+5] = d[(2*9+4)*9+4];
        require(!dog::detect(d.data(),9,9,0,9,9,81+4*9+4,p).valid,"Equal-neighbor plateau accepted");
        suite(cuda);

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';

        return 1;
    }
}
