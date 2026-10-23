// Tác giả: nhóm Stage 2 (có AI hỗ trợ). Thuật toán: Lowe 2004, mục 3–4.
#include "service.h"
#include "dog_internal.h"
#include <algorithm>

namespace {
// Gaussian tách thành hai lượt 1D, giữ kết quả lượt ngang trong bộ đệm tạm.
GrayImage blur(const GrayImage& input, float sigma) {
    auto kernel = dog::weights(sigma);
    int radius = static_cast<int>(kernel.size()/2);
    GrayImage temp{input.width, input.height, std::vector<float>(input.pixels.size())};
    GrayImage out = temp;

    // Lượt ngang: đọc input và ghi bộ đệm tạm, lặp pixel gần nhất ở biên.
    for (int y = 0; y < input.height; ++y)
        for (int x = 0; x < input.width; ++x) {
            float sum = 0;
            for (int k = -radius; k <= radius; ++k)
                sum += kernel[k+radius]*input.pixels[static_cast<std::size_t>(y)*input.width+dog::clamp(x+k,input.width)];
            temp.pixels[static_cast<std::size_t>(y)*input.width+x] = sum;
        }

    // Lượt dọc: đọc bộ đệm tạm để hoàn tất tích chập Gaussian 2D.
    for (int y = 0; y < input.height; ++y)
        for (int x = 0; x < input.width; ++x) {
            float sum = 0;
            for (int k = -radius; k <= radius; ++k)
                sum += kernel[k+radius]*temp.pixels[static_cast<std::size_t>(dog::clamp(y+k,input.height))*input.width+x];
            out.pixels[static_cast<std::size_t>(y)*input.width+x] = sum;
        }

    return out;
}

// Lấy pixel (2x,2y) từ layer đã blur; kích thước lẻ được chia nguyên xuống.
GrayImage downsample(const GrayImage& input) {
    GrayImage out{input.width/2, input.height/2, {}};
    out.pixels.resize(static_cast<std::size_t>(out.width)*out.height);

    for (int y = 0; y < out.height; ++y)
        for (int x = 0; x < out.width; ++x)
            out.pixels[static_cast<std::size_t>(y)*out.width+x] = input.pixels[static_cast<std::size_t>(2*y)*input.width+2*x];

    return out;
}
}

// Detector tuần tự: xây pyramid, xử lý từng ứng viên rồi chọn keypoint toàn ảnh.
Stage2Result V0__keypoint_detection_DoG(const Stage2Input& input, const Stage2Config& config) {
    auto total = dog::Clock::now();
    dog::validate(input, config);

    Stage2Result result;
    result.image_id = input.image_id;
    result.config = config;
    result.response_map = {input.image.width, input.image.height, std::vector<float>(input.image.pixels.size(),0)};

    auto start = dog::Clock::now();
    // Chỉ bổ sung sigma còn thiếu vì input đã có mức làm mượt input_sigma.
    GrayImage base = blur(input.image, std::sqrt(config.base_sigma*config.base_sigma-config.input_sigma*config.input_sigma));
    result.timing.pyramid_ms += dog::elapsed(start);

    std::vector<dog::Candidate> candidates;
    const auto p = dog::params(config);

    // Mỗi octave giữ cùng độ phân giải; dừng khi không còn đủ lân cận 3×3.
    for (int octave = 0; octave < config.num_octaves && base.width >= 3 && base.height >= 3; ++octave) {
        start = dog::Clock::now();
        std::vector<GrayImage> gaussian;
        gaussian.push_back(std::move(base));

        // Tạo S+3 Gaussian; sigma bổ sung = sqrt(sigma_đích² − sigma_trước²).
        for (int s = 1; s < config.scales_per_octave+3; ++s) {
            float before = config.base_sigma*std::pow(2.0f,static_cast<float>(s-1)/config.scales_per_octave);
            float after = config.base_sigma*std::pow(2.0f,static_cast<float>(s)/config.scales_per_octave);
            gaussian.push_back(blur(gaussian.back(),std::sqrt(after*after-before*before)));
        }

        // S+2 layer DoG là hiệu Gaussian liền kề, lưu liên tiếp để tìm cực trị 3D.
        int w = gaussian[0].width, h = gaussian[0].height, plane = w*h;
        std::vector<float> differences(static_cast<std::size_t>(plane)*(config.scales_per_octave+2));

        for (int s = 0; s < config.scales_per_octave+2; ++s)
            for (int i = 0; i < plane; ++i)
                differences[static_cast<std::size_t>(s)*plane+i] = gaussian[s+1].pixels[i]-gaussian[s].pixels[i];

        // Layer S có sigma gấp đôi layer 0; giảm mẫu nó để làm base của octave kế tiếp.
        if (octave+1 < config.num_octaves) base = downsample(gaussian[config.scales_per_octave]);
        result.timing.pyramid_ms += dog::elapsed(start);

        // Chỉ giữ pyramid cho lần minh họa riêng; benchmark không sao chép dữ liệu này.
        if (config.capture_trace) {
            DoGOctaveTrace trace;
            trace.gaussian = gaussian;

            for (int s = 0; s < config.scales_per_octave+2; ++s)
                trace.differences.push_back({w,h,std::vector<float>(differences.begin()+s*plane,differences.begin()+(s+1)*plane)});
            result.pyramid_trace.push_back(std::move(trace));
        }

        start = dog::Clock::now();

        // Duyệt tuần tự mọi vị trí trong S layer tìm kiếm; detect dùng cùng quy tắc với CUDA.
        for (int i = 0; i < plane*config.scales_per_octave; ++i) {
            dog::Candidate trace[2];
            auto candidate = dog::detect(differences.data(),w,h,octave,input.image.width,input.image.height,i,p,
                                         config.capture_trace ? trace : nullptr);

            if (config.capture_trace) {
                if (trace[0].valid) result.extrema_trace.push_back(trace[0].point);
                if (trace[1].valid) result.refined_trace.push_back(trace[1].point);
                if (candidate.valid) result.filtered_trace.push_back(candidate.point);
            }

            if (candidate.valid) candidates.push_back(candidate);
        }

        result.timing.detection_ms += dog::elapsed(start);

        start = dog::Clock::now();

        // Response map lấy max |DoG| qua layer/octave, chiếu về độ phân giải ảnh gốc để minh họa.
        for (int y = 0; y < input.image.height; ++y)
            for (int x = 0; x < input.image.width; ++x) {
                auto i = static_cast<std::size_t>(y)*input.image.width+x;
                int ox = dog::clamp(x >> octave,w), oy = dog::clamp(y >> octave,h);

                for (int s = 1; s <= config.scales_per_octave; ++s)
                    result.response_map.pixels[i] = std::max(result.response_map.pixels[i],std::fabs(dog::value(differences.data(),w,h,s,ox,oy)));
            }

        result.timing.response_ms += dog::elapsed(start);
    }

    start = dog::Clock::now();
    // Gom mọi octave rồi xếp mạnh đến yếu; khóa phụ giữ thứ tự xác định khi bằng response.
    std::sort(candidates.begin(),candidates.end(),dog::Stronger{});

    // NMS tham lam giữ điểm mạnh trước, loại điểm gần và dừng khi đủ max_keypoints.
    for (const auto& candidate : candidates) {
        if (result.keypoints.size() >= static_cast<std::size_t>(config.max_keypoints)) break;
        bool conflict = false;

        for (const auto& kept : result.keypoints)
            if (dog::conflicts(candidate.point,kept,config.nms_radius)) { conflict = true; break; }

        if (!conflict) result.keypoints.push_back(candidate.point);
    }

    result.timing.selection_ms = dog::elapsed(start);
    // Tạo ảnh báo cáo và kiểm tra output; total_ms gồm các bước này, không gồm đọc/ghi file.
    dog::visualize(result,input.image);
    dog::validate_result(result,input,config);
    result.timing.total_ms = dog::elapsed(total);

    return result;
}

Stage2Result V0__keypoint_detection_process(const Stage2Input& in, const Stage2Config& config) {
    return V0__keypoint_detection_DoG(in,config);
}
