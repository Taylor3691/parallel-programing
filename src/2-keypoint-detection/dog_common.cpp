#include "service.h"
#include "dog_internal.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace dog {
// Kiểm tra input/config trước khi cấp phát pyramid hoặc truy cập pixel.
void validate(const Stage2Input& in, const Stage2Config& c) {
    const auto& image = in.image;

    // Kích thước và số pixel phải khớp; giới hạn kích thước bảo vệ phép tính chỉ số.
    if (image.width <= 0 || image.height <= 0
        || image.width > 16384 || image.height > 16384
        || image.pixels.size() != static_cast<std::size_t>(image.width)*image.height)
        throw std::invalid_argument("Image must have positive dimensions <=16384 and width*height pixels");

    // Hai phiên bản cùng nhận float grayscale trong [0,1], không chấp nhận NaN/Inf.
    for (float pixel : image.pixels)
        if (!std::isfinite(pixel) || pixel < 0 || pixel > 1)
            throw std::invalid_argument("Input pixels must be finite floats in [0,1]");

    // Ràng buộc miền tham số và tránh tràn chỉ số int khi duyệt ứng viên.
    if (c.num_octaves < 1 || c.num_octaves > 12 || c.scales_per_octave < 1 || c.scales_per_octave > 8
        || c.refinement_steps < 1 || c.refinement_steps > 10
        || !std::isfinite(c.base_sigma) || c.base_sigma < 0.5f || c.base_sigma > 16
        || !std::isfinite(c.input_sigma) || c.input_sigma < 0 || c.input_sigma > c.base_sigma
        || !std::isfinite(c.response_threshold) || c.response_threshold <= 0 || c.response_threshold > 1
        || !std::isfinite(c.edge_threshold) || c.edge_threshold < 1 || c.edge_threshold > 1000
        || c.nms_radius < 0 || c.nms_radius > 16384 || c.border_size < 0 || c.border_size > 16384
        || c.max_keypoints < 0 || c.max_keypoints > 1000000
        || image.pixels.size()*static_cast<std::size_t>(c.scales_per_octave) > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Invalid DoG configuration (see documents/stage2-dog.md)");
}

// Kiểm tra kết quả trước khi chuyển cho Stage 3 hoặc ghi file.
void validate_result(const Stage2Result& r, const Stage2Input& in, const Stage2Config& c) {
    if (r.keypoints.size() > static_cast<std::size_t>(c.max_keypoints)
        || r.response_map.width != in.image.width || r.response_map.height != in.image.height
        || r.response_map.pixels.size() != in.image.pixels.size()
        || r.visualization.width != in.image.width || r.visualization.height != in.image.height
        || r.visualization.pixels.size() != in.image.pixels.size()*3)
        throw std::runtime_error("Invalid Stage 2 result dimensions/count");

    for (const auto& k : r.keypoints)
        if (!std::isfinite(k.x) || !std::isfinite(k.y) || !std::isfinite(k.response)
            || !std::isfinite(k.scale) || !std::isfinite(k.layer) || !std::isfinite(k.angle)
            || k.scale <= 0 || k.x < c.border_size || k.y < c.border_size
            || k.x >= in.image.width-c.border_size || k.y >= in.image.height-c.border_size
            || k.octave < 0 || k.octave >= c.num_octaves)
            throw std::runtime_error("Invalid keypoint");

    for (float pixel : r.response_map.pixels)
        if (!std::isfinite(pixel) || pixel < 0) throw std::runtime_error("Invalid response map");
}

// Kernel Gaussian 1D dùng cho hai lượt tích chập ngang/dọc.
std::vector<float> weights(float sigma) {
    // Sigma gần 0 dùng kernel đồng nhất, tránh chia cho 0 khi không cần blur bổ sung.
    if (sigma <= 1e-6f) return {1};
    // Cắt kernel tại 3 sigma; hệ số chuẩn hóa được thay bằng chuẩn hóa tổng rời rạc.
    int radius = static_cast<int>(std::ceil(3*sigma));
    std::vector<float> kernel(2*radius+1);
    double sum = 0;

    for (int x = -radius; x <= radius; ++x) {
        kernel[x+radius] = std::exp(-static_cast<float>(x*x)/(2*sigma*sigma));
        sum += kernel[x+radius];
    }

    // Tổng trọng số bằng 1 giúp giữ mức sáng của vùng ảnh hằng.
    for (float& weight : kernel) weight = static_cast<float>(weight/sum);

    return kernel;
}

// Tạo ảnh RGB phục vụ báo cáo; không thay đổi input hoặc danh sách keypoint.
void visualize(Stage2Result& r, const GrayImage& image) {
    auto start = Clock::now();
    r.visualization = {image.width, image.height, std::vector<unsigned char>(image.pixels.size()*3)};

    // Sao chép grayscale sang ba kênh RGB và đổi [0,1] sang byte [0,255].
    for (std::size_t i = 0; i < image.pixels.size(); ++i) {
        auto pixel = static_cast<unsigned char>(std::lround(image.pixels[i]*255));

        for (int channel = 0; channel < 3; ++channel) r.visualization.pixels[3*i+channel] = pixel;
    }

    // Vẽ dấu cộng đỏ tại tọa độ làm tròn; chặn biên cho từng pixel của dấu vẽ.
    for (const auto& k : r.keypoints) {
        int x = static_cast<int>(std::lround(k.x)), y = static_cast<int>(std::lround(k.y));

        for (int offset = -3; offset <= 3; ++offset)
            for (int direction = 0; direction < 2; ++direction) {
                int px = x + (direction ? 0 : offset), py = y + (direction ? offset : 0);

                if (px < 0 || py < 0 || px >= image.width || py >= image.height) continue;
                std::size_t i = (static_cast<std::size_t>(py)*image.width+px)*3;
                r.visualization.pixels[i] = 255;
                r.visualization.pixels[i+1] = 32;
                r.visualization.pixels[i+2] = 32;
            }
    }

    r.timing.visualization_ms = elapsed(start);
}

// không gian tên dog
}

// Chọn phiên bản qua Service chung; bản build CPU từ chối yêu cầu CUDA.
DoGService::DoGService(Stage2Config config, int version) : config_(std::move(config)), version_(version) {
    if (version != 0 && version != 1) throw std::invalid_argument("DoG supports versions 0 and 1");
#ifndef DOG_WITH_CUDA
    if (version == 1) throw std::invalid_argument("Rebuild with CUDA to use V1");
#endif
}

// Chuyển Input chung sang Stage2Input rồi gọi V0/V1; bên gọi sở hữu Output được cấp phát.
Output* DoGService::excute(const Input* input) const {
    const auto* stage = dynamic_cast<const Stage2Input*>(input);

    if (!stage) throw std::invalid_argument("DoGService requires Stage2Input");

    Stage2Result result;
#ifdef DOG_WITH_CUDA
    if (version_ == 1) result = V1__keypoint_detection_process(*stage, config_);
    else
#endif
        result = V0__keypoint_detection_process(*stage, config_);
    last_ms_ = result.timing.total_ms;

    return new Stage2Result(std::move(result));
}
