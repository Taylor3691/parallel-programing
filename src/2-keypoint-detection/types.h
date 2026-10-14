#pragma once
#include "../include/data.h"
#include "../include/image.h"
#include <string>
#include <vector>

struct Stage2Input : Input {
    GrayImage image;
    std::string image_id;

    std::string getType() const override { return "Stage2Input"; }
    std::string printInfo() const override { return image_id + ": " + std::to_string(image.width) + "x" + std::to_string(image.height); }
    Stage2Input* clone() const override { return new Stage2Input(*this); }
    void clear() override { image = {}; image_id.clear(); }
};

struct Stage2Config : Data {
    // Chỉ bật trong lần chạy minh họa riêng, không dùng khi benchmark.
    bool capture_trace = false;
    int num_octaves = 4;
    int scales_per_octave = 3;
    float base_sigma = 1.6f;
    float input_sigma = 0.5f;

    // Ngưỡng tương phản sau khi nhân với scales_per_octave.
    float response_threshold = 0.04f;

    // Tỷ số trị riêng tối đa của Hessian theo không gian.
    float edge_threshold = 10.0f;
    int refinement_steps = 5;

    // Bước bổ sung để loại điểm gần nhau; đơn vị là pixel của ảnh gốc.
    int nms_radius = 3;
    int max_keypoints = 2000;

    // Đơn vị là pixel của ảnh gốc.
    int border_size = 8;

    std::string getType() const override { return "DoGConfig"; }
    std::string printInfo() const override { return "SIFT-style DoG"; }
    Stage2Config* clone() const override { return new Stage2Config(*this); }
    void clear() override { *this = Stage2Config{}; }
};

struct Keypoint {
    float x = 0, y = 0;

    // Độ tương phản DoG có dấu sau nội suy.
    float response = 0;

    // Sigma Gaussian tính theo pixel của ảnh gốc.
    float scale = 0;

    // Việc xác định hướng thuộc Stage 3.
    float angle = 0;
    int octave = 0;

    // Chỉ số mức scale trong octave này sau tinh chỉnh.
    float layer = 0;
};

struct Stage2Timing {
    double pyramid_ms = 0;

    // Tìm cực trị, tinh chỉnh, lọc tương phản và đáp ứng cạnh; bao gồm gom ứng viên trên CUDA.
    double detection_ms = 0;
    double selection_ms = 0;
    double response_ms = 0;
    double visualization_ms = 0;

    // Thời gian các bước trên GPU của V1, bao gồm thao tác Thrust.
    double kernel_ms = 0;

    // Truyền ảnh và kết quả tường minh; không gồm các lần truyền dữ liệu điều khiển nhỏ.
    double transfer_ms = 0;

    // Thời gian toàn bộ Stage 2, không gồm đọc/ghi đĩa.
    double total_ms = 0;
};

struct DoGOctaveTrace {
    std::vector<GrayImage> gaussian, differences;
};

struct Stage2Result : Output {
    std::vector<DoGOctaveTrace> pyramid_trace;
    std::vector<Keypoint> extrema_trace, refined_trace, filtered_trace;
    std::vector<Keypoint> keypoints;

    // Đáp ứng DoG có trị tuyệt đối lớn nhất qua các octave/layer, tại độ phân giải ảnh gốc.
    FloatImage response_map;
    ColorImage visualization;
    Stage2Timing timing;
    Stage2Config config;
    std::string algorithm = "SIFT-style DoG";
    std::string image_id;
    std::string device_name = "CPU (single thread)";
    int version = 0;

    std::string getType() const override { return "Stage2Result"; }
    std::string printInfo() const override { return algorithm + ": " + std::to_string(keypoints.size()) + " keypoints"; }
    Stage2Result* clone() const override { return new Stage2Result(*this); }
    void clear() override { *this = Stage2Result{}; }
};
