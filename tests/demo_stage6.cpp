#include "V0-warping-blending.hpp"
#include "V0-preprocessing.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

// Helper đo thời gian milliseconds
static double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Lưu ảnh kết quả và metadata
static void saveArtifacts(const fs::path& directory, const Stage6Output& output) {
    fs::create_directories(directory);
    if (!output.warped_a.save((directory/"warped_a.png").string()) ||
        !output.warped_b.save((directory/"warped_b.png").string()) ||
        !output.mask_a.save((directory/"mask_a.png").string()) ||
        !output.mask_b.save((directory/"mask_b.png").string()) ||
        !output.panorama.save((directory/"panorama.png").string()) ||
        !output.saveToJson((directory/"stage6.json").string())) {
        throw std::runtime_error("Khong luu duoc output Stage 6");
    }
}

// Demo tịnh tiến với ground truth
static void syntheticExample(const fs::path& directory) {
    ColorImage scene(240,120);
    for (int y = 0; y < scene.height; ++y) {
        for (int x = 0; x < scene.width; ++x) {
            const bool tile = (x/20+y/20)%2;
            scene.setPixel(x,y,tile ? 210 : 30,40+y,30+x/2);
        }
    }

    // Cắt hai ảnh với overlap 80 pixel
    ColorImage a(160,120), b(160,120);
    for (int y = 0; y < 120; ++y) {
        for (int x = 0; x < 160; ++x) {
            for (int c = 0; c < 3; ++c) {
                a.data[y][3 * x + c] = scene.data[y][3 * x + c];
                b.data[y][3 * x + c] = scene.data[y][3*(x+80)+c];
            }
        }
    }

    // Tịnh tiến ảnh B thêm 80 pixel theo x
    HomographyMatrix h;
    h.data[2] = 80;
    auto out = V0__warping_blending_process(Stage6Input(a,b,h));
    if (out.panorama.data != scene.data) {
        throw std::runtime_error("Panorama nhan tao khong khop ground truth");
    }

    // Lưu kết quả sau khi kiểm tra ground truth
    saveArtifacts(directory,out);
    if (!a.save((directory/"input_a.png").string()) ||
        !b.save((directory/"input_b.png").string()) ||
        !scene.save((directory/"ground_truth.png").string())) {
        throw std::runtime_error("Khong luu duoc anh nhan tao");
    }
    std::cout << "Vi du nhan tao: khop ground truth tung pixel\n";
}

int main(int argc, char** argv) {
    try {
        // Chọn chế độ demo
        if (argc == 3 && std::string(argv[1]) == "--synthetic") {
            syntheticExample(argv[2]);
            return 0;
        }
        if (argc != 4) {
            std::cerr << "Dung: demo_stage6 <anh_A> <anh_B> <thu_muc_output>\n"
                      << "Hoac: demo_stage6 --synthetic <thu_muc_output>\n";
            return 1;
        }

        // Đọc input và tạo thư mục output
        const fs::path directory(argv[3]);
        ColorImage a(argv[1]), b(argv[2]);
        if (a.empty() || b.empty()) {
            throw std::runtime_error("Khong doc duoc hai anh input");
        }
        fs::create_directories(directory);
        const auto pipeline_start = Clock::now();
        double stage_ms[6] = {};

        // Stage 1: Preprocessing
        auto start = Clock::now();
        V0PreprocessingController preprocessing;
        auto s1a = preprocessing.V0_grayscaleThenBlur(Stage1Input(a));
        auto s1b = preprocessing.V0_grayscaleThenBlur(Stage1Input(b));
        stage_ms[0] = milliseconds(start);

        // Stage 2: FAST Keypoint Detection
        start = Clock::now();
        FASTConfig fast_config;
        fast_config.threshold = 20;
        fast_config.consecutive_pixels = 9;
        fast_config.use_nms = true;
        fast_config.max_keypoints = 1000;
        V0FASTController detector(fast_config);
        auto s2a = detector.V0_keypoint_detection_FAST(Stage2Input(s1a.getGrayImage(),"A"));
        auto s2b = detector.V0_keypoint_detection_FAST(Stage2Input(s1b.getGrayImage(),"B"));
        stage_ms[1] = milliseconds(start);

        // Stage 3: BRIEF Description
        start = Clock::now();
        V0BriefController descriptor;
        auto s3a = descriptor.V0_description_BRIEF(s2a);
        auto s3b = descriptor.V0_description_BRIEF(s2b);
        stage_ms[2] = milliseconds(start);

        // Stage 4: Feature Matching
        start = Clock::now();
        MatchingConfig matching_config;
        matching_config.max_hamming_distance = 64;
        matching_config.ratio_threshold = 0.75f;
        matching_config.cross_check = true;
        matching_config.sort_by_distance = true;
        V0BruteMatchingController matcher(matching_config);
        Stage4Input s4input(s3a,s3b,"A","B");
        auto s4 = matcher.V0_match(s4input);
        stage_ms[3] = milliseconds(start);

        // Stage 5: Homography Estimation
        start = Clock::now();
        V0HomographyController estimator;
        auto s5 = estimator.V0_estimate_homography(s4input,s4);
        stage_ms[4] = milliseconds(start);

        // Stage 6: Warping and Blending
        start = Clock::now();
        V0WarpingBlendingController stitcher;
        auto s6 = stitcher.V0_warping_blending(Stage6Input(a,b,s5));
        stage_ms[5] = milliseconds(start);
        const double pipeline_ms = milliseconds(pipeline_start);

        // Lưu output ngoài khoảng đo thời gian
        saveArtifacts(directory,s6);
        if (!s5.saveToJson((directory/"stage5.json").string())) {
            throw std::runtime_error("Khong luu duoc homography");
        }

        // Lưu timing từng stage và toàn pipeline
        std::ofstream timing(directory/"pipeline_timing.csv");
        timing << "stage,time_ms\n";
        for (int i = 0; i < 6; ++i) {
            timing << i + 1 << ',' << stage_ms[i] << '\n';
        }
        timing << "total," << pipeline_ms << '\n';
        if (!timing) {
            throw std::runtime_error("Khong luu duoc timing pipeline");
        }

        // Hiển thị kết quả
        std::cout << "Matches: " << s4.matches.size() << ", inliers: " << s5.inlier_count
                  << ", error: " << s5.avg_inlier_error << " px\n"
                  << s6.printInfo() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Loi: " << error.what() << '\n';
        return 1;
    }
}
