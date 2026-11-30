/**
 * @file test_v1_stage3.cpp
 * @brief Unit tests and multi-resolution benchmark for Stage 3 V1 (Basic CUDA) vs V0 (CPU).
 * @authors Lê Đức Thành (23120165)
 * @date 2026-11-29
 */

#include "V0-BRIEF.hpp"
#include "V1-BRIEF.hpp"
#include "V0-FAST.hpp"
#include "V0-preprocessing.hpp"
#include "cuda_device_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void assertBitExact(const Stage3Output& v0, const Stage3Output& v1, const std::string& context) {
    if (v0.skipped_border_keypoints != v1.skipped_border_keypoints) {
        std::ostringstream oss;
        oss << "[" << context << "] skipped_border_keypoints mismatch: V0="
            << v0.skipped_border_keypoints << " vs V1=" << v1.skipped_border_keypoints;
        throw std::runtime_error(oss.str());
    }
    if (v0.descriptors.size() != v1.descriptors.size()) {
        std::ostringstream oss;
        oss << "[" << context << "] descriptors.size() mismatch: V0="
            << v0.descriptors.size() << " vs V1=" << v1.descriptors.size();
        throw std::runtime_error(oss.str());
    }

    for (std::size_t i = 0; i < v0.descriptors.size(); ++i) {
        const auto& a = v0.descriptors[i];
        const auto& b = v1.descriptors[i];
        if (a.keypoint.x != b.keypoint.x || a.keypoint.y != b.keypoint.y) {
            std::ostringstream oss;
            oss << "[" << context << "] keypoint order/coord mismatch at index " << i
                << ": V0=(" << a.keypoint.x << "," << a.keypoint.y << ") vs V1=("
                << b.keypoint.x << "," << b.keypoint.y << ")";
            throw std::runtime_error(oss.str());
        }
        for (std::size_t w = 0; w < BriefDescriptor::kWordCount; ++w) {
            if (a.descriptor.words[w] != b.descriptor.words[w]) {
                std::ostringstream oss;
                oss << "[" << context << "] descriptor bit mismatch at keypoint " << i
                    << " word " << w << ": V0=0x" << std::hex << a.descriptor.words[w]
                    << " vs V1=0x" << b.descriptor.words[w];
                throw std::runtime_error(oss.str());
            }
        }
    }
}

GrayImage makeSyntheticTexturedImage(int width, int height) {
    GrayImage img(width, height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int v = (x * 37 + y * 53 + (x ^ y) * 19 + ((x * y) % 97)) & 0xFF;
            img.at(x, y) = static_cast<std::uint8_t>(v);
        }
    }
    return img;
}

void testSyntheticBorderAndNonFinite() {
    const int W = 640;
    const int H = 480;
    GrayImage img = makeSyntheticTexturedImage(W, H);

    std::vector<Keypoint> kps;
    // Interior + near-border grid
    for (int y = 0; y < H; y += 23) {
        for (int x = 0; x < W; x += 29) {
            Keypoint kp;
            kp.x = static_cast<float>(x) + 0.4f;
            kp.y = static_cast<float>(y) + 0.6f;
            kp.response = static_cast<float>((x + y) % 100);
            kps.push_back(kp);
        }
    }

    // Exact boundary edge cases around patch_radius = 15
    const std::vector<std::pair<float, float>> edge_coords = {
        {0.0f, 0.0f},
        {14.0f, 14.0f},
        {14.4f, 14.4f},
        {14.6f, 14.6f},
        {15.0f, 15.0f},
        {static_cast<float>(W - 16), static_cast<float>(H - 16)},
        {static_cast<float>(W - 15), static_cast<float>(H - 15)},
        {static_cast<float>(W - 1), static_cast<float>(H - 1)},
        {-5.0f, 100.0f},
        {100.0f, static_cast<float>(H + 10)},
        {std::numeric_limits<float>::quiet_NaN(), 100.0f},
        {100.0f, std::numeric_limits<float>::quiet_NaN()},
        {std::numeric_limits<float>::infinity(), 100.0f},
        {100.0f, -std::numeric_limits<float>::infinity()}
    };
    for (const auto& [x, y] : edge_coords) {
        Keypoint kp;
        kp.x = x;
        kp.y = y;
        kp.response = 42.0f;
        kps.push_back(kp);
    }

    Stage3Input input(img, kps, "synthetic_border_nan");
    BriefConfig cfg; // Default: 256 bits, patch_radius=15, use_keypoint_angle=false, Reject

    const Stage3Output v0 = V0__description_BRIEF(input, cfg);
    double transfer_ms = 0.0;
    const Stage3Output v1 = V1_description_BRIEF(input, cfg, &transfer_ms);

    assertBitExact(v0, v1, "SyntheticBorderAndNonFinite");
    require(v1.skipped_border_keypoints > 0, "Expected some border/NaN keypoints to be skipped");
    require(!v1.descriptors.empty(), "Expected valid interior descriptors");
    require(transfer_ms >= 0.0, "Expected non-negative transfer_ms");

    std::cout << "[PASS] testSyntheticBorderAndNonFinite ("
              << v1.descriptors.size() << " valid, "
              << v1.skipped_border_keypoints << " skipped, 100% bit-exact)\n";
}

void testSteeredBriefAngles() {
    const int W = 320;
    const int H = 240;
    GrayImage img = makeSyntheticTexturedImage(W, H);

    std::vector<Keypoint> kps;
    const std::vector<float> angles = {
        0.0f, 1e-7f, -1e-7f, 0.25f, -0.75f, 1.5707963f, 3.1415926f, -2.3561945f
    };

    for (std::size_t i = 0; i < angles.size(); ++i) {
        for (int y = 10; y < H; y += 35) {
            for (int x = 10; x < W; x += 41) {
                Keypoint kp;
                kp.x = static_cast<float>(x);
                kp.y = static_cast<float>(y);
                kp.angle = angles[i];
                kp.response = 10.0f;
                kps.push_back(kp);
            }
        }
    }

    Stage3Input input(img, kps, "steered_angles");
    BriefConfig cfg;
    cfg.use_keypoint_angle = true;

    const Stage3Output v0 = V0__description_BRIEF(input, cfg);
    double transfer_ms = 0.0;
    const Stage3Output v1 = V1_description_BRIEF(input, cfg, &transfer_ms);

    assertBitExact(v0, v1, "SteeredBriefAngles");
    require(!v1.descriptors.empty(), "Expected valid rotated descriptors");

    std::cout << "[PASS] testSteeredBriefAngles ("
              << v1.descriptors.size() << " valid, "
              << v1.skipped_border_keypoints << " skipped, 100% bit-exact)\n";
}

void testEmptyAndDegenerateCases() {
    BriefConfig cfg;

    // 1. Empty image + empty keypoints
    {
        Stage3Input empty_in;
        const Stage3Output v0 = V0__description_BRIEF(empty_in, cfg);
        const Stage3Output v1 = V1_description_BRIEF(empty_in, cfg);
        assertBitExact(v0, v1, "EmptyAll");
    }

    // 2. Valid image + empty keypoints
    {
        Stage3Input empty_kps(makeSyntheticTexturedImage(64, 64), {}, "empty_kps");
        const Stage3Output v0 = V0__description_BRIEF(empty_kps, cfg);
        const Stage3Output v1 = V1_description_BRIEF(empty_kps, cfg);
        assertBitExact(v0, v1, "EmptyKeypoints");
    }

    // 3. Tiny image where all keypoints are rejected by patch_radius = 15
    {
        std::vector<Keypoint> kps(5);
        for (int i = 0; i < 5; ++i) {
            kps[i].x = static_cast<float>(i * 3);
            kps[i].y = static_cast<float>(i * 3);
        }
        Stage3Input tiny_in(makeSyntheticTexturedImage(20, 20), kps, "all_rejected");
        const Stage3Output v0 = V0__description_BRIEF(tiny_in, cfg);
        const Stage3Output v1 = V1_description_BRIEF(tiny_in, cfg);
        assertBitExact(v0, v1, "AllRejected");
        require(v1.descriptors.empty() && v1.skipped_border_keypoints == 5,
                "Expected all 5 keypoints to be skipped on 20x20 image");
    }

    std::cout << "[PASS] testEmptyAndDegenerateCases\n";
}

struct ResolutionBenchSpec {
    std::string name;
    std::string suffix;
};

void runRealDatasetVerificationAndBenchmark() {
    const std::vector<ResolutionBenchSpec> resolutions = {
        { "small",  "1280x720" },
        { "medium", "1920x1080" },
        { "large",  "3840x2160" }
    };

    fs::path dataset_root;
    if (fs::exists("datasets/processed/small/standard")) {
        dataset_root = fs::path("datasets/processed");
    } else if (fs::exists("data/processed/small/standard")) {
        dataset_root = fs::path("data/processed");
    } else {
        std::cout << "[SKIP] Neither datasets/processed/ nor data/processed/ found; skipping real-image benchmark.\n";
        return;
    }

    const BriefConfig brief_cfg;
    const FASTConfig fast_cfg; // Default max_keypoints = 5000
    constexpr int kTimedRuns = 5;

    std::cout << "\n========================================================================\n";
    std::cout << " Stage 3 V1 (Basic CUDA) vs V0 (CPU) — Real Dataset Verification & Bench\n";
    std::cout << " GPU: " << getActiveGpuDeviceName() << "\n";
    std::cout << " Dataset: " << dataset_root.string() << "\n";
    std::cout << " Protocol: 1 warmup + " << kTimedRuns << " timed runs per pair (A + B summed)\n";
    std::cout << "========================================================================\n";
    std::cout << std::left
              << std::setw(8) << "Res"
              << std::setw(8) << "Pairs"
              << std::setw(12) << "V0 (ms)"
              << std::setw(14) << "V1 Kern(ms)"
              << std::setw(14) << "V1 Xfer(ms)"
              << std::setw(14) << "V1 Tot(ms)"
              << std::setw(12) << "Spd(Kern)"
              << std::setw(12) << "Spd(Tot)"
              << "\n";
    std::cout << std::string(94, '-') << "\n";

    for (const auto& res : resolutions) {
        double sum_v0_ms = 0.0;
        double sum_v1_kernel_ms = 0.0;
        double sum_v1_xfer_ms = 0.0;
        int pair_count = 0;

        const fs::path std_dir = dataset_root / res.name / "standard";
        if (!fs::exists(std_dir)) {
            continue;
        }

        const std::string left_suffix = "_left_" + res.suffix + ".jpg";
        std::vector<fs::path> left_files;
        for (const auto& entry : fs::directory_iterator(std_dir)) {
            if (!entry.is_regular_file()) {
                continue;
            }
            const std::string fname = entry.path().filename().string();
            if (fname.size() > left_suffix.size() &&
                fname.compare(fname.size() - left_suffix.size(), left_suffix.size(), left_suffix) == 0) {
                left_files.push_back(entry.path());
            }
        }
        std::sort(left_files.begin(), left_files.end());

        for (const auto& left_path : left_files) {
            const std::string left_name = left_path.filename().string();
            const std::string pair_prefix = left_name.substr(0, left_name.size() - left_suffix.size());
            const fs::path right_path = std_dir / (pair_prefix + "_right_" + res.suffix + ".jpg");

            if (!fs::exists(right_path)) {
                continue;
            }

            // Prepare Stage 1 + Stage 2 inputs once per pair
            ColorImage img_a, img_b;
            require(img_a.load(left_path.string()), "Failed to load " + left_path.string());
            require(img_b.load(right_path.string()), "Failed to load " + right_path.string());

            V0PreprocessingController prep_ctrl;
            const Stage1Output s1_a = prep_ctrl.V0_grayscaleThenBlur(Stage1Input(img_a, "A"));
            const Stage1Output s1_b = prep_ctrl.V0_grayscaleThenBlur(Stage1Input(img_b, "B"));

            V0FASTController fast_ctrl(fast_cfg);
            const Stage2Output s2_a = fast_ctrl.V0_keypoint_detection_FAST(Stage2Input(s1_a));
            const Stage2Output s2_b = fast_ctrl.V0_keypoint_detection_FAST(Stage2Input(s1_b));

            const Stage3Input s3_a(s2_a);
            const Stage3Input s3_b(s2_b);

            // Bit-exactness verification + CUDA warmup
            const Stage3Output v0_ref_a = V0__description_BRIEF(s3_a, brief_cfg);
            const Stage3Output v0_ref_b = V0__description_BRIEF(s3_b, brief_cfg);
            const Stage3Output v1_warm_a = V1_description_BRIEF(s3_a, brief_cfg);
            const Stage3Output v1_warm_b = V1_description_BRIEF(s3_b, brief_cfg);

            assertBitExact(v0_ref_a, v1_warm_a, res.name + "/" + pair_prefix + "/left");
            assertBitExact(v0_ref_b, v1_warm_b, res.name + "/" + pair_prefix + "/right");

            // Timed benchmark runs (A + B per pair)
            double pair_v0_acc = 0.0;
            double pair_v1_kern_acc = 0.0;
            double pair_v1_xfer_acc = 0.0;

            for (int r = 0; r < kTimedRuns; ++r) {
                const Stage3Output v0_a = V0__description_BRIEF(s3_a, brief_cfg);
                const Stage3Output v0_b = V0__description_BRIEF(s3_b, brief_cfg);
                pair_v0_acc += v0_a.timing.brief_algorithm_time_ms + v0_b.timing.brief_algorithm_time_ms;

                double xfer = 0.0;
                const Stage3Output v1_a = V1_description_BRIEF(s3_a, brief_cfg, &xfer);
                const Stage3Output v1_b = V1_description_BRIEF(s3_b, brief_cfg, &xfer);
                pair_v1_kern_acc += v1_a.timing.descriptor_ms + v1_b.timing.descriptor_ms;
                pair_v1_xfer_acc += xfer;
            }

            sum_v0_ms += pair_v0_acc / static_cast<double>(kTimedRuns);
            sum_v1_kernel_ms += pair_v1_kern_acc / static_cast<double>(kTimedRuns);
            sum_v1_xfer_ms += pair_v1_xfer_acc / static_cast<double>(kTimedRuns);
            ++pair_count;
        }

        if (pair_count > 0) {
            const double avg_v0 = sum_v0_ms / pair_count;
            const double avg_kern = sum_v1_kernel_ms / pair_count;
            const double avg_xfer = sum_v1_xfer_ms / pair_count;
            const double avg_tot = avg_kern + avg_xfer;
            const double spd_kern = avg_v0 / avg_kern;
            const double spd_tot = avg_v0 / avg_tot;

            std::cout << std::left << std::fixed << std::setprecision(2)
                      << std::setw(8) << res.name
                      << std::setw(8) << pair_count
                      << std::setw(12) << avg_v0
                      << std::setw(14) << avg_kern
                      << std::setw(14) << avg_xfer
                      << std::setw(14) << avg_tot
                      << std::setw(12) << (std::to_string(spd_kern).substr(0, 6) + "x")
                      << std::setw(12) << (std::to_string(spd_tot).substr(0, 5) + "x")
                      << "\n";
        }
    }
    std::cout << "========================================================================\n";
    std::cout << "[PASS] Real dataset 100% bit-for-bit verification passed across all pairs!\n";
}

} // namespace

int main() {
    std::cout << "======================================================\n";
    std::cout << "     Running Stage 3 V1 (Basic CUDA) Test Suite       \n";
    std::cout << "======================================================\n";
    std::cout << "[INFO] Active GPU: " << getActiveGpuDeviceName() << "\n";

    try {
        require(cudaIsAvailable(), "CUDA GPU is required to run test_v1_stage3");
        testSyntheticBorderAndNonFinite();
        testSteeredBriefAngles();
        testEmptyAndDegenerateCases();
        runRealDatasetVerificationAndBenchmark();
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }

    std::cout << "ALL STAGE 3 V1 CUDA TESTS PASSED!\n";
    return 0;
}
