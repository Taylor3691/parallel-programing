/**
 * @file test_v3_stage3.cpp
 * @brief Isolated unit tests and GPU-resident V2 vs V3 microbenchmark for Stage 3 V3 (BRIEF-256).
 * @authors Lê Đức Thành (23120165)
 * @date 2026-12-03
 */

#include "V0-BRIEF.hpp"
#include "V1-BRIEF.hpp"
#include "V3-stage-tests.hpp"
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

void assertBitExact(const Stage3Output& ref, const Stage3Output& v3, const std::string& context) {
    if (ref.skipped_border_keypoints != v3.skipped_border_keypoints) {
        std::ostringstream oss;
        oss << "[" << context << "] skipped_border_keypoints mismatch: ref="
            << ref.skipped_border_keypoints << " vs V3=" << v3.skipped_border_keypoints;
        throw std::runtime_error(oss.str());
    }
    if (ref.descriptors.size() != v3.descriptors.size()) {
        std::ostringstream oss;
        oss << "[" << context << "] descriptors.size() mismatch: ref="
            << ref.descriptors.size() << " vs V3=" << v3.descriptors.size();
        throw std::runtime_error(oss.str());
    }

    for (std::size_t i = 0; i < ref.descriptors.size(); ++i) {
        const DescribedKeypoint& a = ref.descriptors[i];
        const DescribedKeypoint& b = v3.descriptors[i];
        if (a.keypoint.x != b.keypoint.x ||
            a.keypoint.y != b.keypoint.y ||
            a.keypoint.response != b.keypoint.response) {
            std::ostringstream oss;
            oss << "[" << context << "] keypoint order/field mismatch at index " << i;
            throw std::runtime_error(oss.str());
        }
        for (std::size_t w = 0; w < BriefDescriptor::kWordCount; ++w) {
            if (a.descriptor.words[w] != b.descriptor.words[w]) {
                std::ostringstream oss;
                oss << "[" << context << "] descriptor bit mismatch at keypoint " << i
                    << " word " << w << ": ref=0x" << std::hex << a.descriptor.words[w]
                    << " vs V3=0x" << b.descriptor.words[w];
                throw std::runtime_error(oss.str());
            }
        }
    }
}

GrayImage makeSyntheticTexturedImage(int width, int height) {
    GrayImage img(width, height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int v = (x * 37 + y * 53 + (x ^ y) * 19 + ((x * y) % 97)) & 0xFF;
            img.at(x, y) = static_cast<std::uint8_t>(v);
        }
    }
    return img;
}

void testSyntheticBorderAndNonFinite() {
    int W = 640;
    int H = 480;
    GrayImage img = makeSyntheticTexturedImage(W, H);

    std::vector<Keypoint> kps;
    for (int y = 0; y < H; y += 23) {
        for (int x = 0; x < W; x += 29) {
            Keypoint kp;
            kp.x = static_cast<float>(x) + 0.4f;
            kp.y = static_cast<float>(y) + 0.6f;
            kp.response = static_cast<float>((x + y) % 100);
            kps.push_back(kp);
        }
    }

    // Add >256 boundary & NaN/Inf keypoints to stress multi-chunk compaction
    std::vector<std::pair<float, float>> edge_coords = {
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
    for (std::size_t i = 0; i < edge_coords.size(); ++i) {
        Keypoint kp;
        kp.x = edge_coords[i].first;
        kp.y = edge_coords[i].second;
        kp.response = 42.0f;
        kps.push_back(kp);
    }

    Stage3Input input(img, kps, "synthetic_v3");
    BriefConfig cfg; // 256 bits, patch_radius=15, use_keypoint_angle=false, Reject

    Stage3Output v0 = V0__description_BRIEF(input, cfg);
    Stage3Output v1 = V1_description_BRIEF(input, cfg);
    Stage3Output v3 = V3_test_stage3_standalone(input, cfg);

    assertBitExact(v0, v3, "SyntheticBorderAndNonFinite vs V0");
    assertBitExact(v1, v3, "SyntheticBorderAndNonFinite vs V1");
    require(v3.skipped_border_keypoints > 0, "Expected border/NaN keypoints to be skipped");
    require(!v3.descriptors.empty(), "Expected valid interior descriptors");

    std::cout << "[PASS] testSyntheticBorderAndNonFinite ("
              << v3.descriptors.size() << " valid, "
              << v3.skipped_border_keypoints << " skipped, 100% bit-exact vs V0 & V1)\n";
}

void testEmptyAndDegenerateCases() {
    BriefConfig cfg;

    // 1. Empty image + empty keypoints
    {
        Stage3Input empty_in;
        Stage3Output v0 = V0__description_BRIEF(empty_in, cfg);
        Stage3Output v3 = V3_test_stage3_standalone(empty_in, cfg);
        assertBitExact(v0, v3, "EmptyAll");
    }

    // 2. Valid image + empty keypoints (0)
    {
        Stage3Input empty_kps(makeSyntheticTexturedImage(64, 64), {}, "empty_kps");
        Stage3Output v0 = V0__description_BRIEF(empty_kps, cfg);
        Stage3Output v3 = V3_test_stage3_standalone(empty_kps, cfg);
        assertBitExact(v0, v3, "EmptyKeypoints");
    }

    // 3. Tiny image where all keypoints are rejected
    {
        std::vector<Keypoint> kps(5);
        for (int i = 0; i < 5; ++i) {
            kps[static_cast<std::size_t>(i)].x = static_cast<float>(i * 3);
            kps[static_cast<std::size_t>(i)].y = static_cast<float>(i * 3);
        }
        Stage3Input tiny_in(makeSyntheticTexturedImage(20, 20), kps, "all_rejected");
        Stage3Output v0 = V0__description_BRIEF(tiny_in, cfg);
        Stage3Output v3 = V3_test_stage3_standalone(tiny_in, cfg);
        assertBitExact(v0, v3, "AllRejected");
        require(v3.descriptors.empty() && v3.skipped_border_keypoints == 5,
                "Expected all 5 keypoints to be skipped on 20x20 image");
    }

    std::cout << "[PASS] testEmptyAndDegenerateCases\n";
}

struct ResolutionBenchSpec {
    std::string name;
    std::string suffix;
};

void runRealDatasetVerificationAndBenchmark() {
    std::vector<ResolutionBenchSpec> resolutions = {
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

    BriefConfig brief_cfg;
    FASTConfig fast_cfg;
    constexpr int kTimedRuns = 5;

    std::cout << "\n========================================================================\n";
    std::cout << " Stage 3 V3 vs V2 (GPU-Resident 2-Stream) — Real Dataset Parity & Bench\n";
    std::cout << " GPU: " << getActiveGpuDeviceName() << "\n";
    std::cout << " Dataset: " << dataset_root.string()
              << " | Protocol: 1 warmup + " << kTimedRuns << " timed runs per pair\n";
    std::cout << "========================================================================\n";
    std::cout << std::left
              << std::setw(8)  << "Res"
              << std::setw(8)  << "Pairs"
              << std::setw(14) << "AvgKps(A+B)"
              << std::setw(14) << "V2 GPU(ms)"
              << std::setw(14) << "V3 GPU(ms)"
              << std::setw(12) << "Speedup"
              << "\n";
    std::cout << std::string(70, '-') << "\n";

    for (std::size_t ri = 0; ri < resolutions.size(); ++ri) {
        const ResolutionBenchSpec& res = resolutions[ri];
        double sum_v2_ms = 0.0;
        double sum_v3_ms = 0.0;
        double sum_kps = 0.0;
        int pair_count = 0;

        fs::path std_dir = dataset_root / res.name / "standard";
        if (!fs::exists(std_dir)) {
            continue;
        }

        std::string left_suffix = "_left_" + res.suffix + ".jpg";
        std::vector<fs::path> left_files;
        for (const auto& entry : fs::directory_iterator(std_dir)) {
            if (!entry.is_regular_file()) {
                continue;
            }
            std::string fname = entry.path().filename().string();
            if (fname.size() > left_suffix.size() &&
                fname.compare(fname.size() - left_suffix.size(), left_suffix.size(), left_suffix) == 0) {
                left_files.push_back(entry.path());
            }
        }
        std::sort(left_files.begin(), left_files.end());

        for (std::size_t fi = 0; fi < left_files.size(); ++fi) {
            const fs::path& left_path = left_files[fi];
            std::string left_name = left_path.filename().string();
            std::string pair_prefix = left_name.substr(0, left_name.size() - left_suffix.size());
            fs::path right_path = std_dir / (pair_prefix + "_right_" + res.suffix + ".jpg");
            if (!fs::exists(right_path)) {
                continue;
            }

            ColorImage img_a, img_b;
            require(img_a.load(left_path.string()), "Failed to load " + left_path.string());
            require(img_b.load(right_path.string()), "Failed to load " + right_path.string());

            V0PreprocessingController prep_ctrl;
            Stage1Output s1_a = prep_ctrl.V0_grayscaleThenBlur(Stage1Input(img_a, "A"));
            Stage1Output s1_b = prep_ctrl.V0_grayscaleThenBlur(Stage1Input(img_b, "B"));

            V0FASTController fast_ctrl(fast_cfg);
            Stage2Output s2_a = fast_ctrl.V0_keypoint_detection_FAST(Stage2Input(s1_a));
            Stage2Output s2_b = fast_ctrl.V0_keypoint_detection_FAST(Stage2Input(s1_b));

            Stage3Input s3_a(s2_a);
            Stage3Input s3_b(s2_b);

            // Bit-exactness verification vs V0 and V1
            Stage3Output v0_a = V0__description_BRIEF(s3_a, brief_cfg);
            Stage3Output v0_b = V0__description_BRIEF(s3_b, brief_cfg);
            Stage3Output v1_a = V1_description_BRIEF(s3_a, brief_cfg);
            Stage3Output v1_b = V1_description_BRIEF(s3_b, brief_cfg);
            Stage3Output v3_a = V3_test_stage3_standalone(s3_a, brief_cfg);
            Stage3Output v3_b = V3_test_stage3_standalone(s3_b, brief_cfg);

            assertBitExact(v0_a, v3_a, res.name + "/" + pair_prefix + "/left vs V0");
            assertBitExact(v0_b, v3_b, res.name + "/" + pair_prefix + "/right vs V0");
            assertBitExact(v1_a, v3_a, res.name + "/" + pair_prefix + "/left vs V1");
            assertBitExact(v1_b, v3_b, res.name + "/" + pair_prefix + "/right vs V1");

            double v2_ms = 0.0;
            double v3_ms = 0.0;
            V3_benchmark_stage3_pair_v2_vs_v3(s3_a, s3_b, brief_cfg, kTimedRuns, v2_ms, v3_ms);

            sum_v2_ms += v2_ms;
            sum_v3_ms += v3_ms;
            sum_kps += static_cast<double>(s3_a.keypoints.size() + s3_b.keypoints.size());
            ++pair_count;
        }

        if (pair_count > 0) {
            double avg_v2 = sum_v2_ms / pair_count;
            double avg_v3 = sum_v3_ms / pair_count;
            double avg_kps = sum_kps / pair_count;
            double spd = (avg_v3 > 0.0) ? (avg_v2 / avg_v3) : 0.0;

            std::cout << std::left << std::fixed << std::setprecision(3)
                      << std::setw(8)  << res.name
                      << std::setw(8)  << pair_count
                      << std::setw(14) << static_cast<int>(std::round(avg_kps))
                      << std::setw(14) << avg_v2
                      << std::setw(14) << avg_v3
                      << std::setprecision(2) << spd << "x"
                      << "\n";
        }
    }

    std::cout << "========================================================================\n";
    std::cout << "[PASS] Real dataset 100% bit-for-bit verification passed across all pairs!\n";
}

} // namespace

int main() {
    std::cout << "======================================================\n";
    std::cout << "     Running Stage 3 V3 (Optimized CUDA) Tests        \n";
    std::cout << "======================================================\n";
    std::cout << "[INFO] Active GPU: " << getActiveGpuDeviceName() << "\n";

    try {
        require(cudaIsAvailable(), "CUDA GPU is required to run test_v3_stage3");
        testSyntheticBorderAndNonFinite();
        testEmptyAndDegenerateCases();
        runRealDatasetVerificationAndBenchmark();
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }

    std::cout << "ALL STAGE 3 V3 CUDA TESTS PASSED!\n";
    return 0;
}
