/**
 * @file test_v1_stage5.cpp
 * @brief Unit tests and multi-resolution benchmark for Stage 5 V1 (Basic CUDA) vs V0 (CPU).
 * @authors Lê Đức Thành (23120165)
 * @date 2026-11-30
 */

#include "V0-homography.hpp"
#include "V1-homography.hpp"
#include "V0-mactching.hpp"
#include "V0-BRIEF.hpp"
#include "V0-FAST.hpp"
#include "V0-preprocessing.hpp"
#include "cuda_device_types.hpp"

#include <algorithm>
#include <array>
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

double computeMace(
    const HomographyMatrix& h1,
    const HomographyMatrix& h2,
    int width,
    int height
) {
    std::array<Point2D, 4> corners = {
        Point2D{0.0f, 0.0f},
        Point2D{static_cast<float>(width), 0.0f},
        Point2D{static_cast<float>(width), static_cast<float>(height)},
        Point2D{0.0f, static_cast<float>(height)}
    };

    double sum_err = 0.0;
    for (std::size_t i = 0; i < corners.size(); ++i) {
        Point2D p1 = h1.project(corners[i]);
        Point2D p2 = h2.project(corners[i]);
        double dx = static_cast<double>(p1.x - p2.x);
        double dy = static_cast<double>(p1.y - p2.y);
        sum_err += std::sqrt(dx * dx + dy * dy);
    }
    return sum_err / static_cast<double>(corners.size());
}

void assertStage5Parity(
    const Stage5Output& v0,
    const Stage5Output& v1,
    int width,
    int height,
    const std::string& context
) {
    if (v0.inlier_count != v1.inlier_count) {
        std::ostringstream oss;
        oss << "[" << context << "] inlier_count mismatch: V0="
            << v0.inlier_count << " vs V1=" << v1.inlier_count;
        throw std::runtime_error(oss.str());
    }
    if (v0.inlier_indices != v1.inlier_indices) {
        std::ostringstream oss;
        oss << "[" << context << "] inlier_indices mismatch (V0 size="
            << v0.inlier_indices.size() << ", V1 size=" << v1.inlier_indices.size() << ")";
        throw std::runtime_error(oss.str());
    }
    if (std::abs(v0.avg_inlier_error - v1.avg_inlier_error) > 1e-6) {
        std::ostringstream oss;
        oss << "[" << context << "] avg_inlier_error mismatch: V0="
            << v0.avg_inlier_error << " vs V1=" << v1.avg_inlier_error;
        throw std::runtime_error(oss.str());
    }
    double mace = computeMace(v1.homography, v0.homography, width, height);
    if (mace >= 0.01) {
        std::ostringstream oss;
        oss << "[" << context << "] MACE exceeded threshold: " << mace << " px (>= 0.01 px)";
        throw std::runtime_error(oss.str());
    }
}

HomographyMatrix makeKnownHomography() {
    HomographyMatrix H;
    H.data = {
        1.02, -0.04, 145.0,
        0.03,  0.98, -22.0,
        1.5e-5, -1.0e-5, 1.0
    };
    return H;
}

void testCleanSyntheticHomography() {
    HomographyMatrix H_true = makeKnownHomography();
    std::vector<PointCorrespondence> corrs;
    for (int y = 40; y <= 640; y += 60) {
        for (int x = 60; x <= 1160; x += 200) {
            Point2D pb{static_cast<float>(x), static_cast<float>(y)};
            Point2D pa = H_true.project(pb);
            corrs.emplace_back(pa, pb);
        }
    }

    Stage5Input input(corrs, "syn_a", "syn_b", 1280, 720, 1280, 720);
    HomographyConfig cfg;
    cfg.max_iterations = 1000;
    cfg.inlier_threshold = 3.0;
    cfg.seed = 42;

    Stage5Output v0 = V0__homography_RANSAC(input, cfg);
    double transfer_ms = 0.0;
    Stage5Output v1 = V1_estimate_homography(input, cfg, &transfer_ms);

    assertStage5Parity(v0, v1, 1280, 720, "CleanSynthetic");
    require(v1.inlier_count == static_cast<int>(corrs.size()),
            "Expected 100% inliers on clean synthetic homography");
    require(transfer_ms >= 0.0, "Expected non-negative transfer_ms");

    double mace = computeMace(v1.homography, v0.homography, 1280, 720);
    std::cout << "[PASS] testCleanSyntheticHomography (" << v1.inlier_count << "/"
              << corrs.size() << " inliers, MACE=" << std::scientific << std::setprecision(3)
              << mace << " px)\n" << std::fixed;
}

void testFiftyPercentOutliers() {
    HomographyMatrix H_true = makeKnownHomography();
    std::vector<PointCorrespondence> corrs;

    // 100 clean inliers
    for (int i = 0; i < 100; ++i) {
        float x = 50.0f + static_cast<float>((i * 113) % 1100);
        float y = 40.0f + static_cast<float>((i * 71) % 620);
        Point2D pb{x, y};
        Point2D pa = H_true.project(pb);
        corrs.emplace_back(pa, pb);
    }

    // 100 deterministic gross outliers
    uint32_t rng = 1337u;
    auto nextFloat = [&rng](float max_val) -> float {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>(rng % 10000u) / 10000.0f * max_val;
    };
    for (int i = 0; i < 100; ++i) {
        Point2D pb{nextFloat(1280.0f), nextFloat(720.0f)};
        Point2D pa{nextFloat(1280.0f), nextFloat(720.0f)};
        corrs.emplace_back(pa, pb);
    }

    Stage5Input input(corrs, "out_a", "out_b", 1280, 720, 1280, 720);
    HomographyConfig cfg;
    cfg.max_iterations = 1000;
    cfg.inlier_threshold = 3.0;
    cfg.seed = 42;

    Stage5Output v0 = V0__homography_RANSAC(input, cfg);
    double transfer_ms = 0.0;
    Stage5Output v1 = V1_estimate_homography(input, cfg, &transfer_ms);

    assertStage5Parity(v0, v1, 1280, 720, "FiftyPercentOutliers");
    require(v1.inlier_count >= 100, "Expected all 100 planted inliers to be recovered");

    double mace = computeMace(v1.homography, v0.homography, 1280, 720);
    std::cout << "[PASS] testFiftyPercentOutliers (" << v1.inlier_count << "/"
              << corrs.size() << " inliers, MACE=" << std::scientific << std::setprecision(3)
              << mace << " px)\n" << std::fixed;
}

void testDegenerateAndInvalidInputs() {
    HomographyConfig cfg;
    cfg.max_iterations = 1000;
    cfg.inlier_threshold = 3.0;
    cfg.seed = 42;

    // 1. All collinear points (y = 2x + 5)
    {
        std::vector<PointCorrespondence> corrs;
        for (int i = 0; i < 10; ++i) {
            float x = 10.0f + static_cast<float>(i) * 20.0f;
            float y = 2.0f * x + 5.0f;
            corrs.emplace_back(Point2D{x + 50.0f, y + 10.0f}, Point2D{x, y});
        }
        Stage5Input input(corrs);
        Stage5Output v0 = V0__homography_RANSAC(input, cfg);
        Stage5Output v1 = V1_estimate_homography(input, cfg);
        require(v0.inlier_count == 0 && v1.inlier_count == 0,
                "Expected 0 inliers for all-collinear points");
    }

    // 2. Coincident points
    {
        std::vector<PointCorrespondence> corrs(10, PointCorrespondence{Point2D{100.0f, 100.0f}, Point2D{50.0f, 50.0f}});
        Stage5Input input(corrs);
        Stage5Output v0 = V0__homography_RANSAC(input, cfg);
        Stage5Output v1 = V1_estimate_homography(input, cfg);
        require(v0.inlier_count == 0 && v1.inlier_count == 0,
                "Expected 0 inliers for coincident points");
    }

    // 3. Too few points (< 4)
    {
        std::vector<PointCorrespondence> corrs(3, PointCorrespondence{Point2D{10.0f, 20.0f}, Point2D{30.0f, 40.0f}});
        Stage5Input input(corrs);
        Stage5Output v0 = V0__homography_RANSAC(input, cfg);
        Stage5Output v1 = V1_estimate_homography(input, cfg);
        require(v0.inlier_count == 0 && v1.inlier_count == 0,
                "Expected 0 inliers for < 4 correspondences");
    }

    // 4. NaN / Inf coordinates
    {
        std::vector<PointCorrespondence> corrs = {
            {Point2D{0.0f, 0.0f}, Point2D{0.0f, 0.0f}},
            {Point2D{100.0f, 0.0f}, Point2D{100.0f, 0.0f}},
            {Point2D{100.0f, 100.0f}, Point2D{100.0f, 100.0f}},
            {Point2D{std::numeric_limits<float>::quiet_NaN(), 100.0f}, Point2D{0.0f, 100.0f}}
        };
        Stage5Input input(corrs);
        Stage5Output v0 = V0__homography_RANSAC(input, cfg);
        Stage5Output v1 = V1_estimate_homography(input, cfg);
        require(v0.inlier_count == 0 && v1.inlier_count == 0,
                "Expected 0 inliers for NaN coordinates");
    }

    std::cout << "[PASS] testDegenerateAndInvalidInputs\n";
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

    const FASTConfig fast_cfg;
    const BriefConfig brief_cfg;
    const MatchingConfig match_cfg;
    constexpr int kTimedRuns = 5;

    std::cout << "\n========================================================================================================\n";
    std::cout << " Stage 5 V1 (Basic CUDA) vs V0 (CPU) — Real Dataset Verification & Bench\n";
    std::cout << " GPU: " << getActiveGpuDeviceName() << "\n";
    std::cout << " Dataset: " << dataset_root.string() << " | Protocol: 1 warmup + " << kTimedRuns << " timed runs\n";
    std::cout << "========================================================================================================\n";
    std::cout << std::left
              << std::setw(8)  << "Res"
              << std::setw(6)  << "Pairs"
              << std::setw(7)  << "AvgM"
              << std::setw(9)  << "V0(ms)"
              << std::setw(10) << "V1 DLT"
              << std::setw(10) << "V1 Eval"
              << std::setw(10) << "V1 Kern"
              << std::setw(10) << "V1 Xfer"
              << std::setw(10) << "V1 Tot"
              << std::setw(10) << "Spd(Kern)"
              << std::setw(10) << "Spd(Tot)"
              << std::setw(12) << "MaxMACE"
              << "\n";
    std::cout << std::string(112, '-') << "\n";

    for (const auto& res : resolutions) {
        double sum_v0_ms = 0.0;
        double sum_v1_dlt_ms = 0.0;
        double sum_v1_eval_ms = 0.0;
        double sum_v1_xfer_ms = 0.0;
        double sum_matches = 0.0;
        double max_mace_px = 0.0;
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
            std::string fname = entry.path().filename().string();
            if (fname.size() > left_suffix.size() &&
                fname.compare(fname.size() - left_suffix.size(), left_suffix.size(), left_suffix) == 0) {
                left_files.push_back(entry.path());
            }
        }
        std::sort(left_files.begin(), left_files.end());

        for (const auto& left_path : left_files) {
            std::string left_name = left_path.filename().string();
            std::string pair_prefix = left_name.substr(0, left_name.size() - left_suffix.size());
            fs::path right_path = std_dir / (pair_prefix + "_right_" + res.suffix + ".jpg");
            if (!fs::exists(right_path)) {
                continue;
            }

            // Run V0 Stages 1–4 once to produce Stage5Input
            ColorImage img_a, img_b;
            require(img_a.load(left_path.string()), "Failed to load " + left_path.string());
            require(img_b.load(right_path.string()), "Failed to load " + right_path.string());

            V0PreprocessingController prep_ctrl;
            Stage1Output s1_a = prep_ctrl.V0_grayscaleThenBlur(Stage1Input(img_a, "A"));
            Stage1Output s1_b = prep_ctrl.V0_grayscaleThenBlur(Stage1Input(img_b, "B"));

            V0FASTController fast_ctrl(fast_cfg);
            Stage2Output s2_a = fast_ctrl.V0_keypoint_detection_FAST(Stage2Input(s1_a));
            Stage2Output s2_b = fast_ctrl.V0_keypoint_detection_FAST(Stage2Input(s1_b));

            V0BriefController brief_ctrl(brief_cfg);
            Stage3Output s3_a = brief_ctrl.V0_description_BRIEF(Stage3Input(s2_a));
            Stage3Output s3_b = brief_ctrl.V0_description_BRIEF(Stage3Input(s2_b));

            V0BruteMatchingController match_ctrl(match_cfg);
            Stage4Input s4_in(s3_a, s3_b);
            Stage4Output s4_out = match_ctrl.V0_match(s4_in);

            Stage5Input s5_in(s4_in, s4_out);
            s5_in.width_a = img_a.width;
            s5_in.height_a = img_a.height;
            s5_in.width_b = img_b.width;
            s5_in.height_b = img_b.height;

            HomographyConfig homo_cfg;
            homo_cfg.max_iterations = 1000;
            homo_cfg.seed = 42;
            homo_cfg.inlier_threshold = 3.0 * std::max(1.0, static_cast<double>(img_a.width) / 1280.0);

            // Parity check + CUDA warmup
            Stage5Output v0_ref = V0__homography_RANSAC(s5_in, homo_cfg);
            Stage5Output v1_warm = V1_estimate_homography(s5_in, homo_cfg);
            assertStage5Parity(v0_ref, v1_warm, img_b.width, img_b.height, res.name + "/" + pair_prefix);

            double mace = computeMace(v1_warm.homography, v0_ref.homography, img_b.width, img_b.height);
            max_mace_px = std::max(max_mace_px, mace);
            sum_matches += static_cast<double>(s5_in.correspondences.size());

            // Timed benchmark runs
            double pair_v0_acc = 0.0;
            double pair_v1_dlt_acc = 0.0;
            double pair_v1_eval_acc = 0.0;
            double pair_v1_xfer_acc = 0.0;

            for (int r = 0; r < kTimedRuns; ++r) {
                Stage5Output v0_run = V0__homography_RANSAC(s5_in, homo_cfg);
                pair_v0_acc += v0_run.timing.total_ms;

                double xfer = 0.0;
                Stage5Output v1_run = V1_estimate_homography(s5_in, homo_cfg, &xfer);
                pair_v1_dlt_acc += v1_run.timing.dlt_solve_ms;
                pair_v1_eval_acc += v1_run.timing.evaluation_ms;
                pair_v1_xfer_acc += xfer;
            }

            sum_v0_ms += pair_v0_acc / static_cast<double>(kTimedRuns);
            sum_v1_dlt_ms += pair_v1_dlt_acc / static_cast<double>(kTimedRuns);
            sum_v1_eval_ms += pair_v1_eval_acc / static_cast<double>(kTimedRuns);
            sum_v1_xfer_ms += pair_v1_xfer_acc / static_cast<double>(kTimedRuns);
            ++pair_count;
        }

        if (pair_count > 0) {
            double avg_m = sum_matches / pair_count;
            double avg_v0 = sum_v0_ms / pair_count;
            double avg_dlt = sum_v1_dlt_ms / pair_count;
            double avg_eval = sum_v1_eval_ms / pair_count;
            double avg_kern = avg_dlt + avg_eval;
            double avg_xfer = sum_v1_xfer_ms / pair_count;
            double avg_tot = avg_kern + avg_xfer;
            double spd_kern = avg_v0 / avg_kern;
            double spd_tot = avg_v0 / avg_tot;

            std::cout << std::left << std::fixed << std::setprecision(2)
                      << std::setw(8)  << res.name
                      << std::setw(6)  << pair_count
                      << std::setw(7)  << static_cast<int>(std::round(avg_m))
                      << std::setw(9)  << avg_v0
                      << std::setw(10) << avg_dlt
                      << std::setw(10) << avg_eval
                      << std::setw(10) << avg_kern
                      << std::setw(10) << avg_xfer
                      << std::setw(10) << avg_tot
                      << std::setw(10) << (std::to_string(spd_kern).substr(0, 4) + "x")
                      << std::setw(10) << (std::to_string(spd_tot).substr(0, 4) + "x")
                      << std::scientific << std::setprecision(2) << max_mace_px << std::fixed
                      << "\n";
        }
    }

    std::cout << "========================================================================================================\n";
    std::cout << "[PASS] Real dataset parity check (MACE < 0.01 px & exact inliers) passed across all pairs!\n";
}

} // namespace

int main() {
    std::cout << "======================================================\n";
    std::cout << "     Running Stage 5 V1 (Basic CUDA) Test Suite       \n";
    std::cout << "======================================================\n";
    std::cout << "[INFO] Active GPU: " << getActiveGpuDeviceName() << "\n";

    try {
        require(cudaIsAvailable(), "CUDA GPU is required to run test_v1_stage5");
        testCleanSyntheticHomography();
        testFiftyPercentOutliers();
        testDegenerateAndInvalidInputs();
        runRealDatasetVerificationAndBenchmark();
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }

    std::cout << "ALL STAGE 5 V1 CUDA TESTS PASSED!\n";
    return 0;
}
