/**
 * @file test_v1_stage6.cpp
 * @brief Exactness tests and multi-resolution benchmark for Stage 6 V1 (Basic CUDA) vs V0 (CPU).
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-11-30
 */

#include "V0-BRIEF.hpp"
#include "V0-FAST.hpp"
#include "V0-homography.hpp"
#include "V0-mactching.hpp"
#include "V0-preprocessing.hpp"
#include "V0-warping-blending.hpp"
#include "V1-warping-blending.hpp"
#include "cuda_device_types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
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

/// Local copy of V0 edgeDistances() (file-static in src/6-warping-blending/V0-blending.cpp); the oracle.
std::vector<int> oracleEdgeDistances(const GrayImage& mask) {
    const int w = mask.width, h = mask.height;
    std::vector<int> distance(static_cast<std::size_t>(w) * h, 0);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (mask.data[y][x] == 0) {
                continue;
            }
            const std::size_t i = static_cast<std::size_t>(y) * w + x;
            distance[i] = std::min({x + 1, y + 1, w - x, h - y});
            if (x > 0) {
                distance[i] = std::min(distance[i], distance[i - 1] + 1);
            }
            if (y > 0) {
                distance[i] = std::min(distance[i], distance[i - w] + 1);
            }
        }
    }

    for (int y = h - 1; y >= 0; --y) {
        for (int x = w - 1; x >= 0; --x) {
            const std::size_t i = static_cast<std::size_t>(y) * w + x;
            if (x + 1 < w) {
                distance[i] = std::min(distance[i], distance[i + 1] + 1);
            }
            if (y + 1 < h) {
                distance[i] = std::min(distance[i], distance[i + w] + 1);
            }
        }
    }
    return distance;
}

// =========================================================================
// Comparison helpers
// =========================================================================

struct ImageStats {
    double exact_percent = 100.0;  // % of pixels whose 3 channels are all equal
    double mae = 0.0;
    double psnr = std::numeric_limits<double>::infinity();
    double ssim = 1.0;
};

/// Mean SSIM of the luma channel over non-overlapping 8x8 windows.
double lumaSsim(const ColorImage& a, const ColorImage& b) {
    auto luma = [](const ColorImage& img, int x, int y) {
        return 0.299 * img.data[y][3 * x] + 0.587 * img.data[y][3 * x + 1] + 0.114 * img.data[y][3 * x + 2];
    };
    constexpr double c1 = 6.5025, c2 = 58.5225;  // (0.01*255)^2, (0.03*255)^2
    double sum = 0.0;
    std::size_t windows = 0;
    for (int by = 0; by + 8 <= a.height; by += 8) {
        for (int bx = 0; bx + 8 <= a.width; bx += 8) {
            double ma = 0, mb = 0;
            for (int y = by; y < by + 8; ++y) {
                for (int x = bx; x < bx + 8; ++x) {
                    ma += luma(a, x, y);
                    mb += luma(b, x, y);
                }
            }
            ma /= 64.0;
            mb /= 64.0;
            double va = 0, vb = 0, cov = 0;
            for (int y = by; y < by + 8; ++y) {
                for (int x = bx; x < bx + 8; ++x) {
                    const double da = luma(a, x, y) - ma, db = luma(b, x, y) - mb;
                    va += da * da;
                    vb += db * db;
                    cov += da * db;
                }
            }
            va /= 63.0;
            vb /= 63.0;
            cov /= 63.0;
            sum += ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2));
            ++windows;
        }
    }
    return windows == 0 ? 1.0 : sum / static_cast<double>(windows);
}

ImageStats compareImages(const ColorImage& v0, const ColorImage& v1) {
    require(v0.width == v1.width && v0.height == v1.height, "panorama size mismatch");
    ImageStats s;
    std::size_t exact_pixels = 0;
    double abs_sum = 0.0, sq_sum = 0.0;
    for (int y = 0; y < v0.height; ++y) {
        for (int x = 0; x < v0.width; ++x) {
            bool same = true;
            for (int c = 0; c < 3; ++c) {
                const double d = double(v0.data[y][3 * x + c]) - double(v1.data[y][3 * x + c]);
                abs_sum += std::abs(d);
                sq_sum += d * d;
                same = same && d == 0.0;
            }
            exact_pixels += same ? 1 : 0;
        }
    }
    const double pixels = static_cast<double>(v0.width) * v0.height;
    s.exact_percent = 100.0 * static_cast<double>(exact_pixels) / pixels;
    s.mae = abs_sum / (3.0 * pixels);
    const double mse = sq_sum / (3.0 * pixels);
    s.psnr = mse == 0.0 ? std::numeric_limits<double>::infinity() : 10.0 * std::log10(255.0 * 255.0 / mse);
    s.ssim = lumaSsim(v0, v1);
    return s;
}

/// Field-by-field exact comparison of V0 and V1 outputs (V1 run with keep_intermediates = true).
void assertExact(const Stage6Output& v0, const Stage6Output& v1, const std::string& ctx) {
    require(v0.origin_x == v1.origin_x && v0.origin_y == v1.origin_y, ctx + ": origin mismatch");
    require(v0.translation.data == v1.translation.data, ctx + ": translation mismatch");
    require(v0.warped_a.width == v1.warped_a.width && v0.warped_a.height == v1.warped_a.height,
            ctx + ": canvas size mismatch");
    require(v0.mask_a.data == v1.mask_a.data, ctx + ": mask_a mismatch");
    require(v0.mask_b.data == v1.mask_b.data, ctx + ": mask_b mismatch");
    require(v0.warped_a.data == v1.warped_a.data, ctx + ": warped_a mismatch");
    require(v0.warped_b.data == v1.warped_b.data, ctx + ": warped_b mismatch");
    require(v0.panorama.data == v1.panorama.data, ctx + ": panorama mismatch");
}

// =========================================================================
// Test 1: distance transform exactness
// =========================================================================

void compareDistanceTransform(const GrayImage& mask, const std::string& ctx) {
    const std::vector<int> expected = oracleEdgeDistances(mask);
    const std::vector<int> actual = V1__warping_blending_edge_distances(mask);
    require(expected.size() == actual.size(), ctx + ": DT size mismatch");
    std::size_t diff = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        diff += expected[i] != actual[i] ? 1 : 0;
    }
    require(diff == 0, ctx + ": DT differs from V0 in " + std::to_string(diff) + " pixels");
}

GrayImage randomMask(int w, int h, double density, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    GrayImage m(w, h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            m.data[y][x] = uni(rng) < density ? 255 : 0;
        }
    }
    return m;
}

GrayImage rectanglesMask(int w, int h, std::uint32_t seed) {
    std::mt19937 rng(seed);
    GrayImage m(w, h);
    for (int k = 0; k < 6; ++k) {
        const int x0 = static_cast<int>(rng() % w), y0 = static_cast<int>(rng() % h);
        const int x1 = std::min(w, x0 + 1 + static_cast<int>(rng() % (w / 2 + 1)));
        const int y1 = std::min(h, y0 + 1 + static_cast<int>(rng() % (h / 2 + 1)));
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                m.data[y][x] = 255;
            }
        }
    }
    return m;
}

void testDistanceTransform() {
    compareDistanceTransform(GrayImage(40, 30, 255), "DT all-255");
    compareDistanceTransform(GrayImage(40, 30, 0), "DT all-0");
    compareDistanceTransform(GrayImage(1, 1, 255), "DT 1x1 valid");
    compareDistanceTransform(GrayImage(1, 1, 0), "DT 1x1 invalid");
    compareDistanceTransform(GrayImage(1, 77, 255), "DT 1xN");
    compareDistanceTransform(GrayImage(77, 1, 255), "DT Nx1");
    compareDistanceTransform(randomMask(1, 300, 0.8, 1u), "DT 1xN random");
    compareDistanceTransform(randomMask(300, 1, 0.8, 2u), "DT Nx1 random");
    {
        GrayImage single(33, 21, 0);
        single.data[10][16] = 255;
        compareDistanceTransform(single, "DT single valid pixel");
    }
    compareDistanceTransform(GrayImage(517, 263, 255), "DT 517x263 all-255");

    const double densities[] = {0.05, 0.3, 0.7, 0.95, 0.999};
    std::uint32_t seed = 100u;
    for (double density : densities) {
        compareDistanceTransform(randomMask(517, 263, density, seed++), "DT random 517x263");
        compareDistanceTransform(randomMask(37, 19, density, seed++), "DT random 37x19");
    }
    for (int k = 0; k < 6; ++k) {
        compareDistanceTransform(rectanglesMask(517, 263, 200u + k), "DT rectangles 517x263");
        compareDistanceTransform(rectanglesMask(64, 48, 300u + k), "DT rectangles 64x48");
    }
    std::cout << "[PASS] testDistanceTransform (all cases 100% equal to V0 edgeDistances)\n";
}

// =========================================================================
// Test 2: full stage on synthetic images
// =========================================================================

/// Random RGB image; about 5% of the pixels are pure black (they must still get mask 255).
ColorImage randomImage(int w, int h, std::uint32_t seed) {
    std::mt19937 rng(seed);
    ColorImage img(w, h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool black = rng() % 20 == 0;
            img.setPixel(x, y,
                         black ? 0 : static_cast<std::uint8_t>(rng()),
                         black ? 0 : static_cast<std::uint8_t>(rng()),
                         black ? 0 : static_cast<std::uint8_t>(rng()));
        }
    }
    return img;
}

HomographyMatrix makeH(double a, double b, double c, double d, double e, double f, double g, double h, double i) {
    HomographyMatrix m;
    m.data = {a, b, c, d, e, f, g, h, i};
    return m;
}

void compareFullStage(const ColorImage& a, const ColorImage& b, const HomographyMatrix& h,
                      const std::string& ctx) {
    const WarpingBlendingConfig cfg;
    const Stage6Output v0 = V0__warping_blending_process(Stage6Input(a, b, h), cfg);
    double transfer_ms = 0.0;
    const Stage6Output v1 = V1_warping_blending(Stage6Input(a, b, h), cfg, &transfer_ms, true);
    assertExact(v0, v1, ctx);
    require(transfer_ms > 0.0, ctx + ": expected positive transfer_ms");

    // Benchmark mode: only the panorama is downloaded, and it is the same.
    const Stage6Output v1_light = V1_warping_blending(Stage6Input(a, b, h), cfg, nullptr, false);
    require(v1_light.panorama.data == v0.panorama.data, ctx + ": panorama mismatch (keep_intermediates=false)");
    require(v1_light.warped_a.empty() && v1_light.mask_a.empty(), ctx + ": intermediates should be empty");

    const ImageStats s = compareImages(v0.panorama, v1.panorama);
    std::cout << "  " << ctx << ": canvas " << v1.panorama.width << "x" << v1.panorama.height
              << ", exact=" << s.exact_percent << "%, MAE=" << s.mae << ", PSNR=" << s.psnr
              << " dB, SSIM=" << s.ssim << "\n";
}

void testSyntheticFullStage() {
    const ColorImage a = randomImage(61, 47, 11u);
    const ColorImage b = randomImage(53, 59, 12u);
    const double deg = 3.14159265358979323846 / 180.0;
    const double ca = 1.1 * std::cos(15.0 * deg), sa = 1.1 * std::sin(15.0 * deg);

    compareFullStage(a, a, HomographyMatrix{}, "identity");
    compareFullStage(a, b, makeH(1, 0, 20, 0, 1, 9, 0, 0, 1), "integer translation");
    compareFullStage(a, b, makeH(1, 0, -17.37, 0, 1, 11.62, 0, 0, 1), "fractional translation");
    compareFullStage(a, b, makeH(ca, -sa, 30.4, sa, ca, 12.7, 0, 0, 1), "rotation+scale");
    compareFullStage(a, b, makeH(1.02, 0.03, 15.3, -0.02, 0.98, 8.1, 1e-4, 2e-4, 1), "mild perspective");

    // Larger canvas (>= 600x300): several 16x16 blocks and 256-thread blocks in each direction.
    compareFullStage(randomImage(517, 263, 13u), randomImage(517, 263, 14u),
                     makeH(1, 0, 123.4, 0, 1, 41.7, 0, 0, 1), "large fractional translation");

    // Black source pixels must be valid (mask 255): identity warp of an image that has black pixels.
    {
        const Stage6Output v1 = V1_warping_blending(Stage6Input(a, a, HomographyMatrix{}), {}, nullptr, true);
        std::size_t black = 0;
        for (int y = 0; y < a.height; ++y) {
            for (int x = 0; x < a.width; ++x) {
                require(v1.mask_a.data[y][x] == 255 && v1.mask_b.data[y][x] == 255, "black pixel lost its mask");
                const auto* p = &a.data[y][3 * x];
                black += (p[0] == 0 && p[1] == 0 && p[2] == 0) ? 1 : 0;
            }
        }
        require(black > 0, "synthetic image has no black pixel");
    }
    std::cout << "[PASS] testSyntheticFullStage (masks, warped images, panorama bit-exact)\n";
}

// =========================================================================
// Test 3: error parity
// =========================================================================

/// V0 and V1 must throw std::invalid_argument for exactly the same inputs (with the same message).
void expectSameError(const Stage6Input& in, const WarpingBlendingConfig& cfg, const std::string& ctx) {
    std::string v0_msg, v1_msg;
    bool v0_threw = false, v1_threw = false;
    try {
        V0__warping_blending_process(in, cfg);
    } catch (const std::invalid_argument& e) {
        v0_threw = true;
        v0_msg = e.what();
    }
    try {
        V1_warping_blending(in, cfg);
    } catch (const std::invalid_argument& e) {
        v1_threw = true;
        v1_msg = e.what();
    }
    require(v0_threw, ctx + ": V0 was expected to throw (test case is wrong)");
    require(v1_threw, ctx + ": V1 did not throw invalid_argument");
    require(v0_msg == v1_msg, ctx + ": messages differ: V0='" + v0_msg + "' V1='" + v1_msg + "'");
}

void testErrorParity() {
    const ColorImage a = randomImage(40, 30, 21u);
    const ColorImage b = randomImage(40, 30, 22u);
    const WarpingBlendingConfig cfg;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    expectSameError(Stage6Input(a, b, makeH(1, 0, nan, 0, 1, 0, 0, 0, 1)), cfg, "NaN H");
    expectSameError(Stage6Input(a, b, makeH(0, 0, 0, 0, 0, 0, 0, 0, 0)), cfg, "zero H");
    expectSameError(Stage6Input(a, b, makeH(1, 1, 1, 1, 1, 1, 1, 1, 1)), cfg, "singular H");
    // w = 1 - 0.05 x changes sign inside B (width 40): horizon crosses the image.
    expectSameError(Stage6Input(a, b, makeH(1, 0, 0, 0, 1, 0, -0.05, 0, 1)), cfg, "horizon H");
    {
        WarpingBlendingConfig small;
        small.max_canvas_pixels = 100;
        expectSameError(Stage6Input(a, b, HomographyMatrix{}), small, "canvas over max_canvas_pixels");
        small.max_canvas_pixels = 0;
        expectSameError(Stage6Input(a, b, HomographyMatrix{}), small, "max_canvas_pixels = 0");
    }
    expectSameError(Stage6Input(ColorImage(), b, HomographyMatrix{}), cfg, "empty image A");
    expectSameError(Stage6Input(a, ColorImage(), HomographyMatrix{}), cfg, "empty image B");
    {
        ColorImage ragged = b;
        ragged.data[5].pop_back();  // one row one byte short
        expectSameError(Stage6Input(a, ragged, HomographyMatrix{}), cfg, "ragged-row image B");
    }
    std::cout << "[PASS] testErrorParity (V1 throws exactly when V0 does, same messages)\n";
}

// =========================================================================
// Test 4: real dataset verification + benchmark
// =========================================================================

struct ResolutionSpec {
    std::string name;
    std::string suffix;
};

/// Runs V0 Stages 1-5 (same configs as src/pipeline/v0_pipeline_runner.cpp); returns false if Stage 5 fails.
bool buildRealInput(const ColorImage& img_a, const ColorImage& img_b, Stage6Input& out, std::string& reason) {
    FASTConfig fast_cfg;
    fast_cfg.threshold = 20;
    fast_cfg.consecutive_pixels = 9;
    fast_cfg.use_nms = true;
    fast_cfg.max_keypoints = 5000;
    BriefConfig brief_cfg;
    brief_cfg.descriptor_bits = 256;
    brief_cfg.patch_radius = 15;
    brief_cfg.pattern_seed = 0x42524945u;
    MatchingConfig match_cfg;
    match_cfg.ratio_threshold = 0.75f;
    match_cfg.max_hamming_distance = 256;
    match_cfg.cross_check = false;
    HomographyConfig homo_cfg;
    homo_cfg.max_iterations = 1000;
    homo_cfg.inlier_threshold = 3.0 * std::max(1.0, static_cast<double>(img_a.getWidth()) / 1280.0);
    homo_cfg.seed = 42;

    try {
        V0PreprocessingController prep_ctrl;
        const Stage1Output s1_a = prep_ctrl.V0_grayscaleThenBlur(Stage1Input(img_a, "A"));
        const Stage1Output s1_b = prep_ctrl.V0_grayscaleThenBlur(Stage1Input(img_b, "B"));
        V0FASTController fast_ctrl(fast_cfg);
        const Stage2Output s2_a = fast_ctrl.V0_keypoint_detection_FAST(Stage2Input(s1_a));
        const Stage2Output s2_b = fast_ctrl.V0_keypoint_detection_FAST(Stage2Input(s1_b));
        const Stage3Output s3_a = V0__description_BRIEF(Stage3Input(s2_a), brief_cfg);
        const Stage3Output s3_b = V0__description_BRIEF(Stage3Input(s2_b), brief_cfg);
        const Stage4Input s4_in(s3_a, s3_b, "A", "B");
        const Stage4Output s4_out = V0__matching_brute_force(s4_in, match_cfg);
        V0HomographyController homo_ctrl(homo_cfg);
        const Stage5Output s5_out = homo_ctrl.V0_estimate_homography(Stage5Input(s4_in, s4_out));
        out = Stage6Input(img_a, img_b, s5_out);  // throws if Stage 5 found fewer than 4 inliers
    } catch (const std::exception& e) {
        reason = e.what();
        return false;
    }
    return true;
}

void runRealDatasetVerificationAndBenchmark() {
    const std::vector<ResolutionSpec> resolutions = {
        {"small", "1280x720"}, {"medium", "1920x1080"}, {"large", "3840x2160"}
    };

    fs::path dataset_root;
    if (fs::exists("datasets/processed/small/standard")) {
        dataset_root = fs::path("datasets/processed");
    } else if (fs::exists("data/processed/small/standard")) {
        dataset_root = fs::path("data/processed");
    } else {
        std::cout << "[SKIP] Neither datasets/processed/ nor data/processed/ found; skipping real-image tests.\n";
        return;
    }

    WarpingBlendingConfig cfg;
    cfg.max_canvas_pixels = 200000000;
    constexpr int kTimedRuns = 5;

    std::cout << "\n==========================================================================================\n";
    std::cout << " Stage 6 V1 (Basic CUDA) vs V0 (CPU) - Real Dataset Verification & Benchmark\n";
    std::cout << " GPU: " << getActiveGpuDeviceName() << "\n";
    std::cout << " Dataset: " << dataset_root.string() << "\n";
    std::cout << " Protocol: 1 warmup + " << kTimedRuns << " timed runs per pair (panorama-only download)\n";
    std::cout << "==========================================================================================\n";

    int total_pairs = 0;
    bool any_inexact = false;
    for (const auto& res : resolutions) {
        const fs::path std_dir = dataset_root / res.name / "standard";
        if (!fs::exists(std_dir)) {
            std::cout << "[SKIP] " << std_dir.string() << " not found\n";
            continue;
        }

        const std::string left_suffix = "_left_" + res.suffix + ".jpg";
        std::vector<fs::path> left_files;
        for (const auto& entry : fs::directory_iterator(std_dir)) {
            const std::string fname = entry.path().filename().string();
            if (entry.is_regular_file() && fname.size() > left_suffix.size() &&
                fname.compare(fname.size() - left_suffix.size(), left_suffix.size(), left_suffix) == 0) {
                left_files.push_back(entry.path());
            }
        }
        std::sort(left_files.begin(), left_files.end());

        int pair_count = 0;
        double sum_v0 = 0, sum_warp = 0, sum_blend = 0, sum_comp = 0, sum_xfer = 0, sum_wall = 0, sum_mpix = 0;

        for (const auto& left_path : left_files) {
            const std::string left_name = left_path.filename().string();
            const std::string prefix = left_name.substr(0, left_name.size() - left_suffix.size());
            const fs::path right_path = std_dir / (prefix + "_right_" + res.suffix + ".jpg");
            if (!fs::exists(right_path)) {
                continue;
            }
            const std::string ctx = res.name + "/" + prefix;

            ColorImage img_a, img_b;
            require(img_a.load(left_path.string()), "Failed to load " + left_path.string());
            require(img_b.load(right_path.string()), "Failed to load " + right_path.string());

            Stage6Input s6_in;
            std::string reason;
            if (!buildRealInput(img_a, img_b, s6_in, reason)) {
                std::cout << "[SKIP] " << ctx << ": Stage 1-5 gave no usable H (" << reason << ")\n";
                continue;
            }

            // Verification (also the CUDA warm-up).
            Stage6Output v0;
            try {
                v0 = V0__warping_blending_process(s6_in, cfg);
            } catch (const std::invalid_argument& e) {
                std::cout << "[SKIP] " << ctx << ": V0 rejects this H (" << e.what() << ")\n";
                continue;
            }
            double verify_xfer = 0.0;
            const Stage6Output v1 = V1_warping_blending(s6_in, cfg, &verify_xfer, true);

            require(v0.origin_x == v1.origin_x && v0.origin_y == v1.origin_y, ctx + ": origin mismatch");
            require(v0.mask_a.data == v1.mask_a.data && v0.mask_b.data == v1.mask_b.data, ctx + ": mask mismatch");
            require(V1__warping_blending_edge_distances(v0.mask_a) == oracleEdgeDistances(v0.mask_a),
                    ctx + ": DT mismatch (mask A)");
            require(V1__warping_blending_edge_distances(v0.mask_b) == oracleEdgeDistances(v0.mask_b),
                    ctx + ": DT mismatch (mask B)");

            const ImageStats s = compareImages(v0.panorama, v1.panorama);
            const bool bit_exact = v0.panorama.data == v1.panorama.data && v0.warped_a.data == v1.warped_a.data &&
                                   v0.warped_b.data == v1.warped_b.data;
            any_inexact = any_inexact || !bit_exact;
            const std::ios_base::fmtflags old_flags = std::cout.flags();
            const std::streamsize old_prec = std::cout.precision();
            std::cout << "  " << ctx << ": canvas " << v1.panorama.width << "x" << v1.panorama.height
                      << ", exact=" << std::fixed << std::setprecision(4) << s.exact_percent << "%, MAE=" << s.mae
                      << ", PSNR=" << s.psnr << " dB, SSIM=" << s.ssim << (bit_exact ? "" : "  [WARN not bit-exact]")
                      << "\n";
            std::cout.flags(old_flags);
            std::cout.precision(old_prec);
            require(s.mae <= 1.0, ctx + ": MAE above 1.0");
            require(s.psnr >= 45.0, ctx + ": PSNR below 45 dB");
            require(s.ssim >= 0.999, ctx + ": SSIM below 0.999");

            // Timed runs (benchmark mode: panorama only).
            double v0_acc = 0, warp_acc = 0, blend_acc = 0, comp_acc = 0, xfer_acc = 0, wall_acc = 0;
            for (int r = 0; r < kTimedRuns; ++r) {
                const Stage6Output t0 = V0__warping_blending_process(s6_in, cfg);
                v0_acc += t0.timing.total_ms;

                double xfer = 0.0;
                const auto wall_start = std::chrono::steady_clock::now();
                const Stage6Output t1 = V1_warping_blending(s6_in, cfg, &xfer, false);
                wall_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_start).count();
                warp_acc += t1.timing.warping_ms;
                blend_acc += t1.timing.blending_ms;
                comp_acc += t1.timing.total_ms;
                xfer_acc += xfer;
            }
            sum_v0 += v0_acc / kTimedRuns;
            sum_warp += warp_acc / kTimedRuns;
            sum_blend += blend_acc / kTimedRuns;
            sum_comp += comp_acc / kTimedRuns;
            sum_xfer += xfer_acc / kTimedRuns;
            sum_wall += wall_acc / kTimedRuns;
            sum_mpix += static_cast<double>(v1.panorama.width) * v1.panorama.height / 1e6;
            ++pair_count;
            ++total_pairs;
        }

        if (pair_count > 0) {
            const double n = pair_count;
            const double v0_ms = sum_v0 / n, comp = sum_comp / n, xfer = sum_xfer / n, wall = sum_wall / n;
            std::cout << std::fixed << std::setprecision(2)
                      << "[" << res.name << "] pairs=" << pair_count << " avg canvas=" << sum_mpix / n << " MP\n"
                      << "    V0=" << v0_ms << " ms | V1 warp=" << sum_warp / n << " blend=" << sum_blend / n
                      << " compute=" << comp << " | transfer=" << xfer << " | compute+transfer=" << comp + xfer
                      << " | wall(whole call)=" << wall << " ms\n"
                      << "    speedup: compute=" << v0_ms / comp << "x, compute+transfer=" << v0_ms / (comp + xfer)
                      << "x, wall=" << v0_ms / wall << "x\n";
        }
    }
    std::cout << "==========================================================================================\n";
    if (total_pairs == 0) {
        std::cout << "[SKIP] No usable image pairs found; real-data verification not run.\n";
        return;
    }
    std::cout << (any_inexact ? "[PASS] Real dataset within issue thresholds (some pairs not bit-exact, see WARN)\n"
                              : "[PASS] Real dataset 100% bit-exact across all pairs!\n");
}

} // namespace

int main() {
    std::cout << "======================================================\n";
    std::cout << "     Running Stage 6 V1 (Basic CUDA) Test Suite       \n";
    std::cout << "======================================================\n";
    std::cout << "[INFO] Active GPU: " << getActiveGpuDeviceName() << "\n";

    try {
        require(cudaIsAvailable(), "CUDA GPU is required to run test_v1_stage6");
        testDistanceTransform();
        testSyntheticFullStage();
        testErrorParity();
        runRealDatasetVerificationAndBenchmark();
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }

    std::cout << "ALL STAGE 6 V1 CUDA TESTS PASSED!\n";
    return 0;
}
