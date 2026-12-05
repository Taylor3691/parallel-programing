/**
 * @file test_v3_stage6.cpp
 * @brief Exactness tests and V2-vs-V3 benchmark for Stage 6 V3 (analytical A + transposed DT + fused blend).
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-12-04
 *
 * Oracle: V1 Stage 6 (itself bit-exact to V0). The V3 panorama must equal V1 byte for byte.
 */

#include "V0-BRIEF.hpp"
#include "V0-FAST.hpp"
#include "V0-homography.hpp"
#include "V0-mactching.hpp"
#include "V0-preprocessing.hpp"
#include "V0-warping-blending.hpp"
#include "V1-warping-blending.hpp"
#include "V3-stage-tests.hpp"
#include "cuda_device_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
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
// Input generators
// =========================================================================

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

// =========================================================================
// Test 1: transposed distance transform vs V0 oracle
// =========================================================================

void compareDistanceTransform(const GrayImage& mask, const std::string& ctx) {
    const std::vector<int> expected = oracleEdgeDistances(mask);
    const std::vector<int> actual = V3_test_dist_transform_transposed(mask);
    require(expected.size() == actual.size(), ctx + ": DT size mismatch");
    std::size_t diff = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        diff += expected[i] != actual[i] ? 1 : 0;
    }
    require(diff == 0, ctx + ": DT differs from V0 in " + std::to_string(diff) + " pixels");
}

void testDistanceTransform() {
    // Sizes: degenerate, smaller than a 32x32 tile, not multiples of 32, and real frame sizes.
    const int sizes[][2] = {{1, 1}, {31, 17}, {33, 65}, {513, 257}, {1280, 720}};
    for (const auto& s : sizes) {
        const std::string tag = std::to_string(s[0]) + "x" + std::to_string(s[1]);
        compareDistanceTransform(GrayImage(s[0], s[1], 255), "DT all-255 " + tag);
        compareDistanceTransform(GrayImage(s[0], s[1], 0), "DT all-0 " + tag);
    }
    compareDistanceTransform(GrayImage(1, 77, 255), "DT 1xN");
    compareDistanceTransform(GrayImage(77, 1, 255), "DT Nx1");
    compareDistanceTransform(randomMask(1, 300, 0.8, 1u), "DT 1xN random");
    compareDistanceTransform(randomMask(300, 1, 0.8, 2u), "DT Nx1 random");
    {
        GrayImage single(33, 21, 0);
        single.data[10][16] = 255;
        compareDistanceTransform(single, "DT single valid pixel");
    }

    const double densities[] = {0.05, 0.3, 0.7, 0.95, 0.999};
    std::uint32_t seed = 100u;
    for (double density : densities) {
        for (const auto& s : sizes) {
            compareDistanceTransform(randomMask(s[0], s[1], density, seed++),
                                     "DT random " + std::to_string(s[0]) + "x" + std::to_string(s[1]));
        }
    }
    for (int k = 0; k < 6; ++k) {
        compareDistanceTransform(rectanglesMask(517, 263, 200u + k), "DT rectangles 517x263");
        compareDistanceTransform(rectanglesMask(64, 48, 300u + k), "DT rectangles 64x48");
        compareDistanceTransform(rectanglesMask(1280, 720, 400u + k), "DT rectangles 1280x720");
    }
    std::cout << "[PASS] testDistanceTransform (transposed DT 100% equal to V0 edgeDistances)\n";
}

// =========================================================================
// Test 2: full stage on synthetic images (V3 vs V1 oracle)
// =========================================================================

/// V3 panorama must equal V1 panorama byte for byte (same canvas size).
void compareFullStage(const ColorImage& a, const ColorImage& b, const HomographyMatrix& h,
                      const std::string& ctx) {
    const WarpingBlendingConfig cfg;
    const Stage6Output v1 = V1_warping_blending(Stage6Input(a, b, h), cfg, nullptr, false);
    const ColorImage v3 = V3_test_stage6_standalone(a, b, h, cfg);
    require(v1.panorama.width == v3.width && v1.panorama.height == v3.height, ctx + ": canvas size mismatch");
    require(v1.panorama.data == v3.data, ctx + ": panorama differs from V1");
    std::cout << "  " << ctx << ": canvas " << v3.width << "x" << v3.height << " bit-exact\n";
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
    // B translated far away: A and B do not overlap, the canvas has a large black gap.
    compareFullStage(a, b, makeH(1, 0, 200.5, 0, 1, 90.25, 0, 0, 1), "B far away (no overlap)");
    compareFullStage(a, b, makeH(1, 0, -150, 0, 1, -80, 0, 0, 1), "B far up-left (origin < 0)");

    // Odd sizes not multiples of 32 / 8 / 16: several tiles and partial edge blocks in each direction.
    compareFullStage(randomImage(517, 263, 13u), randomImage(517, 263, 14u),
                     makeH(1, 0, 123.4, 0, 1, 41.7, 0, 0, 1), "517x263 fractional translation");
    compareFullStage(randomImage(517, 263, 15u), randomImage(301, 199, 16u),
                     makeH(ca, -sa, 90.1, sa, ca, -25.3, 1e-4, 0, 1), "517x263 + 301x199 rotation+perspective");
    compareFullStage(randomImage(1, 1, 17u), randomImage(1, 1, 18u), HomographyMatrix{}, "1x1 identity");
    compareFullStage(randomImage(33, 1, 19u), randomImage(1, 65, 20u),
                     makeH(1, 0, 3, 0, 1, 2, 0, 0, 1), "degenerate 33x1 + 1x65");
    std::cout << "[PASS] testSyntheticFullStage (panorama bit-exact vs V1)\n";
}

// =========================================================================
// Test 2b: one workspace reused across changing canvas sizes
// =========================================================================

void testWorkspaceReuse() {
    const WarpingBlendingConfig cfg;
    const double deg = 3.14159265358979323846 / 180.0;
    const double ca = std::cos(10.0 * deg), sa = std::sin(10.0 * deg);

    // large -> small (buffers already fit, oversized) -> larger than small, still within the first
    // capacity -> larger than all so far (grow path).
    std::vector<V3Stage6Case> cases;
    cases.push_back({randomImage(301, 199, 31u), randomImage(301, 199, 32u),
                     makeH(1, 0, 120.3, 0, 1, 40.6, 0, 0, 1)});
    cases.push_back({randomImage(41, 29, 33u), randomImage(37, 31, 34u),
                     makeH(ca, -sa, 7.5, sa, ca, 3.25, 0, 0, 1)});
    cases.push_back({randomImage(150, 101, 35u), randomImage(133, 97, 36u),
                     makeH(1, 0, -45.7, 0, 1, 12.2, 0, 0, 1)});
    cases.push_back({randomImage(517, 263, 37u), randomImage(517, 263, 38u),
                     makeH(1, 0, 200.1, 0, 1, 77.7, 0, 0, 1)});

    const std::vector<ColorImage> v3 = V3_test_stage6_reuse_workspace(cases, cfg);
    require(v3.size() == cases.size(), "workspace reuse: wrong number of panoramas");
    for (std::size_t k = 0; k < cases.size(); ++k) {
        const std::string ctx = "workspace reuse case " + std::to_string(k);
        const Stage6Output v1 = V1_warping_blending(
            Stage6Input(cases[k].imgA, cases[k].imgB, cases[k].homography), cfg, nullptr, false);
        require(v1.panorama.width == v3[k].width && v1.panorama.height == v3[k].height,
                ctx + ": canvas size mismatch");
        require(v1.panorama.data == v3[k].data, ctx + ": panorama differs from V1");
        std::cout << "  " << ctx << ": canvas " << v3[k].width << "x" << v3[k].height << " bit-exact\n";
    }
    std::cout << "[PASS] testWorkspaceReuse (one workspace, changing canvas, bit-exact vs V1)\n";
}

// =========================================================================
// Test 3: error parity
// =========================================================================

/// V3 must throw std::invalid_argument for every input on which V1 does.
void expectBothThrow(const ColorImage& a, const ColorImage& b, const HomographyMatrix& h,
                     const WarpingBlendingConfig& cfg, const std::string& ctx) {
    bool v1_threw = false, v3_threw = false;
    try {
        V1_warping_blending(Stage6Input(a, b, h), cfg);
    } catch (const std::invalid_argument&) {
        v1_threw = true;
    }
    try {
        V3_test_stage6_standalone(a, b, h, cfg);
    } catch (const std::invalid_argument&) {
        v3_threw = true;
    }
    require(v1_threw, ctx + ": V1 was expected to throw (test case is wrong)");
    require(v3_threw, ctx + ": V3 did not throw invalid_argument");
}

void testErrorParity() {
    const ColorImage a = randomImage(40, 30, 21u);
    const ColorImage b = randomImage(40, 30, 22u);
    const WarpingBlendingConfig cfg;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    expectBothThrow(a, b, makeH(1, 0, nan, 0, 1, 0, 0, 0, 1), cfg, "NaN H");
    expectBothThrow(a, b, makeH(0, 0, 0, 0, 0, 0, 0, 0, 0), cfg, "zero H");
    expectBothThrow(a, b, makeH(1, 1, 1, 1, 1, 1, 1, 1, 1), cfg, "singular H");
    expectBothThrow(a, b, makeH(1, 0, 0, 0, 1, 0, -0.05, 0, 1), cfg, "horizon H");
    {
        WarpingBlendingConfig small;
        small.max_canvas_pixels = 100;
        expectBothThrow(a, b, HomographyMatrix{}, small, "canvas over max_canvas_pixels");
        small.max_canvas_pixels = 0;
        expectBothThrow(a, b, HomographyMatrix{}, small, "max_canvas_pixels = 0");
    }
    expectBothThrow(ColorImage(), b, HomographyMatrix{}, cfg, "empty image A");
    expectBothThrow(a, ColorImage(), HomographyMatrix{}, cfg, "empty image B");
    {
        ColorImage ragged = b;
        ragged.data[5].pop_back();
        expectBothThrow(a, ragged, HomographyMatrix{}, cfg, "ragged-row image B");
    }
    {
        GrayImage empty;
        bool threw = false;
        try {
            V3_test_dist_transform_transposed(empty);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "empty mask: V3 DT did not throw invalid_argument");
    }
    std::cout << "[PASS] testErrorParity (V3 throws invalid_argument exactly when V1 does)\n";
}

// =========================================================================
// Test 4: real dataset verification + V2-vs-V3 benchmark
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

/// Collects every "<prefix>_left_<suffix>.jpg" in dir that also has its "_right_" partner.
std::vector<std::pair<fs::path, fs::path>> listPairs(const fs::path& dir, const std::string& suffix) {
    const std::string left_suffix = "_left_" + suffix + ".jpg";
    std::vector<fs::path> left_files;
    for (const auto& entry : fs::directory_iterator(dir)) {
        const std::string fname = entry.path().filename().string();
        if (entry.is_regular_file() && fname.size() > left_suffix.size() &&
            fname.compare(fname.size() - left_suffix.size(), left_suffix.size(), left_suffix) == 0) {
            left_files.push_back(entry.path());
        }
    }
    std::sort(left_files.begin(), left_files.end());

    std::vector<std::pair<fs::path, fs::path>> pairs;
    for (const auto& left : left_files) {
        const std::string name = left.filename().string();
        const std::string prefix = name.substr(0, name.size() - left_suffix.size());
        const fs::path right = dir / (prefix + "_right_" + suffix + ".jpg");
        if (fs::exists(right)) {
            pairs.emplace_back(left, right);
        }
    }
    return pairs;
}

void runRealDatasetVerificationAndBenchmark() {
    const std::vector<ResolutionSpec> resolutions = {
        {"small", "1280x720"}, {"medium", "1920x1080"}, {"large", "3840x2160"}
    };
    const std::vector<std::string> categories = {"standard", "challenging"};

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

    std::cout << "\n==========================================================================================\n";
    std::cout << " Stage 6 V3 vs V1 (exactness) and V3 vs V2 (benchmark) - Real Dataset\n";
    std::cout << " GPU: " << getActiveGpuDeviceName() << "\n";
    std::cout << " Dataset: " << dataset_root.string() << "\n";
    std::cout << " Benchmark protocol: standard pairs, 1 warmup + 5 timed runs (GPU event times)\n";
    std::cout << "==========================================================================================\n";

    int verified_pairs = 0;
    for (const auto& res : resolutions) {
        double n = 0, mpix = 0, v2_gpu = 0, v2_d2h = 0, v3_mask = 0, v3_dt = 0, v3_blend = 0, v3_gpu = 0,
               v3_d2h = 0, v2_bpp = 0, v3_bpp = 0;

        for (const auto& category : categories) {
            const fs::path dir = dataset_root / res.name / category;
            if (!fs::exists(dir)) {
                std::cout << "[SKIP] " << dir.string() << " not found\n";
                continue;
            }
            for (const auto& [left_path, right_path] : listPairs(dir, res.suffix)) {
                const std::string ctx = res.name + "/" + category + "/" + left_path.filename().string();

                ColorImage img_a, img_b;
                require(img_a.load(left_path.string()), "Failed to load " + left_path.string());
                require(img_b.load(right_path.string()), "Failed to load " + right_path.string());

                Stage6Input s6_in;
                std::string reason;
                if (!buildRealInput(img_a, img_b, s6_in, reason)) {
                    std::cout << "[SKIP] " << ctx << ": Stage 1-5 gave no usable H (" << reason << ")\n";
                    continue;
                }

                Stage6Output v1;
                try {
                    v1 = V1_warping_blending(s6_in, cfg, nullptr, false);
                } catch (const std::invalid_argument& e) {
                    std::cout << "[SKIP] " << ctx << ": V1 rejects this H (" << e.what() << ")\n";
                    continue;
                }
                const ColorImage v3 = V3_test_stage6_standalone(img_a, img_b, s6_in.homography, cfg);
                require(v1.panorama.width == v3.width && v1.panorama.height == v3.height, ctx + ": canvas mismatch");
                std::size_t max_px_diff = 0;
                for (int y = 0; y < v3.height; ++y) {
                    const auto& r1 = v1.panorama.data[static_cast<std::size_t>(y)];
                    const auto& r3 = v3.data[static_cast<std::size_t>(y)];
                    for (std::size_t k = 0; k < r3.size(); ++k) {
                        max_px_diff = std::max<std::size_t>(
                            max_px_diff, r1[k] > r3[k] ? r1[k] - r3[k] : r3[k] - r1[k]);
                    }
                }
                std::cout << "  " << ctx << ": canvas " << v3.width << "x" << v3.height
                          << ", max_px_diff=" << max_px_diff << "\n";
                require(max_px_diff == 0, ctx + ": V3 panorama is not bit-exact vs V1");
                ++verified_pairs;

                if (category == "standard") {
                    const V3Stage6BenchMetrics m =
                        V3_bench_stage6_v2_vs_v3(img_a, img_b, s6_in.homography, cfg, 1, 5);
                    n += 1;
                    mpix += static_cast<double>(m.canvas_w) * m.canvas_h / 1e6;
                    v2_gpu += m.v2_gpu_ms;
                    v2_d2h += m.v2_d2h_ms;
                    v3_mask += m.v3_mask_ms;
                    v3_dt += m.v3_dt_ms;
                    v3_blend += m.v3_blend_ms;
                    v3_gpu += m.v3_gpu_ms;
                    v3_d2h += m.v3_d2h_ms;
                    v2_bpp += m.v2_bytes_per_px;
                    v3_bpp += m.v3_bytes_per_px;
                }
            }
        }

        if (n > 0) {
            const std::ios_base::fmtflags old_flags = std::cout.flags();
            const std::streamsize old_prec = std::cout.precision();
            std::cout << std::fixed << std::setprecision(3)
                      << "[" << res.name << "] standard pairs=" << static_cast<int>(n)
                      << " avg canvas=" << mpix / n << " MP\n"
                      << "    V2 GPU=" << v2_gpu / n << " ms (D2H " << v2_d2h / n << ")\n"
                      << "    V3 mask=" << v3_mask / n << " DT=" << v3_dt / n << " blend=" << v3_blend / n
                      << " GPU=" << v3_gpu / n << " ms (D2H " << v3_d2h / n << ")\n"
                      << "    speedup V3 vs V2 (GPU) = " << v2_gpu / v3_gpu << "x\n"
                      << "    VRAM bytes/px: V2=" << v2_bpp / n << " V3=" << v3_bpp / n << "\n";
            std::cout.flags(old_flags);
            std::cout.precision(old_prec);
        }
    }
    std::cout << "==========================================================================================\n";
    if (verified_pairs == 0) {
        std::cout << "[SKIP] No usable image pairs found; real-data verification not run.\n";
        return;
    }
    std::cout << "[PASS] Real dataset: " << verified_pairs << " pairs 100% bit-exact vs V1\n";
}

} // namespace

int main() {
    std::cout << "======================================================\n";
    std::cout << "        Running Stage 6 V3 CUDA Test Suite            \n";
    std::cout << "======================================================\n";
    std::cout << "[INFO] Active GPU: " << getActiveGpuDeviceName() << "\n";

    try {
        require(cudaIsAvailable(), "CUDA GPU is required to run test_v3_stage6");
        testDistanceTransform();
        testSyntheticFullStage();
        testWorkspaceReuse();
        testErrorParity();
        runRealDatasetVerificationAndBenchmark();
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }

    std::cout << "ALL STAGE 6 V3 CUDA TESTS PASSED!\n";
    return 0;
}
