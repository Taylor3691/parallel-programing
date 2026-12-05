/**
 * @file test_v3_pipeline.cpp
 * @brief Comprehensive verification suite for V3 Memory-Optimized CUDA pipeline integration.
 *        Covers all 5 test groups on datasets/processed/:
 *          1. Stage 6 Transpose+DT standalone (0 diff vs V0 oracle)
 *          2. Stage 6 standalone (max_px_diff == 0 vs V1)
 *          3. Stage 1 standalone (max_abs_diff <= 1 vs V0 & V1, uniform == 0)
 *          4. Stage 3 & Stage 4 standalone (100% bit-exact vs V1)
 *          5. End-to-End V3PipelineRunner (determinism, 720p->1080p->4K workspace growth,
 *             quality metrics vs V1/V2 & GT, timing invariants, edge cases 0x0, 6x6, 128x128 flat)
 * @date 2026-12-05
 */

#include "V0-BRIEF.hpp"
#include "V0-FAST.hpp"
#include "V0-homography.hpp"
#include "V0-mactching.hpp"
#include "V0-preprocessing.hpp"
#include "V0-warping-blending.hpp"
#include "V1-BRIEF.hpp"
#include "V1-matching.hpp"
#include "V1-preprocessing.hpp"
#include "V1-warping-blending.hpp"
#include "V3-stage-tests.hpp"
#include "cuda_device_types.hpp"
#include "image.hpp"
#include "pipeline/v1_pipeline_runner.hpp"
#include "pipeline/v2_pipeline_runner.hpp"
#include "pipeline/v3_pipeline_runner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

#define V3_ASSERT(cond)                                                                         \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::cerr << "Assertion failed: " << #cond << " at " << __FILE__ << ":" << __LINE__ \
                      << "\n";                                                                  \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

struct ImageDiffMetrics {
    int max_abs_diff = 0;
    double mae = 0.0;
    double psnr = 0.0;
};

ImageDiffMetrics compareColorImages(const ColorImage& a, const ColorImage& b) {
    V3_ASSERT(a.getWidth() == b.getWidth());
    V3_ASSERT(a.getHeight() == b.getHeight());
    V3_ASSERT(a.getChannels() == 3 && b.getChannels() == 3);

    const int w = a.getWidth();
    const int h = a.getHeight();
    const std::size_t row_bytes = static_cast<std::size_t>(w) * 3u;
    const std::size_t total_bytes = row_bytes * static_cast<std::size_t>(h);

    int max_diff = 0;
    double sum_abs = 0.0;
    double sum_sq = 0.0;

    for (int y = 0; y < h; ++y) {
        const auto& ra = a.data[static_cast<std::size_t>(y)];
        const auto& rb = b.data[static_cast<std::size_t>(y)];
        for (std::size_t i = 0; i < row_bytes; ++i) {
            const int d = std::abs(static_cast<int>(ra[i]) - static_cast<int>(rb[i]));
            if (d > max_diff) {
                max_diff = d;
            }
            sum_abs += static_cast<double>(d);
            sum_sq += static_cast<double>(d * d);
        }
    }

    ImageDiffMetrics m;
    m.max_abs_diff = max_diff;
    m.mae = (total_bytes > 0) ? (sum_abs / static_cast<double>(total_bytes)) : 0.0;
    const double mse = (total_bytes > 0) ? (sum_sq / static_cast<double>(total_bytes)) : 0.0;
    m.psnr = (mse <= 0.0) ? 999.0 : (10.0 * std::log10((255.0 * 255.0) / mse));
    return m;
}

ImageDiffMetrics compareColorImagesOverlap(const ColorImage& a, const ColorImage& b) {
    const int w = std::min(a.getWidth(), b.getWidth());
    const int h = std::min(a.getHeight(), b.getHeight());
    V3_ASSERT(w > 0 && h > 0);
    const std::size_t row_bytes = static_cast<std::size_t>(w) * 3u;
    const std::size_t total_bytes = row_bytes * static_cast<std::size_t>(h);

    int max_diff = 0;
    double sum_abs = 0.0;
    double sum_sq = 0.0;

    for (int y = 0; y < h; ++y) {
        const auto& ra = a.data[static_cast<std::size_t>(y)];
        const auto& rb = b.data[static_cast<std::size_t>(y)];
        for (std::size_t i = 0; i < row_bytes; ++i) {
            const int d = std::abs(static_cast<int>(ra[i]) - static_cast<int>(rb[i]));
            if (d > max_diff) {
                max_diff = d;
            }
            sum_abs += static_cast<double>(d);
            sum_sq += static_cast<double>(d * d);
        }
    }

    ImageDiffMetrics m;
    m.max_abs_diff = max_diff;
    m.mae = (total_bytes > 0) ? (sum_abs / static_cast<double>(total_bytes)) : 0.0;
    const double mse = (total_bytes > 0) ? (sum_sq / static_cast<double>(total_bytes)) : 0.0;
    m.psnr = (mse <= 0.0) ? 999.0 : (10.0 * std::log10((255.0 * 255.0) / mse));
    return m;
}

int maxAbsGrayDiff(const GrayImage& a, const GrayImage& b) {
    V3_ASSERT(a.getWidth() == b.getWidth());
    V3_ASSERT(a.getHeight() == b.getHeight());

    int max_diff = 0;
    for (int y = 0; y < a.getHeight(); ++y) {
        for (int x = 0; x < a.getWidth(); ++x) {
            const int d = std::abs(static_cast<int>(a.at(x, y)) - static_cast<int>(b.at(x, y)));
            if (d > max_diff) {
                max_diff = d;
            }
        }
    }
    return max_diff;
}

double computeHomographyMACE(
    const std::array<double, 9>& h1,
    const std::array<double, 9>& h2,
    int w,
    int h
) {
    const double corners[4][2] = {
        {0.0, 0.0},
        {static_cast<double>(w - 1), 0.0},
        {static_cast<double>(w - 1), static_cast<double>(h - 1)},
        {0.0, static_cast<double>(h - 1)}
    };
    double err_sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        const double x = corners[i][0];
        const double y = corners[i][1];
        const double w1 = h1[6] * x + h1[7] * y + h1[8];
        const double x1 = (h1[0] * x + h1[1] * y + h1[2]) / w1;
        const double y1 = (h1[3] * x + h1[4] * y + h1[5]) / w1;

        const double w2 = h2[6] * x + h2[7] * y + h2[8];
        const double x2 = (h2[0] * x + h2[1] * y + h2[2]) / w2;
        const double y2 = (h2[3] * x + h2[4] * y + h2[5]) / w2;

        const double dx = x1 - x2;
        const double dy = y1 - y2;
        err_sum += std::sqrt(dx * dx + dy * dy);
    }
    return err_sum * 0.25;
}

std::pair<std::string, std::string> findStandardPair(const std::string& size, const std::string& res) {
    const std::vector<std::string> roots = {
        "datasets/processed",
        "../datasets/processed",
        "../../datasets/processed",
        "data/processed",
        "../data/processed",
        "../../data/processed"
    };

    const std::string left_suffix = "_left_" + res + ".jpg";
    for (const auto& root : roots) {
        const fs::path dir = fs::path(root) / size / "standard";
        if (!fs::is_directory(dir)) {
            continue;
        }
        std::vector<fs::path> left_files;
        for (const auto& entry : fs::directory_iterator(dir)) {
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
            const std::string fname = left_path.filename().string();
            const std::string prefix = fname.substr(0, fname.size() - left_suffix.size());
            const fs::path right_path = dir / (prefix + "_right_" + res + ".jpg");
            if (fs::is_regular_file(right_path)) {
                return { left_path.string(), right_path.string() };
            }
        }
    }
    return { "", "" };
}

std::vector<int> oracleEdgeDistances(const GrayImage& mask) {
    const int w = mask.width;
    const int h = mask.height;
    std::vector<int> dist(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 0);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (mask.data[static_cast<std::size_t>(y)][static_cast<std::size_t>(x)] == 0) {
                continue;
            }
            const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x);
            dist[i] = std::min({ x + 1, y + 1, w - x, h - y });
            if (x > 0) {
                dist[i] = std::min(dist[i], dist[i - 1] + 1);
            }
            if (y > 0) {
                dist[i] = std::min(dist[i], dist[i - static_cast<std::size_t>(w)] + 1);
            }
        }
    }

    for (int y = h - 1; y >= 0; --y) {
        for (int x = w - 1; x >= 0; --x) {
            const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x);
            if (x + 1 < w) {
                dist[i] = std::min(dist[i], dist[i + 1] + 1);
            }
            if (y + 1 < h) {
                dist[i] = std::min(dist[i], dist[i + static_cast<std::size_t>(w)] + 1);
            }
        }
    }
    return dist;
}

GrayImage makeRandomMask(int w, int h, double density, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    GrayImage m(w, h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            m.data[static_cast<std::size_t>(y)][static_cast<std::size_t>(x)] =
                (uni(rng) < density) ? 255u : 0u;
        }
    }
    return m;
}

// =========================================================================
// Group 1: Stage 6 Transpose + Distance Transform (0 diff vs V0 oracle)
// =========================================================================
void testGroup1_Stage6TransposeDT() {
    std::cout << "[GROUP 1] Stage 6 V3 Transpose + Distance Transform (0 diff vs V0)...\n";
    const int sizes[][2] = { {1, 1}, {1, 77}, {77, 1}, {31, 17}, {33, 65}, {513, 257}, {1280, 720} };

    std::uint32_t seed = 1001u;
    int checked = 0;
    for (const auto& s : sizes) {
        const std::vector<GrayImage> masks = {
            GrayImage(s[0], s[1], 255),
            GrayImage(s[0], s[1], 0),
            makeRandomMask(s[0], s[1], 0.65, seed++)
        };
        for (const auto& mask : masks) {
            const std::vector<int> expected = oracleEdgeDistances(mask);
            const std::vector<int> actual = V3_test_dist_transform_transposed(mask);
            V3_ASSERT(expected.size() == actual.size());
            V3_ASSERT(expected == actual);
            ++checked;
        }
    }
    std::cout << "  [PASS] " << checked << " DT masks bit-exact (0 diff).\n";
}

// =========================================================================
// Group 2: Stage 6 Standalone (max_px_diff == 0 vs V1)
// =========================================================================
void testGroup2_Stage6Standalone(
    const ColorImage& imgA_s,
    const ColorImage& imgB_s,
    const std::array<double, 9>& h_small
) {
    std::cout << "[GROUP 2] Stage 6 V3 Standalone (max_px_diff == 0 vs V1)...\n";
    WarpingBlendingConfig cfg;
    cfg.max_canvas_pixels = 200000000ULL;

    // 2a. Real dataset pair with real homography
    HomographyMatrix h_mat;
    h_mat.data = h_small;
    const Stage6Output v1_real = V1_warping_blending(Stage6Input(imgA_s, imgB_s, h_mat), cfg, nullptr, false);
    const ColorImage v3_real = V3_test_stage6_standalone(imgA_s, imgB_s, h_mat, cfg);
    const ImageDiffMetrics diff_real = compareColorImages(v1_real.panorama, v3_real);
    std::cout << "  [Real 720p] canvas=" << v3_real.getWidth() << "x" << v3_real.getHeight()
              << " max_px_diff=" << diff_real.max_abs_diff << "\n";
    V3_ASSERT(diff_real.max_abs_diff == 0);

    // 2b. Synthetic fractional translation + perspective with odd sizes
    ColorImage synA(131, 97);
    ColorImage synB(119, 103);
    for (int y = 0; y < synA.getHeight(); ++y) {
        for (int x = 0; x < synA.getWidth(); ++x) {
            synA.setPixel(x, y,
                static_cast<std::uint8_t>((x * 29 + y * 17) & 0xFF),
                static_cast<std::uint8_t>((x * 13 + y * 41) & 0xFF),
                static_cast<std::uint8_t>((x * 53 + y * 7) & 0xFF));
        }
    }
    for (int y = 0; y < synB.getHeight(); ++y) {
        for (int x = 0; x < synB.getWidth(); ++x) {
            synB.setPixel(x, y,
                static_cast<std::uint8_t>((x * 43 + y * 11 + 31) & 0xFF),
                static_cast<std::uint8_t>((x * 19 + y * 37 + 67) & 0xFF),
                static_cast<std::uint8_t>((x * 7 + y * 59 + 113) & 0xFF));
        }
    }
    HomographyMatrix h_syn;
    h_syn.data = { 1.02, -0.04, 41.35, 0.03, 0.98, -14.75, 1.0e-4, -1.5e-4, 1.0 };
    const Stage6Output v1_syn = V1_warping_blending(Stage6Input(synA, synB, h_syn), cfg, nullptr, false);
    const ColorImage v3_syn = V3_test_stage6_standalone(synA, synB, h_syn, cfg);
    const ImageDiffMetrics diff_syn = compareColorImages(v1_syn.panorama, v3_syn);
    V3_ASSERT(diff_syn.max_abs_diff == 0);

    std::cout << "  [PASS] Stage 6 Standalone 100% bit-exact (max_px_diff == 0).\n";
}

// =========================================================================
// Group 3: Stage 1 Standalone (max_abs_diff <= 1 vs V0 & V1, uniform == 0)
// =========================================================================
void testGroup3_Stage1Standalone(const ColorImage& imgA_s, const ColorImage& imgB_s) {
    std::cout << "[GROUP 3] Stage 1 V3 Standalone (max_abs_diff <= 1 vs V0 & V1)...\n";
    V0PreprocessingController v0_ctrl;

    // 3a. Empty image -> empty output
    V3_ASSERT(V3_test_stage1_standalone(ColorImage()).empty());

    // 3b. Uniform images -> 0 diff
    for (const std::uint8_t val : { static_cast<std::uint8_t>(0u), static_cast<std::uint8_t>(128u), static_cast<std::uint8_t>(255u) }) {
        ColorImage uniform(65, 33, val, val, val);
        const GrayImage v0_u = v0_ctrl.V0_grayscaleThenBlur(Stage1Input(uniform, "u")).getGrayImage();
        const GrayImage v3_u = V3_test_stage1_standalone(uniform);
        V3_ASSERT(maxAbsGrayDiff(v0_u, v3_u) == 0);
    }

    // 3c. Real dataset images (left + right) vs V0 & V1 + determinism
    const GrayImage v0_a = v0_ctrl.V0_grayscaleThenBlur(Stage1Input(imgA_s, "A")).getGrayImage();
    const GrayImage v1_a = V1_grayscaleThenBlur(Stage1Input(imgA_s, "A")).getGrayImage();
    const GrayImage v3_a1 = V3_test_stage1_standalone(imgA_s);
    const GrayImage v3_a2 = V3_test_stage1_standalone(imgA_s);

    const int diff_v0_a = maxAbsGrayDiff(v0_a, v3_a1);
    const int diff_v1_a = maxAbsGrayDiff(v1_a, v3_a1);
    const int diff_det_a = maxAbsGrayDiff(v3_a1, v3_a2);

    const GrayImage v1_b = V1_grayscaleThenBlur(Stage1Input(imgB_s, "B")).getGrayImage();
    const GrayImage v3_b = V3_test_stage1_standalone(imgB_s);
    const int diff_v1_b = maxAbsGrayDiff(v1_b, v3_b);

    std::cout << "  [Real 720p] max_diff_vs_V0(A)=" << diff_v0_a
              << " max_diff_vs_V1(A)=" << diff_v1_a
              << " max_diff_vs_V1(B)=" << diff_v1_b
              << " determinism_diff=" << diff_det_a << "\n";

    V3_ASSERT(diff_v0_a <= 1);
    V3_ASSERT(diff_v1_a <= 1);
    V3_ASSERT(diff_v1_b <= 1);
    V3_ASSERT(diff_det_a == 0);

    std::cout << "  [PASS] Stage 1 Standalone within <= 1 tolerance and 100% deterministic.\n";
}

// =========================================================================
// Group 4: Stage 3 & Stage 4 Standalone (bit-exact 100% vs V1)
// =========================================================================
void assertStage3Exact(const Stage3Output& ref, const Stage3Output& actual) {
    V3_ASSERT(ref.skipped_border_keypoints == actual.skipped_border_keypoints);
    V3_ASSERT(ref.descriptors.size() == actual.descriptors.size());
    for (std::size_t i = 0; i < ref.descriptors.size(); ++i) {
        const auto& a = ref.descriptors[i];
        const auto& b = actual.descriptors[i];
        V3_ASSERT(a.keypoint.x == b.keypoint.x);
        V3_ASSERT(a.keypoint.y == b.keypoint.y);
        V3_ASSERT(a.keypoint.response == b.keypoint.response);
        for (std::size_t w = 0; w < BriefDescriptor::kWordCount; ++w) {
            V3_ASSERT(a.descriptor.words[w] == b.descriptor.words[w]);
        }
    }
}

void assertStage4Exact(const Stage4Output& ref, const Stage4Output& actual) {
    V3_ASSERT(ref.query_count == actual.query_count);
    V3_ASSERT(ref.candidate_count == actual.candidate_count);
    V3_ASSERT(ref.rejected_count == actual.rejected_count);
    V3_ASSERT(ref.matches.size() == actual.matches.size());
    for (std::size_t i = 0; i < ref.matches.size(); ++i) {
        const Match& a = ref.matches[i];
        const Match& b = actual.matches[i];
        V3_ASSERT(a.index_a == b.index_a);
        V3_ASSERT(a.index_b == b.index_b);
        V3_ASSERT(a.distance == b.distance);
        V3_ASSERT(std::memcmp(&a.ratio, &b.ratio, sizeof(float)) == 0);
    }
}

void testGroup4_Stage3AndStage4Standalone(const ColorImage& imgA_s, const ColorImage& imgB_s) {
    std::cout << "[GROUP 4] Stage 3 & Stage 4 V3 Standalone (100% bit-exact vs V1)...\n";

    V0PreprocessingController prep_ctrl;
    const Stage1Output s1_a = prep_ctrl.V0_grayscaleThenBlur(Stage1Input(imgA_s, "A"));
    const Stage1Output s1_b = prep_ctrl.V0_grayscaleThenBlur(Stage1Input(imgB_s, "B"));

    FASTConfig fast_cfg;
    fast_cfg.threshold = 20;
    fast_cfg.consecutive_pixels = 9;
    fast_cfg.use_nms = true;
    fast_cfg.max_keypoints = 5000;
    V0FASTController fast_ctrl(fast_cfg);
    const Stage2Output s2_a = fast_ctrl.V0_keypoint_detection_FAST(Stage2Input(s1_a));
    const Stage2Output s2_b = fast_ctrl.V0_keypoint_detection_FAST(Stage2Input(s1_b));

    BriefConfig brief_cfg;
    brief_cfg.descriptor_bits = 256;
    brief_cfg.patch_radius = 15;
    brief_cfg.pattern_seed = 0x42524945u;

    const Stage3Input s3_in_a(s2_a);
    const Stage3Input s3_in_b(s2_b);

    const Stage3Output s3_v1_a = V1_description_BRIEF(s3_in_a, brief_cfg);
    const Stage3Output s3_v1_b = V1_description_BRIEF(s3_in_b, brief_cfg);
    const Stage3Output s3_v3_a = V3_test_stage3_standalone(s3_in_a, brief_cfg);
    const Stage3Output s3_v3_b = V3_test_stage3_standalone(s3_in_b, brief_cfg);

    assertStage3Exact(s3_v1_a, s3_v3_a);
    assertStage3Exact(s3_v1_b, s3_v3_b);
    std::cout << "  [Stage 3] A=" << s3_v3_a.descriptors.size()
              << " B=" << s3_v3_b.descriptors.size() << " descriptors: 100% bit-exact vs V1.\n";

    const Stage4Input s4_in(s3_v3_a, s3_v3_b, "A", "B");
    for (const bool cc : { false, true }) {
        MatchingConfig match_cfg;
        match_cfg.ratio_threshold = 0.75f;
        match_cfg.max_hamming_distance = 256;
        match_cfg.cross_check = cc;

        const Stage4Output s4_v1 = V1_match(s4_in, match_cfg);
        const Stage4Output s4_v3 = V3_test_stage4_standalone(s4_in, match_cfg);
        assertStage4Exact(s4_v1, s4_v3);
        std::cout << "  [Stage 4 cross_check=" << (cc ? 1 : 0) << "] matches="
                  << s4_v3.matches.size() << ": 100% bit-exact vs V1.\n";
    }
    std::cout << "  [PASS] Stage 3 & Stage 4 Standalone 100% bit-exact.\n";
}

// =========================================================================
// Group 5: End-to-End V3PipelineRunner (determinism, growth, quality, edges)
// =========================================================================
void verifyDeterminismAndTimings(
    const PipelineRunResult& run1,
    const PipelineRunResult& run2,
    const std::string& label
) {
    V3_ASSERT(run1.success);
    V3_ASSERT(run2.success);
    V3_ASSERT(run1.keypoints_left == run2.keypoints_left);
    V3_ASSERT(run1.keypoints_right == run2.keypoints_right);
    V3_ASSERT(run1.raw_matches == run2.raw_matches);
    V3_ASSERT(run1.inliers == run2.inliers);
    V3_ASSERT(std::abs(run1.avg_inlier_error - run2.avg_inlier_error) <= 1e-12);
    for (std::size_t k = 0; k < 9; ++k) {
        V3_ASSERT(run1.homography[k] == run2.homography[k]);
    }
    const ImageDiffMetrics det_diff = compareColorImages(run1.output_image, run2.output_image);
    V3_ASSERT(det_diff.max_abs_diff == 0);

    // Timing invariants: all stages recorded, Stage 6 not double-counted
    const StageTimings& t = run1.timings;
    V3_ASSERT(t.total_kernel_ms > 0.0);
    V3_ASSERT(t.stage1_prep_ms > 0.0);
    V3_ASSERT(t.stage2_fast_ms > 0.0);
    V3_ASSERT(t.stage3_brief_ms > 0.0);
    V3_ASSERT(t.stage4_matching_ms > 0.0);
    V3_ASSERT(t.stage5_homography_ms > 0.0);
    V3_ASSERT(t.stage6_warping_ms > 0.0);
    V3_ASSERT(t.s6_warping_ms > 0.0);
    V3_ASSERT(t.s6_blending_ms > 0.0);
    V3_ASSERT(t.host_device_transfer_ms > 0.0);
    V3_ASSERT(std::abs(t.stage6_warping_ms - (t.s6_canvas_ms + t.s6_warping_ms + t.s6_blending_ms)) < 1e-9);
    V3_ASSERT(t.host_overhead_ms >= 0.0);

    std::cout << "  [" << label << " Determinism] kps=(" << run1.keypoints_left << "," << run1.keypoints_right
              << ") matches=" << run1.raw_matches << " inliers=" << run1.inliers
              << " det_max_px_diff=0 | S6=" << std::fixed << std::setprecision(2)
              << t.stage6_warping_ms << " ms (mask=" << t.s6_warping_ms
              << ", dt+blend=" << t.s6_blending_ms << ") | Total=" << t.total_kernel_ms << " ms\n";
}

bool loadGroundTruthHomography(
    const std::string& left_image_path,
    std::array<double, 9>& out_h_gt
) {
    const std::string needle = "_left_";
    const std::size_t pos = left_image_path.rfind(needle);
    if (pos == std::string::npos) {
        return false;
    }
    std::string json_path = left_image_path;
    json_path.replace(pos, needle.size(), "_pair_");
    const std::size_t ext = json_path.rfind(".jpg");
    if (ext == std::string::npos) {
        return false;
    }
    json_path.replace(ext, 4u, ".json");

    std::ifstream ifs(json_path);
    if (!ifs.is_open()) {
        return false;
    }
    std::ostringstream buf;
    buf << ifs.rdbuf();
    const std::string content = buf.str();

    const std::size_t key_pos = content.find("\"homography_b_to_a\"");
    if (key_pos == std::string::npos) {
        return false;
    }
    const std::size_t start_pos = content.find('[', key_pos);
    if (start_pos == std::string::npos) {
        return false;
    }

    std::vector<double> vals;
    vals.reserve(9);
    std::size_t i = start_pos;
    while (i < content.size() && vals.size() < 9) {
        const char ch = content[i];
        if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+') {
            char* endptr = nullptr;
            const double v = std::strtod(content.c_str() + i, &endptr);
            if (endptr != nullptr && endptr != content.c_str() + i) {
                vals.push_back(v);
                i = static_cast<std::size_t>(endptr - content.c_str());
                continue;
            }
        }
        ++i;
    }
    if (vals.size() != 9) {
        return false;
    }
    for (std::size_t k = 0; k < 9; ++k) {
        out_h_gt[k] = vals[k];
    }
    return true;
}

void verifyQualityAgainstReference(
    const PipelineRunResult& ref,
    const PipelineRunResult& v3,
    int imgB_w,
    int imgB_h,
    const std::array<double, 9>* h_gt,
    const std::string& label
) {
    V3_ASSERT(ref.success && v3.success);
    const double mace_ref = computeHomographyMACE(v3.homography, ref.homography, imgB_w, imgB_h);
    const bool same_canvas =
        (ref.output_image.getWidth() == v3.output_image.getWidth()) &&
        (ref.output_image.getHeight() == v3.output_image.getHeight());
    const ImageDiffMetrics diff = same_canvas
        ? compareColorImages(ref.output_image, v3.output_image)
        : compareColorImagesOverlap(ref.output_image, v3.output_image);

    std::cout << "  [" << label << "] MACE(V3,Ref)=" << std::fixed << std::setprecision(4) << mace_ref
              << " px";
    if (h_gt != nullptr) {
        const double mace_v3_gt = computeHomographyMACE(v3.homography, *h_gt, imgB_w, imgB_h);
        const double mace_ref_gt = computeHomographyMACE(ref.homography, *h_gt, imgB_w, imgB_h);
        std::cout << " | MACE(V3,GT)=" << mace_v3_gt << " px (Ref,GT=" << mace_ref_gt << " px)";
        V3_ASSERT(mace_v3_gt < 10.0);
    }
    std::cout << " | canvas=(" << v3.output_image.getWidth() << "x" << v3.output_image.getHeight()
              << " vs " << ref.output_image.getWidth() << "x" << ref.output_image.getHeight() << ")"
              << " | MAE=" << std::setprecision(3) << diff.mae
              << " | PSNR=" << std::setprecision(2) << diff.psnr << " dB"
              << " | Ref=" << ref.timings.total_kernel_ms
              << " ms vs V3=" << v3.timings.total_kernel_ms << " ms"
              << " (" << (ref.timings.total_kernel_ms / std::max(1e-6, v3.timings.total_kernel_ms)) << "x)\n";

    // Stage 1 V3 (Option 1A FP32+Q8.8) has max_abs_diff <= 1 vs V1/V2, which can shift 1-2 matches
    // and cause unrefined 4-point RANSAC to pick a neighboring consensus H (same effect as V1 vs V0).
    V3_ASSERT(std::abs(v3.keypoints_left - ref.keypoints_left) <= 10);
    V3_ASSERT(std::abs(v3.keypoints_right - ref.keypoints_right) <= 10);
    V3_ASSERT(std::abs(v3.raw_matches - ref.raw_matches) <= 15);
    V3_ASSERT(std::abs(v3.inliers - ref.inliers) <= 15);
    V3_ASSERT(v3.inliers > 50);
    V3_ASSERT(v3.avg_inlier_error < 1.5);
    V3_ASSERT(mace_ref < 10.0);
    V3_ASSERT(std::abs(v3.output_image.getWidth() - ref.output_image.getWidth()) <= 16);
    V3_ASSERT(std::abs(v3.output_image.getHeight() - ref.output_image.getHeight()) <= 16);
    V3_ASSERT(diff.mae < 15.0);
    V3_ASSERT(diff.psnr >= 20.0);
}

void testEdgeCases(V3PipelineRunner& v3) {
    std::cout << "  [Edge Cases] Testing 0x0 empty, 6x6 tiny, 128x128 flat...\n";

    ColorImage empty_img;
    const PipelineRunResult r_empty = v3.run(empty_img, empty_img);
    V3_ASSERT(!r_empty.success);

    ColorImage tiny(6, 6, 120, 120, 120);
    const PipelineRunResult r_tiny = v3.run(tiny, tiny);
    V3_ASSERT(!r_tiny.success);

    ColorImage flat(128, 128, 64, 128, 192);
    const PipelineRunResult r_flat = v3.run(flat, flat);
    V3_ASSERT(!r_flat.success);
    V3_ASSERT(r_flat.keypoints_left == 0);
    V3_ASSERT(r_flat.keypoints_right == 0);

    std::cout << "  [PASS] Edge cases handled cleanly.\n";
}

} // namespace

int main() {
    std::cout << "========================================================================\n";
    std::cout << "           V3 Memory-Optimized CUDA Pipeline Verification Suite         \n";
    std::cout << "========================================================================\n";
    std::cout << "Active GPU: " << getActiveGpuDeviceName() << "\n";
    V3_ASSERT(cudaIsAvailable());

    const auto [small_left, small_right] = findStandardPair("small", "1280x720");
    const auto [med_left, med_right] = findStandardPair("medium", "1920x1080");
    const auto [large_left, large_right] = findStandardPair("large", "3840x2160");
    V3_ASSERT(!small_left.empty() && !small_right.empty());
    std::cout << "Small pair  : " << small_left << "\n";

    ColorImage imgA_s(small_left);
    ColorImage imgB_s(small_right);
    V3_ASSERT(!imgA_s.empty() && !imgB_s.empty());

    V1PipelineRunner v1;
    V2PipelineRunner v2;
    V3PipelineRunner v3;
    V3_ASSERT(v3.getVersionId() == 3);
    V3_ASSERT(v3.getVersionName() == "V3 - Memory-Optimized CUDA (SMEM + Coalesced + Constant)");

    // Run V2 once on Small to obtain a real homography for Group 2 standalone Stage 6 test
    const PipelineRunResult r2_s_warmup = v2.run(imgA_s, imgB_s);
    V3_ASSERT(r2_s_warmup.success);

    // Groups 1..4: Standalone stage exactness / tolerance checks
    testGroup1_Stage6TransposeDT();
    testGroup2_Stage6Standalone(imgA_s, imgB_s, r2_s_warmup.homography);
    testGroup3_Stage1Standalone(imgA_s, imgB_s);
    testGroup4_Stage3AndStage4Standalone(imgA_s, imgB_s);

    // Group 5: End-to-End V3PipelineRunner (determinism, 720p -> 1080p -> 4K growth, quality vs V1/V2, edge cases)
    std::cout << "[GROUP 5] End-to-End V3PipelineRunner (720p -> 1080p -> 4K + Edge Cases)...\n";

    // 5a. Small 1280x720 (compare vs V1, V2, and Ground Truth H_gt)
    std::array<double, 9> h_gt_s{};
    const bool has_gt_s = loadGroundTruthHomography(small_left, h_gt_s);
    (void)v1.run(imgA_s, imgB_s);
    (void)v3.run(imgA_s, imgB_s); // warmup
    const PipelineRunResult r1_s = v1.run(imgA_s, imgB_s);
    const PipelineRunResult r2_s = v2.run(imgA_s, imgB_s);
    const PipelineRunResult r3_s1 = v3.run(imgA_s, imgB_s);
    const PipelineRunResult r3_s2 = v3.run(imgA_s, imgB_s);
    verifyDeterminismAndTimings(r3_s1, r3_s2, "Small-720p");
    verifyQualityAgainstReference(r1_s, r3_s1, imgB_s.getWidth(), imgB_s.getHeight(),
                                  has_gt_s ? &h_gt_s : nullptr, "Small V3 vs V1");
    verifyQualityAgainstReference(r2_s, r3_s1, imgB_s.getWidth(), imgB_s.getHeight(),
                                  has_gt_s ? &h_gt_s : nullptr, "Small V3 vs V2");

    // 5b. Medium 1920x1080 (dynamic workspace growth 720p -> 1080p on same V3PipelineRunner)
    if (!med_left.empty() && !med_right.empty()) {
        std::cout << "Medium pair : " << med_left << "\n";
        ColorImage imgA_m(med_left);
        ColorImage imgB_m(med_right);
        V3_ASSERT(!imgA_m.empty() && !imgB_m.empty());
        std::array<double, 9> h_gt_m{};
        const bool has_gt_m = loadGroundTruthHomography(med_left, h_gt_m);

        (void)v2.run(imgA_m, imgB_m);
        (void)v3.run(imgA_m, imgB_m); // grows workspace from 720p -> 1080p
        const PipelineRunResult r2_m = v2.run(imgA_m, imgB_m);
        const PipelineRunResult r3_m1 = v3.run(imgA_m, imgB_m);
        const PipelineRunResult r3_m2 = v3.run(imgA_m, imgB_m);
        verifyDeterminismAndTimings(r3_m1, r3_m2, "Medium-1080p");
        verifyQualityAgainstReference(r2_m, r3_m1, imgB_m.getWidth(), imgB_m.getHeight(),
                                      has_gt_m ? &h_gt_m : nullptr, "Medium V3 vs V2");
    }

    // 5c. Large 3840x2160 (dynamic workspace growth 1080p -> 4K on same V3PipelineRunner)
    if (!large_left.empty() && !large_right.empty()) {
        std::cout << "Large pair  : " << large_left << "\n";
        ColorImage imgA_l(large_left);
        ColorImage imgB_l(large_right);
        V3_ASSERT(!imgA_l.empty() && !imgB_l.empty());
        std::array<double, 9> h_gt_l{};
        const bool has_gt_l = loadGroundTruthHomography(large_left, h_gt_l);

        (void)v2.run(imgA_l, imgB_l);
        (void)v3.run(imgA_l, imgB_l); // grows workspace from 1080p -> 4K
        const PipelineRunResult r2_l = v2.run(imgA_l, imgB_l);
        const PipelineRunResult r3_l1 = v3.run(imgA_l, imgB_l);
        const PipelineRunResult r3_l2 = v3.run(imgA_l, imgB_l);
        verifyDeterminismAndTimings(r3_l1, r3_l2, "Large-4K");
        verifyQualityAgainstReference(r2_l, r3_l1, imgB_l.getWidth(), imgB_l.getHeight(),
                                      has_gt_l ? &h_gt_l : nullptr, "Large V3 vs V2");
    }

    // 5d. Edge cases on the same reused workspace
    testEdgeCases(v3);

    std::cout << "\n========================================================================\n";
    std::cout << "ALL 5 GROUPS OF V3 PIPELINE VERIFICATION TESTS PASSED!\n";
    std::cout << "========================================================================\n";
    return 0;
}
