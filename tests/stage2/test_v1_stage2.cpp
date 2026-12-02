/**
 * @file test_v1_stage2.cpp
 * @brief Exactness tests, determinism checks, and multi-resolution benchmark for Stage 2 V1 (Basic CUDA) vs V0 (CPU).
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-01
 */

#include "V0-FAST.hpp"
#include "V0-preprocessing.hpp"
#include "V1-FAST.hpp"
#include "cuda_device_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

using PixelCoord = std::pair<int, int>;

bool sameFloatBits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

/**
 * @brief Verifies strict Bitonic Sort output order: (response DESC, y ASC, x ASC).
 */
void assertDeterministicOrder(const std::vector<Keypoint>& kps, const std::string& context) {
    for (std::size_t i = 1; i < kps.size(); ++i) {
        const Keypoint& prev = kps[i - 1];
        const Keypoint& curr = kps[i];
        const bool ok =
            (prev.response > curr.response) ||
            (prev.response == curr.response && prev.y < curr.y) ||
            (prev.response == curr.response && prev.y == curr.y && prev.x < curr.x);
        if (!ok) {
            std::ostringstream oss;
            oss << "[" << context << "] Non-deterministic/unsorted order at index " << i
                << ": prev=(" << prev.x << "," << prev.y << "," << prev.response << ")"
                << " curr=(" << curr.x << "," << curr.y << "," << curr.response << ")";
            throw std::runtime_error(oss.str());
        }
    }
}

/**
 * @brief Verifies two V1 outputs are 100% bit-for-bit identical in count, order, coordinates, and responses.
 */
void assertIdenticalRuns(const Stage2Output& r1, const Stage2Output& r2, const std::string& context) {
    const auto& k1 = r1.getKeypoints();
    const auto& k2 = r2.getKeypoints();
    if (k1.size() != k2.size()) {
        std::ostringstream oss;
        oss << "[" << context << "] Determinism count mismatch: run1=" << k1.size() << " vs run2=" << k2.size();
        throw std::runtime_error(oss.str());
    }
    for (std::size_t i = 0; i < k1.size(); ++i) {
        if (!sameFloatBits(k1[i].x, k2[i].x) ||
            !sameFloatBits(k1[i].y, k2[i].y) ||
            !sameFloatBits(k1[i].response, k2[i].response)) {
            std::ostringstream oss;
            oss << "[" << context << "] Determinism mismatch at index " << i
                << ": run1=(" << k1[i].x << "," << k1[i].y << "," << k1[i].response << ")"
                << " vs run2=(" << k2[i].x << "," << k2[i].y << "," << k2[i].response << ")";
            throw std::runtime_error(oss.str());
        }
    }
}

/**
 * @brief Compares V1 keypoints against V0 keypoints.
 *
 * - When no Top-K truncation occurs: requires 100% exact set and bit-for-bit response match.
 * - When Top-K truncation occurs: requires 100% exact match for all keypoints strictly above the
 *   cutoff response (where V0 partial_sort is unambiguous) AND >= min_overlap_pct overall overlap.
 *
 * @return Overlap percentage in [0.0, 100.0].
 */
double verifyAgainstV0(
    const Stage2Output& v0_out,
    const Stage2Output& v1_out,
    int max_keypoints,
    double min_overlap_pct,
    const std::string& context
) {
    const auto& k0 = v0_out.getKeypoints();
    const auto& k1 = v1_out.getKeypoints();

    assertDeterministicOrder(k1, context);

    if (k0.size() != k1.size()) {
        std::ostringstream oss;
        oss << "[" << context << "] Keypoint count mismatch: V0=" << k0.size() << " vs V1=" << k1.size();
        throw std::runtime_error(oss.str());
    }
    if (k0.empty()) {
        return 100.0;
    }

    std::map<PixelCoord, float> map0;
    std::map<PixelCoord, float> map1;
    for (const auto& kp : k0) {
        map0[{ static_cast<int>(kp.x), static_cast<int>(kp.y) }] = kp.response;
    }
    for (const auto& kp : k1) {
        map1[{ static_cast<int>(kp.x), static_cast<int>(kp.y) }] = kp.response;
    }

    const bool truncated = (max_keypoints > 0 && static_cast<int>(k0.size()) == max_keypoints);

    // Every shared coordinate must have the exact same bit-for-bit FAST response score
    std::size_t matched = 0;
    for (const auto& entry : map1) {
        auto it = map0.find(entry.first);
        if (it != map0.end()) {
            if (!sameFloatBits(it->second, entry.second)) {
                std::ostringstream oss;
                oss << "[" << context << "] Score mismatch at (" << entry.first.first << ","
                    << entry.first.second << "): V0=" << it->second << " vs V1=" << entry.second;
                throw std::runtime_error(oss.str());
            }
            ++matched;
        }
    }

    if (!truncated) {
        if (matched != map0.size() || map0.size() != map1.size()) {
            std::ostringstream oss;
            oss << "[" << context << "] Expected 100% exact set match when untruncated, got "
                << matched << "/" << map0.size();
            throw std::runtime_error(oss.str());
        }
        return 100.0;
    }

    // Truncated Top-K: cutoff score must match and every strictly-above-cutoff keypoint must match 100%
    const float cutoff_v1 = k1.back().response;
    float cutoff_v0 = k0.front().response;
    for (const auto& kp : k0) {
        if (kp.response < cutoff_v0) {
            cutoff_v0 = kp.response;
        }
    }
    if (!sameFloatBits(cutoff_v0, cutoff_v1)) {
        std::ostringstream oss;
        oss << "[" << context << "] Top-K cutoff score mismatch: V0=" << cutoff_v0 << " vs V1=" << cutoff_v1;
        throw std::runtime_error(oss.str());
    }

    for (const auto& entry : map0) {
        if (entry.second > cutoff_v0) {
            auto it = map1.find(entry.first);
            if (it == map1.end() || !sameFloatBits(it->second, entry.second)) {
                std::ostringstream oss;
                oss << "[" << context << "] Missing strictly-above-cutoff keypoint ("
                    << entry.first.first << "," << entry.first.second << ") score=" << entry.second;
                throw std::runtime_error(oss.str());
            }
        }
    }

    const double overlap_pct = 100.0 * static_cast<double>(matched) / static_cast<double>(k0.size());
    if (overlap_pct < min_overlap_pct) {
        std::ostringstream oss;
        oss << "[" << context << "] Top-K overlap too low: " << std::fixed << std::setprecision(2)
            << overlap_pct << "% < " << min_overlap_pct << "%";
        throw std::runtime_error(oss.str());
    }
    return overlap_pct;
}

GrayImage makeSyntheticTexturedImage(int width, int height) {
    GrayImage img(width, height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            // Mix of sharp blocks, diagonal edges, and pseudo-random texture to produce rich FAST corners
            const int block = (((x / 11) ^ (y / 13)) & 1) ? 180 : 40;
            const int ripple = ((x * 37 + y * 53 + (x ^ y) * 19 + ((x * y) % 97)) & 0x7F);
            const int val = (block + ripple) & 0xFF;
            img.at(x, y) = static_cast<std::uint8_t>(val);
        }
    }
    return img;
}

void testEdgeCases() {
    FASTConfig cfg;

    // 1. Empty image
    {
        Stage2Input in(GrayImage(), "empty");
        V0FASTController v0(cfg);
        double transfer_ms = 0.0;
        FASTTiming timing{};
        const Stage2Output out_v0 = v0.V0_keypoint_detection_FAST(in);
        const Stage2Output out_v1 = V1_keypoint_detection_FAST(in, cfg, &timing, &transfer_ms);
        require(out_v0.getKeypointCount() == 0 && out_v1.getKeypointCount() == 0, "Empty image should yield 0 kps");
        require(transfer_ms == 0.0, "Empty image should incur 0 transfer_ms");
    }

    // 2. Tiny image (6x6 < 7x7)
    {
        GrayImage tiny(6, 6, 128);
        Stage2Input in(tiny, "tiny_6x6");
        V0FASTController v0(cfg);
        const Stage2Output out_v0 = v0.V0_keypoint_detection_FAST(in);
        const Stage2Output out_v1 = V1_keypoint_detection_FAST(in, cfg);
        require(out_v0.getKeypointCount() == 0 && out_v1.getKeypointCount() == 0, "6x6 image should yield 0 kps");
    }

    // 3. Minimal 7x7 image with a single bright corner at (3, 3)
    {
        GrayImage img7(7, 7, 220);
        img7.at(3, 3) = 40;
        Stage2Input in(img7, "minimal_7x7_bright");
        V0FASTController v0(cfg);
        const Stage2Output out_v0 = v0.V0_keypoint_detection_FAST(in);
        const Stage2Output out_v1 = V1_keypoint_detection_FAST(in, cfg);
        verifyAgainstV0(out_v0, out_v1, cfg.max_keypoints, 100.0, "Minimal7x7Bright");
        require(out_v1.getKeypointCount() == 1, "Expected exactly 1 corner at (3,3)");
    }

    // 4. Minimal 7x7 image with a single dark corner at (3, 3)
    {
        GrayImage img7(7, 7, 20);
        img7.at(3, 3) = 200;
        Stage2Input in(img7, "minimal_7x7_dark");
        V0FASTController v0(cfg);
        const Stage2Output out_v0 = v0.V0_keypoint_detection_FAST(in);
        const Stage2Output out_v1 = V1_keypoint_detection_FAST(in, cfg);
        verifyAgainstV0(out_v0, out_v1, cfg.max_keypoints, 100.0, "Minimal7x7Dark");
        require(out_v1.getKeypointCount() == 1, "Expected exactly 1 dark corner at (3,3)");
    }

    // 5. Flat uniform image (0 corners)
    {
        GrayImage flat(128, 96, 100);
        Stage2Input in(flat, "flat");
        V0FASTController v0(cfg);
        const Stage2Output out_v0 = v0.V0_keypoint_detection_FAST(in);
        const Stage2Output out_v1 = V1_keypoint_detection_FAST(in, cfg);
        require(out_v0.getKeypointCount() == 0 && out_v1.getKeypointCount() == 0, "Flat image should yield 0 kps");
    }

    // 6. Non-multiple-of-16 image dimensions (bounds-check stress test)
    {
        GrayImage odd = makeSyntheticTexturedImage(131, 97);
        Stage2Input in(odd, "odd_131x97");
        FASTConfig unlimited = cfg;
        unlimited.max_keypoints = -1;
        V0FASTController v0(unlimited);
        const Stage2Output out_v0 = v0.V0_keypoint_detection_FAST(in);
        const Stage2Output out_v1 = V1_keypoint_detection_FAST(in, unlimited);
        verifyAgainstV0(out_v0, out_v1, unlimited.max_keypoints, 100.0, "Odd131x97");
    }

    std::cout << "[PASS] testEdgeCases (empty, 6x6, 7x7 bright/dark, flat, 131x97)\n";
}

void testSyntheticExactAndNoNms() {
    GrayImage img = makeSyntheticTexturedImage(320, 240);
    Stage2Input in(img, "synthetic_320x240");

    // A. NMS radius = 3, unlimited -> 100% exact
    {
        FASTConfig cfg;
        cfg.use_nms = true;
        cfg.nms_radius = 3;
        cfg.max_keypoints = -1;
        V0FASTController v0(cfg);
        const Stage2Output out_v0 = v0.V0_keypoint_detection_FAST(in);
        const Stage2Output out_v1 = V1_keypoint_detection_FAST(in, cfg);
        verifyAgainstV0(out_v0, out_v1, cfg.max_keypoints, 100.0, "SyntheticNMS3Unlimited");
        require(out_v1.getKeypointCount() > 100, "Expected rich synthetic corners");
    }

    // B. NMS radius = 1, unlimited -> 100% exact
    {
        FASTConfig cfg;
        cfg.use_nms = true;
        cfg.nms_radius = 1;
        cfg.max_keypoints = -1;
        V0FASTController v0(cfg);
        const Stage2Output out_v0 = v0.V0_keypoint_detection_FAST(in);
        const Stage2Output out_v1 = V1_keypoint_detection_FAST(in, cfg);
        verifyAgainstV0(out_v0, out_v1, cfg.max_keypoints, 100.0, "SyntheticNMS1Unlimited");
    }

    // C. use_nms = false, unlimited -> 100% exact (also stresses Bitonic Sort on large raw corner array)
    {
        FASTConfig cfg;
        cfg.use_nms = false;
        cfg.max_keypoints = -1;
        V0FASTController v0(cfg);
        const Stage2Output out_v0 = v0.V0_keypoint_detection_FAST(in);
        const Stage2Output out_v1 = V1_keypoint_detection_FAST(in, cfg);
        verifyAgainstV0(out_v0, out_v1, cfg.max_keypoints, 100.0, "SyntheticNoNmsUnlimited");
        require(out_v1.getKeypointCount() > 500, "Expected many raw corners without NMS");
    }

    // D. Truncated Top-K (max_keypoints = 250) with NMS
    {
        FASTConfig cfg;
        cfg.use_nms = true;
        cfg.nms_radius = 3;
        cfg.max_keypoints = 250;
        V0FASTController v0(cfg);
        const Stage2Output out_v0 = v0.V0_keypoint_detection_FAST(in);
        const Stage2Output out_v1 = V1_keypoint_detection_FAST(in, cfg);
        verifyAgainstV0(out_v0, out_v1, cfg.max_keypoints, 99.0, "SyntheticTop250");
    }

    // E. FAST-12 (consecutive_pixels = 12)
    {
        FASTConfig cfg;
        cfg.consecutive_pixels = 12;
        cfg.use_nms = true;
        cfg.nms_radius = 3;
        cfg.max_keypoints = -1;
        V0FASTController v0(cfg);
        const Stage2Output out_v0 = v0.V0_keypoint_detection_FAST(in);
        const Stage2Output out_v1 = V1_keypoint_detection_FAST(in, cfg);
        verifyAgainstV0(out_v0, out_v1, cfg.max_keypoints, 100.0, "SyntheticFAST12");
    }

    std::cout << "[PASS] testSyntheticExactAndNoNms (NMS r=3/r=1, use_nms=false, Top-250, FAST-12)\n";
}

void testDeterminismAndController() {
    GrayImage img = makeSyntheticTexturedImage(320, 240);
    Stage2Input in(img, "determinism");

    // 1. Two consecutive runs with NMS enabled
    {
        FASTConfig cfg;
        cfg.use_nms = true;
        cfg.nms_radius = 3;
        cfg.max_keypoints = 500;
        const Stage2Output r1 = V1_keypoint_detection_FAST(in, cfg);
        const Stage2Output r2 = V1_keypoint_detection_FAST(in, cfg);
        assertIdenticalRuns(r1, r2, "DeterminismNMS");
    }

    // 2. Two consecutive runs with NMS disabled
    {
        FASTConfig cfg;
        cfg.use_nms = false;
        cfg.max_keypoints = 500;
        const Stage2Output r1 = V1_keypoint_detection_FAST(in, cfg);
        const Stage2Output r2 = V1_keypoint_detection_FAST(in, cfg);
        assertIdenticalRuns(r1, r2, "DeterminismNoNMS");
    }

    // 3. Stage1Output compatibility overload + V1FASTController Service contract
    {
        FASTConfig cfg;
        cfg.max_keypoints = 500;
        Stage1Output s1_out(img, "from_stage1");
        const Stage2Output via_s1 = V1_keypoint_detection_FAST(s1_out, cfg);

        V1FASTController ctrl(cfg);
        require(ctrl.getName() == "V1FASTController", "Unexpected controller name");
        std::unique_ptr<Output> raw_out(ctrl.execute(&in));
        require(raw_out != nullptr, "V1FASTController::execute returned null");
        const auto* s2_out = dynamic_cast<const Stage2Output*>(raw_out.get());
        require(s2_out != nullptr, "V1FASTController::execute returned wrong type");
        assertIdenticalRuns(via_s1, *s2_out, "ControllerVsOverload");

        const double t1 = ctrl.getStageTotalTime();
        require(t1 > 0.0, "Expected positive V1FASTController execution time");
        (void)ctrl.V1_keypoint_detection_FAST(in);
        require(ctrl.getStageTotalTime() > t1, "Expected cumulative timing across calls");
        ctrl.resetTiming();
        require(ctrl.getStageTotalTime() == 0.0 && ctrl.getTransferTime() == 0.0, "Expected resetTiming() to zero counters");
    }

    std::cout << "[PASS] testDeterminismAndController (100% bit-identical across runs + Service contract)\n";
}

struct ResolutionBenchSpec {
    std::string name;
    std::string suffix;
};

void runRealDatasetVerificationAndBenchmark() {
    fs::path dataset_root;
    if (fs::exists("datasets/processed/small/standard")) {
        dataset_root = fs::path("datasets/processed");
    } else if (fs::exists("data/processed/small/standard")) {
        dataset_root = fs::path("data/processed");
    } else {
        std::cout << "[SKIP] Neither datasets/processed/ nor data/processed/ found; skipping real-image benchmark.\n";
        return;
    }

    const std::vector<ResolutionBenchSpec> resolutions = {
        { "small",  "1280x720" },
        { "medium", "1920x1080" },
        { "large",  "3840x2160" }
    };

    FASTConfig fast_cfg;
    fast_cfg.threshold = 20;
    fast_cfg.consecutive_pixels = 9;
    fast_cfg.use_nms = true;
    fast_cfg.nms_radius = 3;
    fast_cfg.max_keypoints = 5000;

    constexpr int kTimedRuns = 5;

    std::cout << "\n========================================================================\n";
    std::cout << " Stage 2 V1 (Basic CUDA) vs V0 (CPU) - Real Dataset Verification & Bench\n";
    std::cout << " GPU: " << getActiveGpuDeviceName() << "\n";
    std::cout << " Dataset: " << dataset_root.string() << "\n";
    std::cout << " Protocol: 1 warmup + " << kTimedRuns << " timed runs per pair (left + right)\n";
    std::cout << "========================================================================\n";

    V0PreprocessingController prep;
    int total_pairs = 0;

    for (const auto& res : resolutions) {
        const fs::path dir = dataset_root / res.name / "standard";
        if (!fs::exists(dir)) {
            continue;
        }

        std::vector<fs::path> left_files;
        for (const auto& entry : fs::directory_iterator(dir)) {
            const std::string fname = entry.path().filename().string();
            if (fname.find("_left_" + res.suffix + ".jpg") != std::string::npos) {
                left_files.push_back(entry.path());
            }
        }
        std::sort(left_files.begin(), left_files.end());

        double sum_v0_ms = 0.0;
        double sum_v1_kernel_ms = 0.0;
        double sum_v1_score_ms = 0.0;
        double sum_v1_nms_ms = 0.0;
        double sum_v1_topk_ms = 0.0;
        double sum_v1_transfer_ms = 0.0;
        double min_overlap_pct = 100.0;
        int pair_count = 0;

        for (const auto& left_path : left_files) {
            std::string right_str = left_path.string();
            const std::size_t pos = right_str.rfind("_left_");
            if (pos == std::string::npos) {
                continue;
            }
            right_str.replace(pos, 6, "_right_");
            if (!fs::exists(right_str)) {
                continue;
            }

            ColorImage img_a;
            ColorImage img_b;
            require(img_a.load(left_path.string()), "Failed to load " + left_path.string());
            require(img_b.load(right_str), "Failed to load " + right_str);

            const Stage1Output s1_a = prep.V0_grayscaleThenBlur(Stage1Input(img_a, "A"));
            const Stage1Output s1_b = prep.V0_grayscaleThenBlur(Stage1Input(img_b, "B"));
            const Stage2Input s2_a(s1_a);
            const Stage2Input s2_b(s1_b);

            // Exactness & determinism check against V0 on both left and right images
            V0FASTController v0_ctrl(fast_cfg);
            const Stage2Output v0_a = v0_ctrl.V0_keypoint_detection_FAST(s2_a);
            const Stage2Output v0_b = v0_ctrl.V0_keypoint_detection_FAST(s2_b);

            const Stage2Output v1_a1 = V1_keypoint_detection_FAST(s2_a, fast_cfg);
            const Stage2Output v1_a2 = V1_keypoint_detection_FAST(s2_a, fast_cfg);
            const Stage2Output v1_b1 = V1_keypoint_detection_FAST(s2_b, fast_cfg);
            const Stage2Output v1_b2 = V1_keypoint_detection_FAST(s2_b, fast_cfg);

            const std::string tag = res.name + "/" + left_path.filename().string();
            assertIdenticalRuns(v1_a1, v1_a2, tag + " [A]");
            assertIdenticalRuns(v1_b1, v1_b2, tag + " [B]");

            const double ov_a = verifyAgainstV0(v0_a, v1_a1, fast_cfg.max_keypoints, 99.0, tag + " [A]");
            const double ov_b = verifyAgainstV0(v0_b, v1_b1, fast_cfg.max_keypoints, 99.0, tag + " [B]");
            min_overlap_pct = std::min(min_overlap_pct, std::min(ov_a, ov_b));

            // Warmup (1 run each)
            v0_ctrl.resetTiming();
            (void)v0_ctrl.V0_keypoint_detection_FAST(s2_a);
            (void)v0_ctrl.V0_keypoint_detection_FAST(s2_b);
            (void)V1_keypoint_detection_FAST(s2_a, fast_cfg);
            (void)V1_keypoint_detection_FAST(s2_b, fast_cfg);

            // Timed runs (kTimedRuns per pair, sum of left + right)
            v0_ctrl.resetTiming();
            double pair_v1_kernel = 0.0;
            double pair_v1_score = 0.0;
            double pair_v1_nms = 0.0;
            double pair_v1_topk = 0.0;
            double pair_v1_transfer = 0.0;

            for (int r = 0; r < kTimedRuns; ++r) {
                (void)v0_ctrl.V0_keypoint_detection_FAST(s2_a);
                (void)v0_ctrl.V0_keypoint_detection_FAST(s2_b);

                FASTTiming ta{};
                FASTTiming tb{};
                double xfer = 0.0;
                (void)V1_keypoint_detection_FAST(s2_a, fast_cfg, &ta, &xfer);
                (void)V1_keypoint_detection_FAST(s2_b, fast_cfg, &tb, &xfer);

                pair_v1_kernel += ta.stage_total_time_ms + tb.stage_total_time_ms;
                pair_v1_score += ta.score_calculation_time_ms + tb.score_calculation_time_ms;
                pair_v1_nms += ta.nms_time_ms + tb.nms_time_ms;
                pair_v1_topk += ta.topk_selection_time_ms + tb.topk_selection_time_ms;
                pair_v1_transfer += xfer;
            }

            sum_v0_ms += v0_ctrl.getStageTotalTime() / static_cast<double>(kTimedRuns);
            sum_v1_kernel_ms += pair_v1_kernel / static_cast<double>(kTimedRuns);
            sum_v1_score_ms += pair_v1_score / static_cast<double>(kTimedRuns);
            sum_v1_nms_ms += pair_v1_nms / static_cast<double>(kTimedRuns);
            sum_v1_topk_ms += pair_v1_topk / static_cast<double>(kTimedRuns);
            sum_v1_transfer_ms += pair_v1_transfer / static_cast<double>(kTimedRuns);
            ++pair_count;
            ++total_pairs;
        }

        if (pair_count > 0) {
            const double avg_v0 = sum_v0_ms / static_cast<double>(pair_count);
            const double avg_v1_k = sum_v1_kernel_ms / static_cast<double>(pair_count);
            const double avg_v1_s = sum_v1_score_ms / static_cast<double>(pair_count);
            const double avg_v1_n = sum_v1_nms_ms / static_cast<double>(pair_count);
            const double avg_v1_t = sum_v1_topk_ms / static_cast<double>(pair_count);
            const double avg_v1_x = sum_v1_transfer_ms / static_cast<double>(pair_count);
            const double speedup_kernel = avg_v0 / std::max(1e-6, avg_v1_k);
            const double speedup_total = avg_v0 / std::max(1e-6, avg_v1_k + avg_v1_x);

            std::cout << std::fixed << std::setprecision(2)
                      << "  [" << std::left << std::setw(6) << res.name << " " << res.suffix << "] "
                      << "pairs=" << pair_count
                      << " | min_overlap=" << min_overlap_pct << "%"
                      << " | V0=" << avg_v0 << " ms"
                      << " | V1_kernel=" << avg_v1_k << " ms"
                      << " (score=" << avg_v1_s << ", nms=" << avg_v1_n << ", bitonic=" << avg_v1_t << ")"
                      << " | transfer=" << avg_v1_x << " ms"
                      << " | speedup(kernel)=" << speedup_kernel << "x"
                      << " | speedup(kernel+xfer)=" << speedup_total << "x\n";
        }
    }

    require(total_pairs > 0, "No real dataset image pairs were found for verification");
    std::cout << "[PASS] runRealDatasetVerificationAndBenchmark (" << total_pairs
              << " pairs verified >= 99% overlap + 100% deterministic)\n";
}

} // namespace

int main() {
    try {
        if (!cudaIsAvailable()) {
            std::cerr << "[FAIL] CUDA device not available.\n";
            return 1;
        }
        std::cout << "Running Stage 2 V1 (Basic CUDA) test suite on: " << getActiveGpuDeviceName() << "\n";
        testEdgeCases();
        testSyntheticExactAndNoNms();
        testDeterminismAndController();
        runRealDatasetVerificationAndBenchmark();
        std::cout << "\nALL STAGE 2 V1 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] " << ex.what() << "\n";
        return 1;
    }
}
