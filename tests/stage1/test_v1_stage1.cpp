/**
 * @file test_v1_stage1.cpp
 * @brief Exactness tests (|V1 - V0| <= 1), determinism checks, and multi-resolution benchmark for Stage 1 V1 (Basic CUDA).
 * @authors Nguyễn Tấn Hùng (23122007)
 * @date 2026-12-01
 */

#include "V0-preprocessing.hpp"
#include "V1-preprocessing.hpp"
#include "cuda_device_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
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

int maxAbsDiff(const GrayImage& a, const GrayImage& b, const std::string& context) {
    if (a.getWidth() != b.getWidth() || a.getHeight() != b.getHeight()) {
        std::ostringstream oss;
        oss << "[" << context << "] Dimension mismatch: "
            << a.getWidth() << "x" << a.getHeight()
            << " vs " << b.getWidth() << "x" << b.getHeight();
        throw std::runtime_error(oss.str());
    }

    int max_diff = 0;
    for (int y = 0; y < a.getHeight(); ++y) {
        for (int x = 0; x < a.getWidth(); ++x) {
            const int va = static_cast<int>(a.at(x, y));
            const int vb = static_cast<int>(b.at(x, y));
            const int diff = std::abs(va - vb);
            if (diff > max_diff) {
                max_diff = diff;
            }
        }
    }
    return max_diff;
}

void assertWithinTolerance(
    const Stage1Output& v0,
    const Stage1Output& v1,
    int max_allowed_diff,
    const std::string& context
) {
    require(
        v0.getImageId() == v1.getImageId(),
        "[" + context + "] imageId mismatch: '" + v0.getImageId() + "' vs '" + v1.getImageId() + "'"
    );
    const int diff = maxAbsDiff(v0.getGrayImage(), v1.getGrayImage(), context);
    if (diff > max_allowed_diff) {
        std::ostringstream oss;
        oss << "[" << context << "] Pixel diff exceeded tolerance: max_diff=" << diff
            << " (allowed <= " << max_allowed_diff << ")";
        throw std::runtime_error(oss.str());
    }
}

ColorImage makeSyntheticColorImage(int width, int height) {
    ColorImage img(width, height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::uint8_t r = static_cast<std::uint8_t>((x * 37 + y * 13 + 17) % 256);
            const std::uint8_t g = static_cast<std::uint8_t>((x * 19 + y * 43 + 73) % 256);
            const std::uint8_t b = static_cast<std::uint8_t>((x * 59 + y * 29 + 191) % 256);
            img.setPixel(x, y, r, g, b);
        }
    }
    return img;
}

void testEdgeAndSmallImages() {
    // 1. Empty 0x0 image across all 5 V1 functions
    {
        ColorImage empty_color;
        Stage1Input empty_in(empty_color, "empty_id");
        Stage1Output empty_gray_out(GrayImage(), "empty_gray_id");

        const Stage1Output r1 = V1_grayscale(empty_in);
        const Stage1Output r2 = V1_blur(empty_gray_out);
        const Stage1Output r3 = V1_blur(empty_in);
        const Stage1Output r4 = V1_grayscaleThenBlur(empty_in);
        const Stage1Output r5 = V1_blurThenGrayscale(empty_in);

        require(r1.getGrayImage().empty() && r1.getImageId() == "empty_id", "Empty V1_grayscale failed");
        require(r2.getGrayImage().empty() && r2.getImageId() == "empty_gray_id", "Empty V1_blur(Stage1Output) failed");
        require(r3.getGrayImage().empty() && r3.getImageId() == "empty_id", "Empty V1_blur(Stage1Input) failed");
        require(r4.getGrayImage().empty() && r4.getImageId() == "empty_id", "Empty V1_grayscaleThenBlur failed");
        require(r5.getGrayImage().empty() && r5.getImageId() == "empty_id", "Empty V1_blurThenGrayscale failed");
    }

    // 2. Tiny, 1D, and non-multiple-of-16 boundary dimensions
    const std::vector<std::pair<int, int>> sizes = {
        { 1, 1 },
        { 2, 2 },
        { 3, 3 },
        { 5, 5 },
        { 1, 7 },
        { 7, 1 },
        { 17, 13 }
    };

    V0PreprocessingController v0_ctrl;
    for (const auto& sz : sizes) {
        const int w = sz.first;
        const int h = sz.second;
        const std::string tag = std::to_string(w) + "x" + std::to_string(h);
        const ColorImage color_img = makeSyntheticColorImage(w, h);
        const Stage1Input input(color_img, "edge_" + tag);

        const Stage1Output v0_gray = v0_ctrl.V0_grayscale(input);
        const Stage1Output v1_gray = V1_grayscale(input);
        assertWithinTolerance(v0_gray, v1_gray, 0, tag + "/grayscale");

        const Stage1Output v0_blur_g = v0_ctrl.V0_blur(v0_gray);
        const Stage1Output v1_blur_g = V1_blur(v0_gray);
        assertWithinTolerance(v0_blur_g, v1_blur_g, 1, tag + "/blur_gray");

        const Stage1Output v0_gtb = v0_ctrl.V0_grayscaleThenBlur(input);
        const Stage1Output v1_gtb = V1_grayscaleThenBlur(input);
        assertWithinTolerance(v0_gtb, v1_gtb, 1, tag + "/grayscaleThenBlur");

        const Stage1Output v0_blur_c = v0_ctrl.V0_blur(input);
        const Stage1Output v1_blur_c = V1_blur(input);
        assertWithinTolerance(v0_blur_c, v1_blur_c, 1, tag + "/blur_color");

        const Stage1Output v0_btg = v0_ctrl.V0_blurThenGrayscale(input);
        const Stage1Output v1_btg = V1_blurThenGrayscale(input);
        assertWithinTolerance(v0_btg, v1_btg, 1, tag + "/blurThenGrayscale");
    }

    std::cout << "[PASS] testEdgeAndSmallImages (0x0, 1x1, 2x2, 3x3, 5x5, 1x7, 7x1, 17x13)\n";
}

void testFormulaAndInvariants() {
    V0PreprocessingController v0_ctrl;

    // 1. ITU-R BT.601 primary colors & mixed values
    {
        ColorImage rgb(6, 1);
        rgb.setPixel(0, 0, 0, 0, 0);
        rgb.setPixel(1, 0, 255, 255, 255);
        rgb.setPixel(2, 0, 255, 0, 0);
        rgb.setPixel(3, 0, 0, 255, 0);
        rgb.setPixel(4, 0, 0, 0, 255);
        rgb.setPixel(5, 0, 128, 64, 32);

        const Stage1Input in(rgb, "bt601");
        const Stage1Output v0 = v0_ctrl.V0_grayscale(in);
        const Stage1Output v1 = V1_grayscale(in);
        assertWithinTolerance(v0, v1, 0, "bt601_exact");
    }

    // 2. Constant grayscale image: kernel normalization must preserve exact constant
    {
        GrayImage constant_img(32, 24, 123);
        const Stage1Output in(constant_img, "const_123");
        const Stage1Output v1 = V1_blur(in);
        const GrayImage& out = v1.getGrayImage();
        for (int y = 0; y < out.getHeight(); ++y) {
            for (int x = 0; x < out.getWidth(); ++x) {
                require(out.at(x, y) == 123, "Constant image blur drifted from 123");
            }
        }
    }

    // 3. Checkerboard + corner/center impulses on 64x48
    {
        ColorImage pattern(64, 48);
        for (int y = 0; y < 48; ++y) {
            for (int x = 0; x < 64; ++x) {
                const std::uint8_t val = ((x + y) % 2 == 0) ? 240 : 15;
                pattern.setPixel(x, y, val, static_cast<std::uint8_t>(255 - val), static_cast<std::uint8_t>((x * 4) % 256));
            }
        }
        pattern.setPixel(0, 0, 255, 255, 255);
        pattern.setPixel(63, 47, 0, 0, 0);
        pattern.setPixel(32, 24, 255, 0, 128);

        const Stage1Input in(pattern, "checker_impulse");
        assertWithinTolerance(v0_ctrl.V0_grayscale(in), V1_grayscale(in), 0, "checker_gray");
        assertWithinTolerance(v0_ctrl.V0_grayscaleThenBlur(in), V1_grayscaleThenBlur(in), 1, "checker_gtb");
        assertWithinTolerance(v0_ctrl.V0_blurThenGrayscale(in), V1_blurThenGrayscale(in), 1, "checker_btg");
    }

    std::cout << "[PASS] testFormulaAndInvariants (BT.601 exact, constant invariant, checkerboard/impulse)\n";
}

void testControllerContractAndDeterminism() {
    const ColorImage img = makeSyntheticColorImage(128, 96);
    const Stage1Input input(img, "ctrl_test");

    // 1. Determinism check (two consecutive runs must be bit-exact)
    const Stage1Output run1 = V1_grayscaleThenBlur(input);
    const Stage1Output run2 = V1_grayscaleThenBlur(input);
    assertWithinTolerance(run1, run2, 0, "determinism");

    // 2. Service controller contract & cumulative timing
    V1PreprocessingController ctrl;
    require(ctrl.getName() == "V1PreprocessingController", "Unexpected controller name");
    require(ctrl.getTotalTime() == 0.0 && ctrl.getTransferTime() == 0.0, "Initial timing should be zero");

    std::unique_ptr<Output> raw_out(ctrl.execute(&input));
    require(raw_out != nullptr, "Service::execute returned nullptr");
    const auto* s1_out = dynamic_cast<const Stage1Output*>(raw_out.get());
    require(s1_out != nullptr, "Service::execute did not return Stage1Output");
    assertWithinTolerance(run1, *s1_out, 0, "controller_execute");

    const double t1_gray = ctrl.getGrayscaleTime();
    const double t1_blur = ctrl.getBlurTime();
    const double t1_total = ctrl.getTotalTime();
    const double t1_xfer = ctrl.getTransferTime();
    require(t1_gray > 0.0 && t1_blur > 0.0 && t1_xfer > 0.0, "Expected positive kernel and transfer timings");
    require(std::abs(t1_total - (t1_gray + t1_blur)) < 1e-9, "Total time must equal gray + blur");
    require(std::abs(ctrl.getExecutionTime() - t1_total) < 1e-9, "getExecutionTime must match getTotalTime");

    (void)ctrl.V1_grayscaleThenBlur(input);
    require(ctrl.getTotalTime() > t1_total, "Expected cumulative kernel timing across calls");
    require(ctrl.getTransferTime() > t1_xfer, "Expected cumulative transfer timing across calls");

    ctrl.resetTiming();
    require(
        ctrl.getGrayscaleTime() == 0.0 &&
        ctrl.getBlurTime() == 0.0 &&
        ctrl.getTotalTime() == 0.0 &&
        ctrl.getTransferTime() == 0.0,
        "resetTiming() must zero all counters"
    );

    std::cout << "[PASS] testControllerContractAndDeterminism (Service contract + 100% deterministic)\n";
}

struct ResolutionBenchSpec {
    std::string name;
    std::string suffix;
};

struct PairPaths {
    fs::path left;
    fs::path right;
};

std::vector<PairPaths> collectPairs(const fs::path& dir, const std::string& suffix) {
    std::vector<PairPaths> pairs;
    if (!fs::exists(dir) || !fs::is_directory(dir)) {
        return pairs;
    }

    const std::string left_tag = "_left_" + suffix + ".jpg";
    std::vector<fs::path> left_files;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.size() > left_tag.size() &&
            fname.compare(fname.size() - left_tag.size(), left_tag.size(), left_tag) == 0) {
            left_files.push_back(entry.path());
        }
    }
    std::sort(left_files.begin(), left_files.end());

    for (const auto& lp : left_files) {
        const std::string fname = lp.filename().string();
        const std::string prefix = fname.substr(0, fname.size() - left_tag.size());
        const fs::path rp = dir / (prefix + "_right_" + suffix + ".jpg");
        if (fs::exists(rp)) {
            pairs.push_back(PairPaths{ lp, rp });
        }
    }
    return pairs;
}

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

    constexpr int kTimedRuns = 5;
    int max_gray_diff_all = 0;
    int max_blur_diff_all = 0;

    std::cout << "\n========================================================================================================\n";
    std::cout << " Stage 1 V1 (Basic CUDA) vs V0 (CPU) — Real Dataset Verification & Benchmark\n";
    std::cout << " GPU: " << getActiveGpuDeviceName() << "\n";
    std::cout << " Dataset: " << dataset_root.string() << "\n";
    std::cout << " Protocol: 1 warmup + " << kTimedRuns << " timed runs per pair (Image A + Image B summed)\n";
    std::cout << "========================================================================================================\n";
    std::cout << std::left
              << std::setw(8)  << "Res"
              << std::setw(7)  << "Pairs"
              << std::setw(12) << "V0_avg(ms)"
              << std::setw(12) << "V1_gray"
              << std::setw(12) << "V1_blur"
              << std::setw(13) << "V1_kern"
              << std::setw(12) << "V1_xfer"
              << std::setw(13) << "V1_total"
              << std::setw(11) << "Spd(kern)"
              << std::setw(11) << "Spd(tot)"
              << "\n";
    std::cout << "--------------------------------------------------------------------------------------------------------\n";

    for (const auto& res : resolutions) {
        const fs::path std_dir = dataset_root / res.name / "standard";
        const std::vector<PairPaths> std_pairs = collectPairs(std_dir, res.suffix);
        if (std_pairs.empty()) {
            continue;
        }

        // Also verify correctness on challenging pairs if present (excluded from standard benchmark averages)
        const fs::path chal_dir = dataset_root / res.name / "challenging";
        const std::vector<PairPaths> chal_pairs = collectPairs(chal_dir, res.suffix);
        for (const auto& cp : chal_pairs) {
            ColorImage img_a, img_b;
            require(img_a.load(cp.left.string()), "Failed to load " + cp.left.string());
            require(img_b.load(cp.right.string()), "Failed to load " + cp.right.string());

            V0PreprocessingController v0_chk;
            const Stage1Input in_a(img_a, "A"), in_b(img_b, "B");
            max_gray_diff_all = std::max(max_gray_diff_all, maxAbsDiff(v0_chk.V0_grayscale(in_a).getGrayImage(), V1_grayscale(in_a).getGrayImage(), "chal/gray/A"));
            max_gray_diff_all = std::max(max_gray_diff_all, maxAbsDiff(v0_chk.V0_grayscale(in_b).getGrayImage(), V1_grayscale(in_b).getGrayImage(), "chal/gray/B"));
            max_blur_diff_all = std::max(max_blur_diff_all, maxAbsDiff(v0_chk.V0_grayscaleThenBlur(in_a).getGrayImage(), V1_grayscaleThenBlur(in_a).getGrayImage(), "chal/gtb/A"));
            max_blur_diff_all = std::max(max_blur_diff_all, maxAbsDiff(v0_chk.V0_grayscaleThenBlur(in_b).getGrayImage(), V1_grayscaleThenBlur(in_b).getGrayImage(), "chal/gtb/B"));
        }

        double sum_v0_ms = 0.0;
        double sum_v1_gray_ms = 0.0;
        double sum_v1_blur_ms = 0.0;
        double sum_v1_kern_ms = 0.0;
        double sum_v1_xfer_ms = 0.0;
        double min_v1_kern_ms = std::numeric_limits<double>::max();

        for (const auto& p : std_pairs) {
            ColorImage img_a, img_b;
            require(img_a.load(p.left.string()), "Failed to load " + p.left.string());
            require(img_b.load(p.right.string()), "Failed to load " + p.right.string());

            const Stage1Input in_a(img_a, "A");
            const Stage1Input in_b(img_b, "B");

            // Warmup + correctness verification against V0
            V0PreprocessingController v0_ctrl;
            const Stage1Output v0_gray_a = v0_ctrl.V0_grayscale(in_a);
            const Stage1Output v0_gray_b = v0_ctrl.V0_grayscale(in_b);
            const Stage1Output v1_gray_a = V1_grayscale(in_a);
            const Stage1Output v1_gray_b = V1_grayscale(in_b);

            const int gd_a = maxAbsDiff(v0_gray_a.getGrayImage(), v1_gray_a.getGrayImage(), res.name + "/gray/A");
            const int gd_b = maxAbsDiff(v0_gray_b.getGrayImage(), v1_gray_b.getGrayImage(), res.name + "/gray/B");
            max_gray_diff_all = std::max(max_gray_diff_all, std::max(gd_a, gd_b));
            require(gd_a <= 1 && gd_b <= 1, "Grayscale diff > 1 on " + p.left.string());

            const Stage1Output v0_gtb_a = v0_ctrl.V0_grayscaleThenBlur(in_a);
            const Stage1Output v0_gtb_b = v0_ctrl.V0_grayscaleThenBlur(in_b);
            const Stage1Output v1_gtb_a = V1_grayscaleThenBlur(in_a);
            const Stage1Output v1_gtb_b = V1_grayscaleThenBlur(in_b);

            const int bd_a = maxAbsDiff(v0_gtb_a.getGrayImage(), v1_gtb_a.getGrayImage(), res.name + "/gtb/A");
            const int bd_b = maxAbsDiff(v0_gtb_b.getGrayImage(), v1_gtb_b.getGrayImage(), res.name + "/gtb/B");
            max_blur_diff_all = std::max(max_blur_diff_all, std::max(bd_a, bd_b));
            require(bd_a <= 1 && bd_b <= 1, "Blur diff > 1 on " + p.left.string());

            // Timed runs (1 pair = A + B)
            double pair_v0_acc = 0.0;
            double pair_v1_gray_acc = 0.0;
            double pair_v1_blur_acc = 0.0;
            double pair_v1_xfer_acc = 0.0;

            for (int r = 0; r < kTimedRuns; ++r) {
                v0_ctrl.resetTiming();
                (void)v0_ctrl.V0_grayscaleThenBlur(in_a);
                (void)v0_ctrl.V0_grayscaleThenBlur(in_b);
                pair_v0_acc += v0_ctrl.getTotalTime();

                PreprocessingTiming t_v1{};
                double xfer = 0.0;
                (void)V1_grayscaleThenBlur(in_a, &t_v1, &xfer);
                (void)V1_grayscaleThenBlur(in_b, &t_v1, &xfer);

                const double kern = t_v1.grayscale_time_ms + t_v1.blur_time_ms;
                min_v1_kern_ms = std::min(min_v1_kern_ms, kern);
                pair_v1_gray_acc += t_v1.grayscale_time_ms;
                pair_v1_blur_acc += t_v1.blur_time_ms;
                pair_v1_xfer_acc += xfer;
            }

            const double denom = static_cast<double>(kTimedRuns);
            sum_v0_ms += pair_v0_acc / denom;
            sum_v1_gray_ms += pair_v1_gray_acc / denom;
            sum_v1_blur_ms += pair_v1_blur_acc / denom;
            sum_v1_kern_ms += (pair_v1_gray_acc + pair_v1_blur_acc) / denom;
            sum_v1_xfer_ms += pair_v1_xfer_acc / denom;
        }

        const double n_pairs = static_cast<double>(std_pairs.size());
        const double avg_v0 = sum_v0_ms / n_pairs;
        const double avg_gray = sum_v1_gray_ms / n_pairs;
        const double avg_blur = sum_v1_blur_ms / n_pairs;
        const double avg_kern = sum_v1_kern_ms / n_pairs;
        const double avg_xfer = sum_v1_xfer_ms / n_pairs;
        const double avg_tot = avg_kern + avg_xfer;
        const double spd_kern = avg_v0 / std::max(1e-6, avg_kern);
        const double spd_tot = avg_v0 / std::max(1e-6, avg_tot);

        std::ostringstream sk, st;
        sk << std::fixed << std::setprecision(2) << spd_kern << "x";
        st << std::fixed << std::setprecision(2) << spd_tot << "x";

        std::cout << std::left << std::fixed << std::setprecision(3)
                  << std::setw(8)  << res.name
                  << std::setw(7)  << std_pairs.size()
                  << std::setw(12) << avg_v0
                  << std::setw(12) << avg_gray
                  << std::setw(12) << avg_blur
                  << std::setw(13) << avg_kern
                  << std::setw(12) << avg_xfer
                  << std::setw(13) << avg_tot
                  << std::setw(11) << sk.str()
                  << std::setw(11) << st.str()
                  << " (min_kern=" << min_v1_kern_ms << " ms)\n";
    }

    require(max_gray_diff_all <= 1 && max_blur_diff_all <= 1, "Dataset verification exceeded diff tolerance");
    std::cout << "========================================================================================================\n";
    std::cout << "[PASS] Real dataset verification passed! max_gray_diff=" << max_gray_diff_all
              << ", max_blur_diff=" << max_blur_diff_all << " (requirement: <= 1)\n";
}

} // namespace

int main() {
    std::cout << "======================================================\n";
    std::cout << "     Running Stage 1 V1 (Basic CUDA) Test Suite       \n";
    std::cout << "======================================================\n";
    std::cout << "[INFO] Active GPU: " << getActiveGpuDeviceName() << "\n";

    try {
        require(cudaIsAvailable(), "CUDA GPU is required to run test_v1_stage1");
        testEdgeAndSmallImages();
        testFormulaAndInvariants();
        testControllerContractAndDeterminism();
        runRealDatasetVerificationAndBenchmark();
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }

    std::cout << "ALL STAGE 1 V1 CUDA TESTS PASSED!\n";
    return 0;
}
