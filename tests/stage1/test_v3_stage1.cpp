/**
 * @file test_v3_stage1.cpp
 * @brief Accuracy tests (max_abs_diff <= 1 vs V0/V1, uniform diff == 0), determinism checks,
 *        and Stage 1 V2 vs V3 GPU benchmark on datasets/processed/{small,medium,large}/standard/.
 * @date 2026-12-02
 */

#include "V0-preprocessing.hpp"
#include "V1-preprocessing.hpp"
#include "V3-stage-tests.hpp"
#include "cuda_device_types.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

ColorImage loadColorOrThrow(const std::string& path) {
    ColorImage img;
    if (!img.load(path) || img.empty()) {
        throw std::runtime_error("Failed to load image: " + path);
    }
    return img;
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
    const GrayImage& ref,
    const GrayImage& actual,
    int max_allowed_diff,
    const std::string& context
) {
    const int diff = maxAbsDiff(ref, actual, context);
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

void testEdgeAndNonDivisibleSizes() {
    {
        const ColorImage empty_img;
        const GrayImage out = V3_test_stage1_standalone(empty_img);
        require(out.empty(), "Empty 0x0 image must return empty GrayImage");
    }

    const std::vector<std::pair<int, int>> sizes = {
        { 1, 1 },
        { 2, 2 },
        { 3, 5 },
        { 5, 3 },
        { 31, 17 },
        { 33, 65 },
        { 513, 257 }
    };

    V0PreprocessingController v0_ctrl;
    for (const auto& sz : sizes) {
        const int w = sz.first;
        const int h = sz.second;
        const std::string tag = std::to_string(w) + "x" + std::to_string(h);
        const ColorImage color_img = makeSyntheticColorImage(w, h);
        const Stage1Input input(color_img, "edge_" + tag);

        const GrayImage v0_out = v0_ctrl.V0_grayscaleThenBlur(input).getGrayImage();
        const GrayImage v1_out = V1_grayscaleThenBlur(input).getGrayImage();
        const GrayImage v3_out = V3_test_stage1_standalone(color_img);

        assertWithinTolerance(v0_out, v3_out, 1, "edge_vs_V0_" + tag);
        assertWithinTolerance(v1_out, v3_out, 1, "edge_vs_V1_" + tag);
    }

    std::cout << "[PASS] testEdgeAndNonDivisibleSizes (0x0, 1x1, 2x2, 3x5, 5x3, 31x17, 33x65, 513x257)\n";
}

void testUniformImages() {
    const std::vector<std::uint8_t> levels = { 0u, 128u, 255u };
    const std::vector<std::pair<int, int>> sizes = { { 64, 64 }, { 33, 17 } };

    V0PreprocessingController v0_ctrl;
    for (const auto& sz : sizes) {
        for (const std::uint8_t val : levels) {
            ColorImage img(sz.first, sz.second);
            for (int y = 0; y < sz.second; ++y) {
                for (int x = 0; x < sz.first; ++x) {
                    img.setPixel(x, y, val, val, val);
                }
            }
            const Stage1Input input(img, "uniform");
            const GrayImage v0_out = v0_ctrl.V0_grayscaleThenBlur(input).getGrayImage();
            const GrayImage v1_out = V1_grayscaleThenBlur(input).getGrayImage();
            const GrayImage v3_out = V3_test_stage1_standalone(img);

            const std::string tag =
                std::to_string(sz.first) + "x" + std::to_string(sz.second) + "_v" + std::to_string(val);
            assertWithinTolerance(v0_out, v3_out, 0, "uniform_vs_V0_" + tag);
            assertWithinTolerance(v1_out, v3_out, 0, "uniform_vs_V1_" + tag);
            for (int y = 0; y < sz.second; ++y) {
                for (int x = 0; x < sz.first; ++x) {
                    require(v3_out.at(x, y) == val, "Uniform output drifted for " + tag);
                }
            }
        }
    }

    std::cout << "[PASS] testUniformImages (levels 0, 128, 255 -> diff == 0)\n";
}

struct ResolutionSpec {
    std::string name;
    std::string dims;
};

void testDatasetAccuracyAndDeterminism(const std::filesystem::path& dataset_root) {
    const std::vector<ResolutionSpec> resolutions = {
        { "small", "1280x720" },
        { "medium", "1920x1080" },
        { "large", "3840x2160" }
    };
    const std::vector<std::string> sites = { "site_01", "site_02", "site_04", "site_05", "site_08" };

    V0PreprocessingController v0_ctrl;
    int max_diff_vs_v0 = 0;
    int max_diff_vs_v1 = 0;
    int checked_images = 0;

    for (const auto& res : resolutions) {
        for (const auto& site : sites) {
            for (const std::string& side : { "left", "right" }) {
                const std::string filename =
                    site + "_pair_01_" + side + "_" + res.dims + ".jpg";
                const std::filesystem::path img_path =
                    dataset_root / res.name / "standard" / filename;
                require(std::filesystem::exists(img_path), "Missing dataset image: " + img_path.string());

                const ColorImage img = loadColorOrThrow(img_path.string());
                const Stage1Input input(img, filename);

                const GrayImage v0_out = v0_ctrl.V0_grayscaleThenBlur(input).getGrayImage();
                const GrayImage v1_out = V1_grayscaleThenBlur(input).getGrayImage();
                const GrayImage v3_out = V3_test_stage1_standalone(img);

                const int diff_v0 = maxAbsDiff(v0_out, v3_out, "ds_V0_" + filename);
                const int diff_v1 = maxAbsDiff(v1_out, v3_out, "ds_V1_" + filename);
                require(diff_v0 <= 1, "Dataset max_abs_diff vs V0 > 1 on " + filename);
                require(diff_v1 <= 1, "Dataset max_abs_diff vs V1 > 1 on " + filename);

                if (diff_v0 > max_diff_vs_v0) {
                    max_diff_vs_v0 = diff_v0;
                }
                if (diff_v1 > max_diff_vs_v1) {
                    max_diff_vs_v1 = diff_v1;
                }
                ++checked_images;
            }
        }
    }

    // Determinism check: 3 consecutive runs must be bit-identical
    const std::filesystem::path det_path =
        dataset_root / "small" / "standard" / "site_01_pair_01_left_1280x720.jpg";
    const ColorImage det_img = loadColorOrThrow(det_path.string());
    const GrayImage run1 = V3_test_stage1_standalone(det_img);
    const GrayImage run2 = V3_test_stage1_standalone(det_img);
    const GrayImage run3 = V3_test_stage1_standalone(det_img);
    assertWithinTolerance(run1, run2, 0, "determinism_1_2");
    assertWithinTolerance(run1, run3, 0, "determinism_1_3");

    std::cout << "[PASS] testDatasetAccuracyAndDeterminism (" << checked_images
              << " images, max_diff_vs_V0=" << max_diff_vs_v0
              << ", max_diff_vs_V1=" << max_diff_vs_v1
              << ", 3-run determinism=0)\n";
}

void benchmarkDatasetPairs(const std::filesystem::path& dataset_root) {
    const std::vector<ResolutionSpec> resolutions = {
        { "small", "1280x720" },
        { "medium", "1920x1080" },
        { "large", "3840x2160" }
    };
    const std::vector<std::string> sites = { "site_01", "site_02", "site_04", "site_05", "site_08" };

    std::cout << "\n=== Stage 1 GPU Benchmark: V2 vs V3 (1 warm-up + 5 timed runs, 2-stream pair) ===\n";
    std::cout << "GPU: " << getActiveGpuDeviceName() << "\n\n";

    for (const auto& res : resolutions) {
        std::cout << "--- Resolution: " << res.name << " (" << res.dims << ") ---\n";
        std::cout << std::left << std::setw(10) << "Site"
                  << std::right
                  << std::setw(12) << "V2 Gray(ms)"
                  << std::setw(12) << "V2 Blur(ms)"
                  << std::setw(13) << "V2 Total(ms)"
                  << std::setw(13) << "V3 GrayH(ms)"
                  << std::setw(13) << "V3 BlurV(ms)"
                  << std::setw(13) << "V3 Total(ms)"
                  << std::setw(11) << "Speedup" << "\n";

        double sum_v2_gray = 0.0;
        double sum_v2_blur = 0.0;
        double sum_v2_total = 0.0;
        double sum_v3_gray_h = 0.0;
        double sum_v3_blur_v = 0.0;
        double sum_v3_total = 0.0;

        for (const auto& site : sites) {
            const std::filesystem::path left_path =
                dataset_root / res.name / "standard" / (site + "_pair_01_left_" + res.dims + ".jpg");
            const std::filesystem::path right_path =
                dataset_root / res.name / "standard" / (site + "_pair_01_right_" + res.dims + ".jpg");
            const ColorImage left_img = loadColorOrThrow(left_path.string());
            const ColorImage right_img = loadColorOrThrow(right_path.string());

            const V3Stage1BenchMetrics m = V3_bench_stage1_pair(left_img, right_img, 1, 5);
            const double speedup = (m.v3_total_ms > 0.0) ? (m.v2_total_ms / m.v3_total_ms) : 0.0;

            std::cout << std::left << std::setw(10) << site
                      << std::right << std::fixed << std::setprecision(4)
                      << std::setw(12) << m.v2_gray_ms
                      << std::setw(12) << m.v2_blur_ms
                      << std::setw(13) << m.v2_total_ms
                      << std::setw(13) << m.v3_gray_h_ms
                      << std::setw(13) << m.v3_blur_v_ms
                      << std::setw(13) << m.v3_total_ms
                      << std::setw(10) << std::setprecision(2) << speedup << "x\n";

            sum_v2_gray += m.v2_gray_ms;
            sum_v2_blur += m.v2_blur_ms;
            sum_v2_total += m.v2_total_ms;
            sum_v3_gray_h += m.v3_gray_h_ms;
            sum_v3_blur_v += m.v3_blur_v_ms;
            sum_v3_total += m.v3_total_ms;
        }

        const double n = static_cast<double>(sites.size());
        const double avg_v2 = sum_v2_total / n;
        const double avg_v3 = sum_v3_total / n;
        const double avg_speedup = (avg_v3 > 0.0) ? (avg_v2 / avg_v3) : 0.0;

        std::cout << std::left << std::setw(10) << "AVERAGE"
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(12) << (sum_v2_gray / n)
                  << std::setw(12) << (sum_v2_blur / n)
                  << std::setw(13) << avg_v2
                  << std::setw(13) << (sum_v3_gray_h / n)
                  << std::setw(13) << (sum_v3_blur_v / n)
                  << std::setw(13) << avg_v3
                  << std::setw(10) << std::setprecision(2) << avg_speedup << "x\n\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (!cudaIsAvailable()) {
            std::cerr << "[FAIL] CUDA device not available.\n";
            return 1;
        }

        if (argc == 4 && std::string(argv[1]) == "--profile") {
            const ColorImage left_img = loadColorOrThrow(argv[2]);
            const ColorImage right_img = loadColorOrThrow(argv[3]);
            const V3Stage1BenchMetrics m = V3_bench_stage1_pair(left_img, right_img, 0, 1);
            std::cout << std::fixed << std::setprecision(4)
                      << "Profile run complete: V2=" << m.v2_total_ms
                      << " ms, V3=" << m.v3_total_ms << " ms\n";
            return 0;
        }

        const std::filesystem::path dataset_root = "datasets/processed";
        require(std::filesystem::exists(dataset_root), "Missing datasets/processed directory.");

        testEdgeAndNonDivisibleSizes();
        testUniformImages();
        testDatasetAccuracyAndDeterminism(dataset_root);
        benchmarkDatasetPairs(dataset_root);

        std::cout << "ALL STAGE 1 V3 TESTS & BENCHMARKS PASSED.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] " << ex.what() << "\n";
        return 1;
    }
}
