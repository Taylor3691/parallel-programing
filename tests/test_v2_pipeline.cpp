/**
 * @file test_v2_pipeline.cpp
 * @brief Automated verification suite for V2 Device-Resident, Pinned-Memory, 2-Stream CUDA pipeline.
 *        Checks bit-exact parity vs V1, consistency vs V0, workspace reuse/growth, determinism, and edge cases.
 * @date 2026-12-02
 */

#include "cuda_device_types.hpp"
#include "image.hpp"
#include "pipeline/v0_pipeline_runner.hpp"
#include "pipeline/v1_pipeline_runner.hpp"
#include "pipeline/v2_pipeline_runner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

#define V2_ASSERT(cond)                                                                         \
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

ImageDiffMetrics compareImages(const ColorImage& a, const ColorImage& b) {
    V2_ASSERT(a.getWidth() == b.getWidth());
    V2_ASSERT(a.getHeight() == b.getHeight());
    V2_ASSERT(a.getChannels() == 3 && b.getChannels() == 3);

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
    namespace fs = std::filesystem;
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

void verifyParityAgainstV1(
    const PipelineRunResult& v1,
    const PipelineRunResult& v2,
    const std::string& label
) {
    V2_ASSERT(v1.success);
    V2_ASSERT(v2.success);
    V2_ASSERT(v2.keypoints_left == v1.keypoints_left);
    V2_ASSERT(v2.keypoints_right == v1.keypoints_right);
    V2_ASSERT(v2.raw_matches == v1.raw_matches);
    V2_ASSERT(v2.inliers == v1.inliers);
    V2_ASSERT(std::abs(v2.avg_inlier_error - v1.avg_inlier_error) <= 1e-12);

    double max_h_diff = 0.0;
    for (std::size_t k = 0; k < 9; ++k) {
        max_h_diff = std::max(max_h_diff, std::abs(v2.homography[k] - v1.homography[k]));
    }
    V2_ASSERT(max_h_diff <= 1e-12);

    const ImageDiffMetrics diff = compareImages(v2.output_image, v1.output_image);
    std::cout << "  [" << label << "] V2 vs V1: kps=(" << v2.keypoints_left << "," << v2.keypoints_right
              << ") matches=" << v2.raw_matches << " inliers=" << v2.inliers
              << " max_H_diff=" << std::scientific << std::setprecision(2) << max_h_diff
              << " max_px_diff=" << diff.max_abs_diff
              << " | V1=" << std::fixed << std::setprecision(2) << v1.timings.total_kernel_ms
              << " ms vs V2=" << v2.timings.total_kernel_ms << " ms\n";

    V2_ASSERT(diff.max_abs_diff == 0);
}

void test_edge_cases(V2PipelineRunner& v2) {
    std::cout << "[TEST] Edge cases (empty, 6x6 tiny, flat 128x128)...\n";

    ColorImage empty_img;
    const PipelineRunResult r_empty = v2.run(empty_img, empty_img);
    V2_ASSERT(!r_empty.success);

    ColorImage tiny(6, 6, 120, 120, 120);
    const PipelineRunResult r_tiny = v2.run(tiny, tiny);
    V2_ASSERT(!r_tiny.success);

    ColorImage flat(128, 128, 64, 128, 192);
    const PipelineRunResult r_flat = v2.run(flat, flat);
    V2_ASSERT(!r_flat.success);
    V2_ASSERT(r_flat.keypoints_left == 0);
    V2_ASSERT(r_flat.keypoints_right == 0);

    std::cout << "  [PASS] Edge cases handled cleanly.\n";
}

} // namespace

int main() {
    std::cout << "=== V2 Pipeline Verification Suite ===\n";
    std::cout << "Active GPU: " << getActiveGpuDeviceName() << "\n";
    V2_ASSERT(cudaIsAvailable());

    const auto [small_left, small_right] = findStandardPair("small", "1280x720");
    const auto [med_left, med_right] = findStandardPair("medium", "1920x1080");
    V2_ASSERT(!small_left.empty() && !small_right.empty());
    std::cout << "Small pair  : " << small_left << "\n";

    ColorImage imgA_s(small_left);
    ColorImage imgB_s(small_right);
    V2_ASSERT(!imgA_s.empty() && !imgB_s.empty());

    V0PipelineRunner v0;
    V1PipelineRunner v1;
    V2PipelineRunner v2;
    V2_ASSERT(v2.getVersionId() == 2);

    // 1. Small 1280x720: V2 vs V1 bit-exactness + V2 vs V0 consistency + repeat determinism
    std::cout << "[TEST] Small 1280x720 parity (V0, V1, V2 warmup + repeat)...\n";
    const PipelineRunResult r0_s = v0.run(imgA_s, imgB_s);
    V2_ASSERT(r0_s.success);

    // Warmup both V1 and V2
    (void)v1.run(imgA_s, imgB_s);
    const PipelineRunResult r2_s_warmup = v2.run(imgA_s, imgB_s);
    V2_ASSERT(r2_s_warmup.success);

    const PipelineRunResult r1_s = v1.run(imgA_s, imgB_s);
    const PipelineRunResult r2_s_run1 = v2.run(imgA_s, imgB_s);
    const PipelineRunResult r2_s_run2 = v2.run(imgA_s, imgB_s);

    verifyParityAgainstV1(r1_s, r2_s_run1, "Small-Run1");
    verifyParityAgainstV1(r1_s, r2_s_run2, "Small-Run2");

    // Verify V2 has identical MACE against V0 as V1 does (end-to-end consistency)
    const double mace_v2_v0 = computeHomographyMACE(
        r2_s_run1.homography, r0_s.homography, imgB_s.getWidth(), imgB_s.getHeight()
    );
    const double mace_v1_v0 = computeHomographyMACE(
        r1_s.homography, r0_s.homography, imgB_s.getWidth(), imgB_s.getHeight()
    );
    std::cout << "  [Small] MACE(V2, V0)=" << std::fixed << std::setprecision(5) << mace_v2_v0
              << " px vs MACE(V1, V0)=" << mace_v1_v0 << " px\n";
    V2_ASSERT(std::abs(mace_v2_v0 - mace_v1_v0) <= 1e-12);

    // 2. Dynamic workspace growth: reuse the EXACT same V2PipelineRunner on Medium 1920x1080!
    if (!med_left.empty() && !med_right.empty()) {
        std::cout << "Medium pair : " << med_left << "\n";
        ColorImage imgA_m(med_left);
        ColorImage imgB_m(med_right);
        if (!imgA_m.empty() && !imgB_m.empty()) {
            std::cout << "[TEST] Medium 1920x1080 dynamic workspace growth & parity...\n";
            (void)v1.run(imgA_m, imgB_m);
            (void)v2.run(imgA_m, imgB_m); // grows workspace buffers from Small -> Medium

            const PipelineRunResult r1_m = v1.run(imgA_m, imgB_m);
            const PipelineRunResult r2_m_run1 = v2.run(imgA_m, imgB_m);
            const PipelineRunResult r2_m_run2 = v2.run(imgA_m, imgB_m);

            verifyParityAgainstV1(r1_m, r2_m_run1, "Medium-Run1");
            verifyParityAgainstV1(r1_m, r2_m_run2, "Medium-Run2");
        }
    }

    // 3. Dynamic workspace growth: reuse the EXACT same V2PipelineRunner on Large 3840x2160!
    const auto [large_left, large_right] = findStandardPair("large", "3840x2160");
    if (!large_left.empty() && !large_right.empty()) {
        std::cout << "Large pair  : " << large_left << "\n";
        ColorImage imgA_l(large_left);
        ColorImage imgB_l(large_right);
        if (!imgA_l.empty() && !imgB_l.empty()) {
            std::cout << "[TEST] Large 3840x2160 dynamic workspace growth & parity...\n";
            (void)v1.run(imgA_l, imgB_l);
            (void)v2.run(imgA_l, imgB_l); // grows workspace buffers from Medium -> Large 4K

            const PipelineRunResult r1_l = v1.run(imgA_l, imgB_l);
            const PipelineRunResult r2_l_run1 = v2.run(imgA_l, imgB_l);
            const PipelineRunResult r2_l_run2 = v2.run(imgA_l, imgB_l);

            verifyParityAgainstV1(r1_l, r2_l_run1, "Large-Run1");
            verifyParityAgainstV1(r1_l, r2_l_run2, "Large-Run2");
        }
    }

    // 4. Edge cases on the same reused workspace
    test_edge_cases(v2);

    std::cout << "\nALL V2 PIPELINE VERIFICATION TESTS PASSED!\n";
    return 0;
}
