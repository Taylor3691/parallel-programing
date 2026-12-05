/**
 * @file test_v4_pipeline.cpp
 * @brief Automated verification for V4PipelineRunner (Stage 2 SMEM FAST-9 +
 *        1-Bit Scan Radix Sort with `noOneBefore`) vs V3PipelineRunner bit-exact parity.
 * @date 2026-12-06
 */

#include "pipeline/v3_pipeline_runner.hpp"
#include "pipeline/v4_pipeline_runner.hpp"
#include "cuda_device_types.hpp"
#include "image.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("TEST FAILED: " + msg);
    }
}

fs::path findRepoRoot() {
    fs::path cur = fs::current_path();
    for (int i = 0; i < 6; ++i) {
        if (fs::exists(cur / "CMakeLists.txt") && fs::exists(cur / "datasets")) {
            return cur;
        }
        if (!cur.has_parent_path()) {
            break;
        }
        cur = cur.parent_path();
    }
    throw std::runtime_error("Could not locate repository root with datasets/");
}

void assertSamePanorama(const ColorImage& a, const ColorImage& b, const std::string& label) {
    require(a.getWidth() == b.getWidth() && a.getHeight() == b.getHeight(),
            label + ": canvas size mismatch (" + std::to_string(a.getWidth()) + "x" +
            std::to_string(a.getHeight()) + " vs " + std::to_string(b.getWidth()) + "x" +
            std::to_string(b.getHeight()) + ")");
    const int w = a.getWidth();
    const int h = a.getHeight();
    int max_diff = 0;
    for (int y = 0; y < h; ++y) {
        const auto& ra = a.data[y];
        const auto& rb = b.data[y];
        for (int x = 0; x < w * 3; ++x) {
            const int d = std::abs(static_cast<int>(ra[x]) - static_cast<int>(rb[x]));
            if (d > max_diff) {
                max_diff = d;
            }
        }
    }
    require(max_diff == 0, label + ": max_px_diff=" + std::to_string(max_diff) + " (expected 0)");
}

void assertV4MatchesV3(
    V3PipelineRunner& v3,
    V4PipelineRunner& v4,
    const ColorImage& imgA,
    const ColorImage& imgB,
    const std::string& label
) {
    const PipelineRunResult r3 = v3.run(imgA, imgB);
    const PipelineRunResult r4 = v4.run(imgA, imgB);
    require(r3.success, label + ": V3 failed: " + r3.error_message);
    require(r4.success, label + ": V4 failed: " + r4.error_message);
    require(r3.keypoints_left == r4.keypoints_left,
            label + ": keypoints_left mismatch (" + std::to_string(r3.keypoints_left) +
            " vs " + std::to_string(r4.keypoints_left) + ")");
    require(r3.keypoints_right == r4.keypoints_right,
            label + ": keypoints_right mismatch (" + std::to_string(r3.keypoints_right) +
            " vs " + std::to_string(r4.keypoints_right) + ")");
    require(r3.raw_matches == r4.raw_matches,
            label + ": raw_matches mismatch (" + std::to_string(r3.raw_matches) +
            " vs " + std::to_string(r4.raw_matches) + ")");
    require(r3.inliers == r4.inliers,
            label + ": inliers mismatch (" + std::to_string(r3.inliers) +
            " vs " + std::to_string(r4.inliers) + ")");

    double max_h_diff = 0.0;
    for (int i = 0; i < 9; ++i) {
        max_h_diff = std::max(max_h_diff, std::abs(r3.homography[i] - r4.homography[i]));
    }
    require(max_h_diff == 0.0, label + ": homography mismatch max_h_diff=" + std::to_string(max_h_diff));
    assertSamePanorama(r3.output_image, r4.output_image, label);

    std::cout << "[PASS] " << label
              << " | kps=" << r4.keypoints_left << "/" << r4.keypoints_right
              << " | inliers=" << r4.inliers
              << " | V3=" << r3.timings.total_kernel_ms << " ms"
              << " | V4=" << r4.timings.total_kernel_ms << " ms\n";
}

ColorImage makeSyntheticCheckerboard(int w, int h, int block) {
    ColorImage img(w, h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int cx = x / block;
            const int cy = y / block;
            const bool white = ((cx + cy) % 2) == 0;
            const std::uint8_t base = white ? 220 : 30;
            const std::uint8_t grad = static_cast<std::uint8_t>((x * 7 + y * 13) % 25);
            const std::uint8_t v = static_cast<std::uint8_t>(std::min(255, static_cast<int>(base) + (white ? -grad : grad)));
            img.setPixel(x, y, v, v, v);
        }
    }
    return img;
}

} // namespace

int main() {
    if (!cudaIsAvailable()) {
        std::cout << "[SKIP] No CUDA GPU detected.\n";
        return 0;
    }

    const fs::path root = findRepoRoot();
    V3PipelineRunner v3;
    V4PipelineRunner v4;
    require(v4.getVersionId() == 4, "V4 getVersionId() must be 4");

    // 1. Real dataset Small pair
    {
        const ColorImage imgA((root / "datasets/processed/small/standard/site_01_pair_01_left_1280x720.jpg").string());
        const ColorImage imgB((root / "datasets/processed/small/standard/site_01_pair_01_right_1280x720.jpg").string());
        assertV4MatchesV3(v3, v4, imgA, imgB, "small/site_01_pair_01");
    }

    // 2. Real dataset Medium pair (exercises multi-block radix sort > 512 keypoints)
    {
        const ColorImage imgA((root / "datasets/processed/medium/standard/site_01_pair_01_left_1920x1080.jpg").string());
        const ColorImage imgB((root / "datasets/processed/medium/standard/site_01_pair_01_right_1920x1080.jpg").string());
        assertV4MatchesV3(v3, v4, imgA, imgB, "medium/site_01_pair_01");
        // Second run to verify workspace reuse & determinism
        assertV4MatchesV3(v3, v4, imgA, imgB, "medium/site_01_pair_01 (repeat)");
    }

    // 3. Real dataset Large 4K pair (exercises > 5000 raw keypoints & multi-block scan)
    {
        const ColorImage imgA((root / "datasets/processed/large/standard/site_01_pair_01_left_3840x2160.jpg").string());
        const ColorImage imgB((root / "datasets/processed/large/standard/site_01_pair_01_right_3840x2160.jpg").string());
        assertV4MatchesV3(v3, v4, imgA, imgB, "large/site_01_pair_01");
    }

    // 4. Synthetic dense corner grid (many identical response ties; parity even if periodic ratio rejects matches)
    {
        const ColorImage synthA = makeSyntheticCheckerboard(1280, 720, 10);
        const ColorImage synthB = makeSyntheticCheckerboard(1280, 720, 10);
        const PipelineRunResult r3 = v3.run(synthA, synthB);
        const PipelineRunResult r4 = v4.run(synthA, synthB);
        require(r3.success == r4.success, "synthetic_dense_ties: success parity mismatch");
        require(r3.keypoints_left == r4.keypoints_left, "synthetic_dense_ties: keypoints_left mismatch");
        require(r3.keypoints_right == r4.keypoints_right, "synthetic_dense_ties: keypoints_right mismatch");
        require(r3.raw_matches == r4.raw_matches, "synthetic_dense_ties: raw_matches mismatch");
        std::cout << "[PASS] synthetic_dense_ties | kps=" << r4.keypoints_left << "/" << r4.keypoints_right << "\n";
    }

    // 4. Error handling on empty image
    {
        ColorImage emptyImg;
        ColorImage validImg(64, 64);
        const PipelineRunResult res = v4.run(emptyImg, validImg);
        require(!res.success, "Empty image must fail safely");
        std::cout << "[PASS] empty_input_guard\n";
    }

    std::cout << "ALL V4 PIPELINE TESTS PASSED (100% BIT-EXACT WITH V3).\n";
    return 0;
}
