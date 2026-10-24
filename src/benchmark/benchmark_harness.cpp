#include "benchmark_harness.hpp"

#include <iomanip>
#include <vector>
#include <algorithm>
#include <chrono>

BenchmarkStats BenchmarkHarness::execute(
    IPipelineRunner& runner,
    const ColorImage& imgA,
    const ColorImage& imgB,
    int runs,
    ColorImage& outFinalPanorama
) {
    BenchmarkStats stats;
    stats.runs_count = runs;

    // 1. Warm-up run (strictly excluded from timing metrics)
    std::cout << "[Harness] Running 1 warm-up iteration (excluded from timing)... " << std::flush;
    PipelineRunResult warmupResult = runner.run(imgA, imgB);
    if (!warmupResult.success) {
        throw std::runtime_error("Warmup execution failed: " + warmupResult.error_message);
    }
    std::cout << "Done.\n" << std::flush;

    // 2. Timed repetitions
    std::vector<StageTimings> recordedTimings;
    recordedTimings.reserve(runs);

    for (int r = 0; r < runs; ++r) {
        std::cout << "[Harness] Timed run " << (r + 1) << "/" << runs << "... " << std::flush;
        PipelineRunResult runRes = runner.run(imgA, imgB);
        if (!runRes.success) {
            throw std::runtime_error("Pipeline run " + std::to_string(r + 1) + " failed: " + runRes.error_message);
        }
        std::cout << std::fixed << std::setprecision(2) << runRes.timings.total_kernel_ms << " ms\n" << std::flush;

        recordedTimings.push_back(runRes.timings);

        outFinalPanorama = runRes.output_image;
        stats.keypoints_left = runRes.keypoints_left;
        stats.keypoints_right = runRes.keypoints_right;
        stats.raw_matches = runRes.raw_matches;
        stats.inliers = runRes.inliers;
    }

    // 3. Initialize Min stats with high value
    stats.min.stage1_prep_ms = 1e9;
    stats.min.stage2_fast_ms = 1e9;
    stats.min.stage3_brief_ms = 1e9;
    stats.min.stage4_matching_ms = 1e9;
    stats.min.stage5_homography_ms = 1e9;
    stats.min.stage6_warping_ms = 1e9;
    stats.min.host_device_transfer_ms = 1e9;
    stats.min.total_kernel_ms = 1e9;

    // Accumulate sums and track min / max
    for (const auto& t : recordedTimings) {
        stats.avg.stage1_prep_ms += t.stage1_prep_ms;
        stats.avg.stage2_fast_ms += t.stage2_fast_ms;
        stats.avg.stage3_brief_ms += t.stage3_brief_ms;
        stats.avg.stage4_matching_ms += t.stage4_matching_ms;
        stats.avg.stage5_homography_ms += t.stage5_homography_ms;
        stats.avg.stage6_warping_ms += t.stage6_warping_ms;
        stats.avg.host_device_transfer_ms += t.host_device_transfer_ms;
        stats.avg.total_kernel_ms += t.total_kernel_ms;

        stats.min.stage1_prep_ms = std::min(stats.min.stage1_prep_ms, t.stage1_prep_ms);
        stats.min.stage2_fast_ms = std::min(stats.min.stage2_fast_ms, t.stage2_fast_ms);
        stats.min.stage3_brief_ms = std::min(stats.min.stage3_brief_ms, t.stage3_brief_ms);
        stats.min.stage4_matching_ms = std::min(stats.min.stage4_matching_ms, t.stage4_matching_ms);
        stats.min.stage5_homography_ms = std::min(stats.min.stage5_homography_ms, t.stage5_homography_ms);
        stats.min.stage6_warping_ms = std::min(stats.min.stage6_warping_ms, t.stage6_warping_ms);
        stats.min.host_device_transfer_ms = std::min(stats.min.host_device_transfer_ms, t.host_device_transfer_ms);
        stats.min.total_kernel_ms = std::min(stats.min.total_kernel_ms, t.total_kernel_ms);

        stats.max.stage1_prep_ms = std::max(stats.max.stage1_prep_ms, t.stage1_prep_ms);
        stats.max.stage2_fast_ms = std::max(stats.max.stage2_fast_ms, t.stage2_fast_ms);
        stats.max.stage3_brief_ms = std::max(stats.max.stage3_brief_ms, t.stage3_brief_ms);
        stats.max.stage4_matching_ms = std::max(stats.max.stage4_matching_ms, t.stage4_matching_ms);
        stats.max.stage5_homography_ms = std::max(stats.max.stage5_homography_ms, t.stage5_homography_ms);
        stats.max.stage6_warping_ms = std::max(stats.max.stage6_warping_ms, t.stage6_warping_ms);
        stats.max.host_device_transfer_ms = std::max(stats.max.host_device_transfer_ms, t.host_device_transfer_ms);
        stats.max.total_kernel_ms = std::max(stats.max.total_kernel_ms, t.total_kernel_ms);
    }

    if (runs > 0) {
        stats.avg.stage1_prep_ms /= runs;
        stats.avg.stage2_fast_ms /= runs;
        stats.avg.stage3_brief_ms /= runs;
        stats.avg.stage4_matching_ms /= runs;
        stats.avg.stage5_homography_ms /= runs;
        stats.avg.stage6_warping_ms /= runs;
        stats.avg.host_device_transfer_ms /= runs;
        stats.avg.total_kernel_ms /= runs;
    }

    return stats;
}

void BenchmarkHarness::printReport(
    std::ostream& os,
    const CliOptions& options,
    const IPipelineRunner& runner,
    const ColorImage& imgA,
    const ColorImage& imgB,
    const BenchmarkStats& stats
) {
    const int W_TOTAL = 86;
    const std::string line_eq(W_TOTAL, '=');
    const std::string line_dash(W_TOTAL, '-');

    os << "\n" << line_eq << "\n";
    os << "                   CSC14120 PANORAMA IMAGE STITCHING BENCHMARK\n";
    os << line_eq << "\n";

    os << std::left << std::setw(22) << "Pipeline Version" << ": " << runner.getVersionName() << "\n";
    os << std::left << std::setw(22) << "Input Left (A)"   << ": " << options.left_image_path
       << " (" << imgA.getWidth() << "x" << imgA.getHeight() << ")\n";
    os << std::left << std::setw(22) << "Input Right (B)"  << ": " << options.right_image_path
       << " (" << imgB.getWidth() << "x" << imgB.getHeight() << ")\n";
    os << std::left << std::setw(22) << "Output Destination"<< ": " << options.output_image_path << "\n";
    os << std::left << std::setw(22) << "Warmup Iterations" << ": 1 (excluded from measurement)\n";
    os << std::left << std::setw(22) << "Benchmark Runs"    << ": " << stats.runs_count << " timed repetitions\n";

    double inlier_pct = (stats.raw_matches > 0) ? (100.0 * stats.inliers / stats.raw_matches) : 0.0;
    os << std::left << std::setw(22) << "Pipeline Telemetry" << ": "
       << "Kps A: " << stats.keypoints_left
       << " | Kps B: " << stats.keypoints_right
       << " | Matches: " << stats.raw_matches
       << " | Inliers: " << stats.inliers
       << " (" << std::fixed << std::setprecision(1) << inlier_pct << "%)\n";

    os << line_dash << "\n";
    os << std::left  << std::setw(46) << "Stage"
       << std::right << std::setw(14) << "Avg Time (ms)"
       << std::right << std::setw(14) << "Min Time (ms)"
       << std::right << std::setw(12) << "Share (%)\n";
    os << line_dash << "\n";

    auto printStageRow = [&](const std::string& name, double avg_ms, double min_ms) {
        double share = (stats.avg.total_kernel_ms > 0.0) ? (100.0 * avg_ms / stats.avg.total_kernel_ms) : 0.0;
        os << std::left  << std::setw(46) << name
           << std::right << std::setw(11) << std::fixed << std::setprecision(2) << avg_ms << " ms"
           << std::right << std::setw(11) << std::fixed << std::setprecision(2) << min_ms << " ms"
           << std::right << std::setw(11) << std::fixed << std::setprecision(1) << share << " %\n";
    };

    printStageRow("Stage 1: Preprocessing (Grayscale + Blur)", stats.avg.stage1_prep_ms, stats.min.stage1_prep_ms);
    printStageRow("Stage 2: Keypoint Detection (FAST)", stats.avg.stage2_fast_ms, stats.min.stage2_fast_ms);
    printStageRow("Stage 3: Feature Description (BRIEF-256)", stats.avg.stage3_brief_ms, stats.min.stage3_brief_ms);
    printStageRow("Stage 4: Feature Matching (Brute-Force)", stats.avg.stage4_matching_ms, stats.min.stage4_matching_ms);
    printStageRow("Stage 5: Homography Estimation (RANSAC DLT)", stats.avg.stage5_homography_ms, stats.min.stage5_homography_ms);
    printStageRow("Stage 6: Warping & Blending [Pending Stage 6]", stats.avg.stage6_warping_ms, stats.min.stage6_warping_ms);
    printStageRow("Host-Device Transfer (CUDA)", stats.avg.host_device_transfer_ms, stats.min.host_device_transfer_ms);

    os << line_dash << "\n";
    os << std::left  << std::setw(46) << "Total Processing Time (pure compute/kernel):"
       << std::right << std::setw(11) << std::fixed << std::setprecision(2) << stats.avg.total_kernel_ms << " ms"
       << std::right << std::setw(11) << std::fixed << std::setprecision(2) << stats.min.total_kernel_ms << " ms"
       << std::right << std::setw(11) << "100.0 %\n";

    os << line_dash << "\n";
    os << std::left << std::setw(46) << "Disk I/O Read Time (Images A & B)"
       << std::right << std::setw(11) << std::fixed << std::setprecision(2) << stats.io_read_ms << " ms"
       << "       (excluded from processing time)\n";
    os << std::left << std::setw(46) << "Disk I/O Write Time (Output Panorama)"
       << std::right << std::setw(11) << std::fixed << std::setprecision(2) << stats.io_write_ms << " ms"
       << "       (excluded from processing time)\n";
    os << std::left << std::setw(46) << "End-to-End Wall Clock Time"
       << std::right << std::setw(11) << std::fixed << std::setprecision(2) << stats.end_to_end_ms << " ms"
       << "       (Read + Warmup + " << stats.runs_count << " Runs + Write)\n";

    os << line_eq << "\n";
    os << "[NOTE] Stage 6 (Warping & Blending) is currently in development.\n"
       << "       Stages 1 through 5 executed successfully.\n"
       << "       The saved output image is an interim placeholder until Stage 6 is integrated.\n";
    os << line_eq << "\n\n";
}
