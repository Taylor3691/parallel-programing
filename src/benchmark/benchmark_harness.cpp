/**
 * @file benchmark_harness.cpp
 * @brief Implementation of benchmark harness (warm-up, N repetitions, timing aggregation).
 * @authors Hoàng Ngọc (23120146), Lê Đức Thành (23120165)
 * @date 2026-10-26
 */

#include "benchmark_harness.hpp"

#include <iomanip>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>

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
        stats.gpu_name = runRes.gpu_name;
        stats.keypoints_left = runRes.keypoints_left;
        stats.keypoints_right = runRes.keypoints_right;
        stats.raw_matches = runRes.raw_matches;
        stats.inliers = runRes.inliers;
        stats.avg_inlier_error = runRes.avg_inlier_error;
        stats.homography = runRes.homography;
    }

    // 3. Aggregate avg / min / max over every timing field (stage totals and sub-steps)
    const auto& fields = stageTimingFields();
    for (const auto& f : fields) {
        stats.min.*f.member = 1e18;
        stats.max.*f.member = 0.0;
        stats.avg.*f.member = 0.0;
    }
    for (const auto& t : recordedTimings) {
        for (const auto& f : fields) {
            const double v = t.*f.member;
            stats.avg.*f.member += v;
            stats.min.*f.member = std::min(stats.min.*f.member, v);
            stats.max.*f.member = std::max(stats.max.*f.member, v);
        }
    }
    if (runs > 0) {
        for (const auto& f : fields) {
            stats.avg.*f.member /= runs;
        }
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
    os << std::left << std::setw(22) << "GPU Device"       << ": " << stats.gpu_name << "\n";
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

    auto printRow = [&](const std::string& name, double avg_ms, double min_ms) {
        double share = (stats.avg.total_kernel_ms > 0.0) ? (100.0 * avg_ms / stats.avg.total_kernel_ms) : 0.0;
        os << std::left  << std::setw(46) << name
           << std::right << std::setw(11) << std::fixed << std::setprecision(2) << avg_ms << " ms"
           << std::right << std::setw(11) << std::fixed << std::setprecision(2) << min_ms << " ms"
           << std::right << std::setw(11) << std::fixed << std::setprecision(1) << share << " %\n";
    };

    // Stage rows followed by their sub-step rows (taken from each stage's timing struct)
    for (const auto& f : stageTimingFields()) {
        if (std::strcmp(f.key, "total_kernel_ms") == 0) continue;
        std::string name = (f.level == 0) ? std::string(f.label) : std::string("    - ") + f.label;
        printRow(name, stats.avg.*f.member, stats.min.*f.member);
    }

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

    os << line_eq << "\n\n";
}

namespace {
std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\' || c == '"') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}
}  // namespace

bool BenchmarkHarness::writeJson(
    const std::string& path,
    const CliOptions& options,
    const IPipelineRunner& runner,
    const ColorImage& imgA,
    const ColorImage& imgB,
    const ColorImage& panorama,
    const BenchmarkStats& stats
) {
    std::error_code ec;
    auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);

    std::ofstream f(path);
    if (!f) return false;

    const auto& fields = stageTimingFields();
    auto writeBlock = [&](const char* name, const StageTimings& t, bool last) {
        f << "  \"" << name << "\": {";
        for (std::size_t i = 0; i < fields.size(); ++i) {
            f << "\"" << fields[i].key << "\": " << std::fixed << std::setprecision(4) << t.*fields[i].member;
            if (i + 1 < fields.size()) f << ", ";
        }
        f << "}" << (last ? "\n" : ",\n");
    };

    f << "{\n";
    f << "  \"version\": " << options.version << ",\n";
    f << "  \"version_name\": \"" << jsonEscape(runner.getVersionName()) << "\",\n";
    f << "  \"gpu_name\": \"" << jsonEscape(stats.gpu_name) << "\",\n";
    f << "  \"left_image\": \"" << jsonEscape(options.left_image_path) << "\",\n";
    f << "  \"right_image\": \"" << jsonEscape(options.right_image_path) << "\",\n";
    f << "  \"output_image\": \"" << jsonEscape(options.output_image_path) << "\",\n";
    f << "  \"width\": " << imgA.getWidth() << ", \"height\": " << imgA.getHeight() << ",\n";
    f << "  \"right_width\": " << imgB.getWidth() << ", \"right_height\": " << imgB.getHeight() << ",\n";
    f << "  \"panorama_width\": " << panorama.getWidth() << ", \"panorama_height\": " << panorama.getHeight() << ",\n";
    f << "  \"runs\": " << stats.runs_count << ",\n";
    f << "  \"keypoints_left\": " << stats.keypoints_left << ", \"keypoints_right\": " << stats.keypoints_right << ",\n";
    f << "  \"raw_matches\": " << stats.raw_matches << ", \"inliers\": " << stats.inliers
      << ", \"avg_inlier_error\": " << std::fixed << std::setprecision(4) << stats.avg_inlier_error << ",\n";
    f << "  \"homography\": [";
    for (int i = 0; i < 9; ++i) {
        f << std::fixed << std::setprecision(8) << stats.homography[i] << (i < 8 ? ", " : "");
    }
    f << "],\n";
    f << "  \"io_read_ms\": " << std::fixed << std::setprecision(4) << stats.io_read_ms
      << ", \"io_write_ms\": " << stats.io_write_ms
      << ", \"end_to_end_ms\": " << stats.end_to_end_ms << ",\n";
    writeBlock("avg", stats.avg, false);
    writeBlock("min", stats.min, false);
    writeBlock("max", stats.max, true);
    f << "}\n";
    return static_cast<bool>(f);
}
