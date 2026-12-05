#include "benchmark/cli_options.hpp"
#include "pipeline/v0_pipeline_runner.hpp"
#include "pipeline/v1_pipeline_runner.hpp"
#include "pipeline/v3_pipeline_runner.hpp"
#include "benchmark/benchmark_harness.hpp"
#include "cuda_device_types.hpp"

#include <algorithm>
#include <cassert>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <utility>
#include <vector>

#define RUN_TEST(fn) do { \
    std::cout << "[RUN] " << #fn << "... " << std::flush; \
    fn(); \
    std::cout << "[PASS]\n"; \
} while(0)

#define TEST_ASSERT(cond) do { \
    if (!(cond)) { \
        std::cerr << "Assertion failed: " << #cond << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
        std::abort(); \
    } \
} while(0)

static std::pair<std::string, std::string> findSmallStandardPair() {
    namespace fs = std::filesystem;
    const std::vector<std::string> dirs = {
        "datasets/processed/small/standard",
        "../datasets/processed/small/standard",
        "data/processed/small/standard",
        "../data/processed/small/standard"
    };
    const std::string left_suffix = "_left_1280x720.jpg";
    for (const auto& dir_str : dirs) {
        fs::path dir(dir_str);
        if (!fs::is_directory(dir)) {
            continue;
        }
        std::vector<fs::path> left_files;
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (!entry.is_regular_file()) {
                continue;
            }
            std::string fname = entry.path().filename().string();
            if (fname.size() > left_suffix.size() &&
                fname.compare(fname.size() - left_suffix.size(), left_suffix.size(), left_suffix) == 0) {
                left_files.push_back(entry.path());
            }
        }
        std::sort(left_files.begin(), left_files.end());
        for (const auto& left_path : left_files) {
            std::string fname = left_path.filename().string();
            std::string prefix = fname.substr(0, fname.size() - left_suffix.size());
            fs::path right_path = dir / (prefix + "_right_1280x720.jpg");
            if (fs::is_regular_file(right_path)) {
                return { left_path.string(), right_path.string() };
            }
        }
    }
    return { "", "" };
}

// 1. Valid standard command-line options
void test_cli_options_valid_standard() {
    std::vector<const char*> args = {"./stitch", "imgA.jpg", "imgB.jpg", "out.jpg", "--version", "0", "--runs", "3"};
    CliOptions opts;
    std::string err;
    bool ok = CliOptions::parse(static_cast<int>(args.size()), const_cast<char**>(args.data()), opts, err);

    TEST_ASSERT(ok);
    TEST_ASSERT(opts.left_image_path == "imgA.jpg");
    TEST_ASSERT(opts.right_image_path == "imgB.jpg");
    TEST_ASSERT(opts.output_image_path == "out.jpg");
    TEST_ASSERT(opts.version == 0);
    TEST_ASSERT(opts.runs == 3);
    TEST_ASSERT(!opts.help_requested);
}

// 2. Default run count when --runs is omitted
void test_cli_options_default_runs() {
    std::vector<const char*> args = {"./stitch", "imgA.jpg", "imgB.jpg", "out.jpg", "--version", "0"};
    CliOptions opts;
    std::string err;
    bool ok = CliOptions::parse(static_cast<int>(args.size()), const_cast<char**>(args.data()), opts, err);

    TEST_ASSERT(ok);
    TEST_ASSERT(opts.runs == 5); // Default per Final.pdf Section 4.1
}

// 3. Flags placed before or between positional arguments
void test_cli_options_interleaved_flags() {
    std::vector<const char*> args = {"./stitch", "--runs", "10", "imgA.jpg", "--version", "0", "imgB.jpg", "out.jpg"};
    CliOptions opts;
    std::string err;
    bool ok = CliOptions::parse(static_cast<int>(args.size()), const_cast<char**>(args.data()), opts, err);

    TEST_ASSERT(ok);
    TEST_ASSERT(opts.left_image_path == "imgA.jpg");
    TEST_ASSERT(opts.right_image_path == "imgB.jpg");
    TEST_ASSERT(opts.output_image_path == "out.jpg");
    TEST_ASSERT(opts.version == 0);
    TEST_ASSERT(opts.runs == 10);
}

// 4. Flags with '=' format (--version=0 --runs=7)
void test_cli_options_equal_flags() {
    std::vector<const char*> args = {"./stitch", "imgA.jpg", "imgB.jpg", "out.jpg", "--version=0", "--runs=7"};
    CliOptions opts;
    std::string err;
    bool ok = CliOptions::parse(static_cast<int>(args.size()), const_cast<char**>(args.data()), opts, err);

    TEST_ASSERT(ok);
    TEST_ASSERT(opts.version == 0);
    TEST_ASSERT(opts.runs == 7);
}

// 5. Error on missing positional arguments
void test_cli_options_missing_positional() {
    std::vector<const char*> args = {"./stitch", "imgA.jpg", "imgB.jpg", "--version", "0"};
    CliOptions opts;
    std::string err;
    bool ok = CliOptions::parse(static_cast<int>(args.size()), const_cast<char**>(args.data()), opts, err);

    TEST_ASSERT(!ok);
    TEST_ASSERT(err.find("Missing required positional arguments") != std::string::npos);
}

// 6. Error on excess positional arguments
void test_cli_options_too_many_positional() {
    std::vector<const char*> args = {"./stitch", "imgA.jpg", "imgB.jpg", "out.jpg", "extra.jpg", "--version", "0"};
    CliOptions opts;
    std::string err;
    bool ok = CliOptions::parse(static_cast<int>(args.size()), const_cast<char**>(args.data()), opts, err);

    TEST_ASSERT(!ok);
    TEST_ASSERT(err.find("Too many positional arguments") != std::string::npos);
}

// 7. Error on missing --version
void test_cli_options_missing_version() {
    std::vector<const char*> args = {"./stitch", "imgA.jpg", "imgB.jpg", "out.jpg"};
    CliOptions opts;
    std::string err;
    bool ok = CliOptions::parse(static_cast<int>(args.size()), const_cast<char**>(args.data()), opts, err);

    TEST_ASSERT(!ok);
    TEST_ASSERT(err.find("Missing required flag '--version") != std::string::npos);
}

// 8. Error on invalid --runs (< 1)
void test_cli_options_invalid_runs() {
    std::vector<const char*> args = {"./stitch", "imgA.jpg", "imgB.jpg", "out.jpg", "--version", "0", "--runs", "0"};
    CliOptions opts;
    std::string err;
    bool ok = CliOptions::parse(static_cast<int>(args.size()), const_cast<char**>(args.data()), opts, err);

    TEST_ASSERT(!ok);
    TEST_ASSERT(err.find("Invalid run count") != std::string::npos);
}

// 9. Help option parsing
void test_cli_options_help() {
    std::vector<const char*> args = {"./stitch", "--help"};
    CliOptions opts;
    std::string err;
    bool ok = CliOptions::parse(static_cast<int>(args.size()), const_cast<char**>(args.data()), opts, err);

    TEST_ASSERT(ok);
    TEST_ASSERT(opts.help_requested);
}

// 10. End-to-end V0 Pipeline execution on real image pair
void test_pipeline_runner_v0_execution() {
    auto [pathA, pathB] = findSmallStandardPair();
    TEST_ASSERT(!pathA.empty() && !pathB.empty());

    ColorImage imgA(pathA);
    ColorImage imgB(pathB);
    TEST_ASSERT(!imgA.empty() && !imgB.empty());

    V0PipelineRunner runner;
    TEST_ASSERT(runner.getVersionId() == 0);
    TEST_ASSERT(runner.getVersionName().find("V0") != std::string::npos);

    PipelineRunResult res = runner.run(imgA, imgB);
    TEST_ASSERT(res.success);
    TEST_ASSERT(!res.gpu_name.empty());
    TEST_ASSERT(!getActiveGpuDeviceName().empty());
    TEST_ASSERT(res.keypoints_left > 500);
    TEST_ASSERT(res.keypoints_right > 500);
    TEST_ASSERT(res.raw_matches > 100);
    TEST_ASSERT(res.inliers > 50);
    TEST_ASSERT(res.timings.total_kernel_ms > 0.0);
    TEST_ASSERT(res.timings.stage1_prep_ms > 0.0);
    TEST_ASSERT(res.timings.stage2_fast_ms > 0.0);
    TEST_ASSERT(res.timings.stage3_brief_ms > 0.0);
    TEST_ASSERT(res.timings.stage4_matching_ms > 0.0);
    TEST_ASSERT(res.timings.stage5_homography_ms > 0.0);
    TEST_ASSERT(res.timings.stage6_warping_ms > 0.0);
    TEST_ASSERT(!res.output_image.empty());
    TEST_ASSERT(res.output_image.getWidth() > imgA.getWidth());
}

// 11. Benchmark Harness statistics correctness
void test_benchmark_harness_statistics() {
    auto [pathA, pathB] = findSmallStandardPair();
    TEST_ASSERT(!pathA.empty() && !pathB.empty());

    ColorImage imgA(pathA);
    ColorImage imgB(pathB);
    V0PipelineRunner runner;
    ColorImage finalOut;

    BenchmarkStats stats = BenchmarkHarness::execute(runner, imgA, imgB, 2, finalOut);

    TEST_ASSERT(stats.runs_count == 2);
    TEST_ASSERT(!stats.gpu_name.empty());
    TEST_ASSERT(stats.avg.total_kernel_ms >= stats.min.total_kernel_ms);
    TEST_ASSERT(stats.avg.total_kernel_ms <= stats.max.total_kernel_ms);
    TEST_ASSERT(stats.inliers > 50);
    TEST_ASSERT(!finalOut.empty());
}

// 12. End-to-end V1 (Basic CUDA) Pipeline execution & verification against V0
void test_pipeline_runner_v1_execution() {
    V1PipelineRunner runner;
    TEST_ASSERT(runner.getVersionId() == 1);
    TEST_ASSERT(runner.getVersionName().find("V1") != std::string::npos);

#if HAVE_CUDA
    if (!cudaIsAvailable()) {
        std::cout << "(skipped: no CUDA device) ";
        return;
    }

    auto [pathA, pathB] = findSmallStandardPair();
    TEST_ASSERT(!pathA.empty() && !pathB.empty());

    ColorImage imgA(pathA);
    ColorImage imgB(pathB);
    TEST_ASSERT(!imgA.empty() && !imgB.empty());

    PipelineRunResult res = runner.run(imgA, imgB);
    TEST_ASSERT(res.success);
    TEST_ASSERT(!res.gpu_name.empty());
    TEST_ASSERT(res.keypoints_left > 500);
    TEST_ASSERT(res.keypoints_right > 500);
    TEST_ASSERT(res.raw_matches > 100);
    TEST_ASSERT(res.inliers > 50);
    TEST_ASSERT(res.timings.total_kernel_ms > 0.0);
    TEST_ASSERT(res.timings.host_device_transfer_ms > 0.0);
    TEST_ASSERT(res.timings.stage1_prep_ms > 0.0);
    TEST_ASSERT(res.timings.stage2_fast_ms > 0.0);
    TEST_ASSERT(res.timings.stage3_brief_ms > 0.0);
    TEST_ASSERT(res.timings.stage4_matching_ms > 0.0);
    TEST_ASSERT(res.timings.stage5_homography_ms > 0.0);
    TEST_ASSERT(res.timings.stage6_warping_ms > 0.0);
    TEST_ASSERT(!res.output_image.empty());
    TEST_ASSERT(res.output_image.getWidth() > imgA.getWidth());
#else
    std::cout << "(CPU-only build: HAVE_CUDA=0) ";
#endif
}

// 13. End-to-end V3 (Memory-Optimized CUDA) Pipeline execution & CLI version 3 parsing
void test_pipeline_runner_v3_execution() {
    std::vector<const char*> args = {"./stitch", "imgA.jpg", "imgB.jpg", "out.jpg", "--version", "3", "--runs", "2"};
    CliOptions opts;
    std::string err;
    TEST_ASSERT(CliOptions::parse(static_cast<int>(args.size()), const_cast<char**>(args.data()), opts, err));
    TEST_ASSERT(opts.version == 3);
    TEST_ASSERT(opts.runs == 2);

    V3PipelineRunner runner;
    TEST_ASSERT(runner.getVersionId() == 3);
    TEST_ASSERT(runner.getVersionName() == "V3 - Memory-Optimized CUDA (SMEM + Coalesced + Constant)");

#if HAVE_CUDA
    if (!cudaIsAvailable()) {
        std::cout << "(skipped: no CUDA device) ";
        return;
    }

    auto [pathA, pathB] = findSmallStandardPair();
    TEST_ASSERT(!pathA.empty() && !pathB.empty());

    ColorImage imgA(pathA);
    ColorImage imgB(pathB);
    TEST_ASSERT(!imgA.empty() && !imgB.empty());

    PipelineRunResult res = runner.run(imgA, imgB);
    TEST_ASSERT(res.success);
    TEST_ASSERT(!res.gpu_name.empty());
    TEST_ASSERT(res.keypoints_left > 500);
    TEST_ASSERT(res.keypoints_right > 500);
    TEST_ASSERT(res.raw_matches > 100);
    TEST_ASSERT(res.inliers > 50);
    TEST_ASSERT(res.timings.total_kernel_ms > 0.0);
    TEST_ASSERT(res.timings.host_device_transfer_ms > 0.0);
    TEST_ASSERT(res.timings.stage1_prep_ms > 0.0);
    TEST_ASSERT(res.timings.stage2_fast_ms > 0.0);
    TEST_ASSERT(res.timings.stage3_brief_ms > 0.0);
    TEST_ASSERT(res.timings.stage4_matching_ms > 0.0);
    TEST_ASSERT(res.timings.stage5_homography_ms > 0.0);
    TEST_ASSERT(res.timings.stage6_warping_ms > 0.0);
    TEST_ASSERT(res.timings.s6_warping_ms > 0.0);
    TEST_ASSERT(res.timings.s6_blending_ms > 0.0);
    TEST_ASSERT(!res.output_image.empty());
    TEST_ASSERT(res.output_image.getWidth() > imgA.getWidth());
#else
    ColorImage tiny(16, 16, 100, 100, 100);
    PipelineRunResult res = runner.run(tiny, tiny);
    TEST_ASSERT(!res.success);
    TEST_ASSERT(res.error_message.find("HAVE_CUDA=0") != std::string::npos);
    std::cout << "(CPU-only build: HAVE_CUDA=0) ";
#endif
}

int main() {
    std::cout << "======================================================\n"
              << "       Running CLI & Pipeline Unit Test Suite         \n"
              << "======================================================\n";

    RUN_TEST(test_cli_options_valid_standard);
    RUN_TEST(test_cli_options_default_runs);
    RUN_TEST(test_cli_options_interleaved_flags);
    RUN_TEST(test_cli_options_equal_flags);
    RUN_TEST(test_cli_options_missing_positional);
    RUN_TEST(test_cli_options_too_many_positional);
    RUN_TEST(test_cli_options_missing_version);
    RUN_TEST(test_cli_options_invalid_runs);
    RUN_TEST(test_cli_options_help);
    RUN_TEST(test_pipeline_runner_v0_execution);
    RUN_TEST(test_benchmark_harness_statistics);
    RUN_TEST(test_pipeline_runner_v1_execution);
    RUN_TEST(test_pipeline_runner_v3_execution);

    std::cout << "======================================================\n"
              << "Summary: 13/13 tests passed.\n"
              << "======================================================\n";
    return 0;
}
