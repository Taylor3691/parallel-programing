/**
 * @file main.cpp
 * @brief Main entry point for the ./stitch CLI executable.
 * @authors Hoàng Ngọc (23120146), Lê Đức Thành (23120165)
 * @date 2026-10-26
 */

#include "benchmark/cli_options.hpp"
#include "pipeline/v0_pipeline_runner.hpp"
#include "pipeline/v1_pipeline_runner.hpp"
#include "pipeline/v2_pipeline_runner.hpp"
#include "pipeline/v3_pipeline_runner.hpp"
#include "pipeline/v4_pipeline_runner.hpp"
#include "benchmark/benchmark_harness.hpp"
#include "cuda_device_types.hpp"

#include <iostream>
#include <chrono>
#include <filesystem>
#include <memory>
#include <iomanip>

int main(int argc, char** argv) {
    auto wall_clock_start = std::chrono::high_resolution_clock::now();

    // 1. Parse command line arguments
    CliOptions options;
    std::string parse_error;
    if (!CliOptions::parse(argc, argv, options, parse_error)) {
        std::cerr << "Error: " << parse_error << "\n\n";
        CliOptions::printUsage(std::cerr);
        return 1;
    }

    if (options.help_requested) {
        CliOptions::printUsage(std::cout);
        return 0;
    }

    // 2. Select and instantiate the requested pipeline version
    std::unique_ptr<IPipelineRunner> runner;
    if (options.version == 0) {
        runner = std::make_unique<V0PipelineRunner>();
    }
    else if (options.version == 1) {
#if HAVE_CUDA
        if (!cudaIsAvailable()) {
            std::cerr << "Error: Version 1 (Basic CUDA) requires a CUDA-capable GPU, "
                      << "but no CUDA device was detected.\n";
            return 1;
        }
        runner = std::make_unique<V1PipelineRunner>();
#else
        std::cerr << "Error: Version 1 (Basic CUDA) is unavailable because this binary "
                  << "was built without CUDA support (HAVE_CUDA=0).\n"
                  << "Rebuild with a CUDA compiler (nvcc) to enable --version 1.\n";
        return 1;
#endif
    }
    else if (options.version == 2) {
#if HAVE_CUDA
        if (!cudaIsAvailable()) {
            std::cerr << "Error: Version 2 (Device-Resident CUDA) requires a CUDA-capable GPU, "
                      << "but no CUDA device was detected.\n";
            return 1;
        }
        runner = std::make_unique<V2PipelineRunner>();
#else
        std::cerr << "Error: Version 2 (Device-Resident CUDA) is unavailable because this binary "
                  << "was built without CUDA support (HAVE_CUDA=0).\n"
                  << "Rebuild with a CUDA compiler (nvcc) to enable --version 2.\n";
        return 1;
#endif
    }
    else if (options.version == 3) {
#if HAVE_CUDA
        if (!cudaIsAvailable()) {
            std::cerr << "Error: Version 3 (Memory-Optimized CUDA) requires a CUDA-capable GPU, "
                      << "but no CUDA device was detected.\n";
            return 1;
        }
        runner = std::make_unique<V3PipelineRunner>();
#else
        std::cerr << "Error: Version 3 (Memory-Optimized CUDA) is unavailable because this binary "
                  << "was built without CUDA support (HAVE_CUDA=0).\n"
                  << "Rebuild with a CUDA compiler (nvcc) to enable --version 3.\n";
        return 1;
#endif
    }
    else if (options.version == 4) {
#if HAVE_CUDA
        if (!cudaIsAvailable()) {
            std::cerr << "Error: Version 4 (Algorithmic CUDA) requires a CUDA-capable GPU, "
                      << "but no CUDA device was detected.\n";
            return 1;
        }
        runner = std::make_unique<V4PipelineRunner>();
#else
        std::cerr << "Error: Version 4 (Algorithmic CUDA) is unavailable because this binary "
                  << "was built without CUDA support (HAVE_CUDA=0).\n"
                  << "Rebuild with a CUDA compiler (nvcc) to enable --version 4.\n";
        return 1;
#endif
    }
    else {
        std::cerr << "Error: Version " << options.version << " is not supported.\n"
                  << "Currently supported versions:\n"
                  << "  --version 0: Sequential CPU Reference\n"
                  << "  --version 1: Basic CUDA (6-stage GPU kernels)\n"
                  << "  --version 2: Device-Resident CUDA (Pinned Memory + 2 Streams)\n"
                  << "  --version 3: Memory-Optimized CUDA (SMEM + Coalesced + Constant)\n"
                  << "  --version 4: Algorithmic CUDA (Stage 2 SMEM FAST-9 + Scan Radix Sort)\n";
        return 1;
    }

    std::cout << "========================================================================\n"
              << " Initializing Stitching Benchmark\n"
              << " Version: " << runner->getVersionName() << "\n"
              << " Repetitions: " << options.runs << "\n"
              << "========================================================================\n";

    // 3. Image loading (Disk I/O timed separately, strictly excluded from pipeline processing)
    std::cout << "[I/O] Loading input images from disk...\n";
    auto read_start = std::chrono::high_resolution_clock::now();
    ColorImage imgA(options.left_image_path);
    ColorImage imgB(options.right_image_path);
    auto read_end = std::chrono::high_resolution_clock::now();
    double io_read_ms = std::chrono::duration<double, std::milli>(read_end - read_start).count();

    if (imgA.empty()) {
        std::cerr << "Error: Failed to load left image from '" << options.left_image_path << "'.\n";
        return 1;
    }
    if (imgB.empty()) {
        std::cerr << "Error: Failed to load right image from '" << options.right_image_path << "'.\n";
        return 1;
    }

    std::cout << "[I/O] Left image  (A): " << imgA.getWidth() << "x" << imgA.getHeight() << "\n"
              << "[I/O] Right image (B): " << imgB.getWidth() << "x" << imgB.getHeight() << "\n"
              << "[I/O] Image read time: " << std::fixed << std::setprecision(2) << io_read_ms << " ms\n\n";

    // 4. Run benchmark harness (1 warmup + N repetitions)
    ColorImage outputPanorama;
    BenchmarkStats stats;
    try {
        stats = BenchmarkHarness::execute(*runner, imgA, imgB, options.runs, outputPanorama);
    }
    catch (const std::exception& e) {
        std::cerr << "\nBenchmark execution failed: " << e.what() << "\n";
        return 1;
    }

    // 5. Image saving (Disk I/O timed separately, strictly excluded from pipeline processing)
    std::cout << "\n[I/O] Saving output image to: " << options.output_image_path << "...\n";
    auto write_start = std::chrono::high_resolution_clock::now();
    bool save_ok = outputPanorama.save(options.output_image_path);
    auto write_end = std::chrono::high_resolution_clock::now();
    double io_write_ms = std::chrono::duration<double, std::milli>(write_end - write_start).count();

    if (!save_ok) {
        std::cerr << "Warning: Failed to save output image to '" << options.output_image_path << "'.\n";
    }
    else {
        std::cout << "[I/O] Output image saved successfully ("
                  << std::fixed << std::setprecision(2) << io_write_ms << " ms).\n";
    }

    // 6. Record overall wall clock time and export JSON timing report next to output image
    auto wall_clock_end = std::chrono::high_resolution_clock::now();
    stats.io_read_ms = io_read_ms;
    stats.io_write_ms = io_write_ms;
    stats.end_to_end_ms = std::chrono::duration<double, std::milli>(wall_clock_end - wall_clock_start).count();

    std::filesystem::path json_path(options.output_image_path);
    json_path.replace_extension(".json");
    BenchmarkHarness::writeJson(json_path.string(), options, *runner, imgA, imgB, outputPanorama, stats);

    // 7. Print formatted summary report
    BenchmarkHarness::printReport(std::cout, options, *runner, imgA, imgB, stats);

    return 0;
}
