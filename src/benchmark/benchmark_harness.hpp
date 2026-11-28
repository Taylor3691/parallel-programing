/**
 * @file benchmark_harness.hpp
 * @brief Declarations for benchmark execution and performance reporting harness.
 * @authors Hoàng Ngọc (23120146), Lê Đức Thành (23120165)
 * @date 2026-10-26
 */

#pragma once

#include "ipipeline_runner.hpp"
#include "cli_options.hpp"

#include <iostream>
#include <string>

/**
 * @class BenchmarkHarness
 * @brief Manages pipeline warmup, timed repetitions, metrics aggregation, and report generation.
 * Compliant with Final.pdf Section 4.2.
 */
class BenchmarkHarness {
public:
    /**
     * @brief Run warmup and timed benchmark loop on the pipeline runner.
     * @param runner Pipeline implementation (V0, V1, etc.)
     * @param imgA Reference left image
     * @param imgB Right image
     * @param runs Number of timed runs (must be >= 1)
     * @param outFinalPanorama Output image produced by the pipeline
     * @return BenchmarkStats containing aggregated metrics
     */
    static BenchmarkStats execute(
        IPipelineRunner& runner,
        const ColorImage& imgA,
        const ColorImage& imgB,
        int runs,
        ColorImage& outFinalPanorama
    );

    /**
     * @brief Print standardized benchmark summary report table to stream.
     *        Each stage row is followed by its sub-step rows (indented).
     */
    static void printReport(
        std::ostream& os,
        const CliOptions& options,
        const IPipelineRunner& runner,
        const ColorImage& imgA,
        const ColorImage& imgB,
        const BenchmarkStats& stats
    );

    /**
     * @brief Export the aggregated statistics (avg/min/max of every timing field,
     *        telemetry and I/O times) to a JSON file for notebook analysis.
     * @return true on success
     */
    static bool writeJson(
        const std::string& path,
        const CliOptions& options,
        const IPipelineRunner& runner,
        const ColorImage& imgA,
        const ColorImage& imgB,
        const ColorImage& panorama,
        const BenchmarkStats& stats
    );
};
