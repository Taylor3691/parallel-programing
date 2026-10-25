#pragma once

#include "ipipeline_runner.hpp"
#include "cli_options.hpp"

#include <iostream>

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
     */
    static void printReport(
        std::ostream& os,
        const CliOptions& options,
        const IPipelineRunner& runner,
        const ColorImage& imgA,
        const ColorImage& imgB,
        const BenchmarkStats& stats
    );
};
