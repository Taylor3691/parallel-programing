/**
 * @file cli_options.hpp
 * @brief Command-line interface argument parser and validation for ./stitch.
 * @authors Lê Đức Thành (23120165)
 * @date 2026-10-25
 */

#pragma once

#include <string>
#include <vector>
#include <iostream>
#include <sstream>

/**
 * @struct CliOptions
 * @brief Structured configuration parsed from command-line arguments.
 *
 * Syntax:
 *   ./stitch <left_image> <right_image> <output_image> --version <0|1|2|3|...> [--runs N]
 */
struct CliOptions {
    std::string left_image_path;
    std::string right_image_path;
    std::string output_image_path;
    int version = -1;            // Required flag: --version <V>
    int runs = 5;                // Optional flag: [--runs N], default = 5
    bool help_requested = false;
    bool has_version = false;

    /**
     * @brief Print standardized usage guide to an output stream.
     */
    static void printUsage(std::ostream& os = std::cout) {
        os << "========================================================================\n"
           << " CSC14120 - Panorama Image Stitching\n"
           << "========================================================================\n"
           << "Usage:\n"
           << "  ./stitch <left_image> <right_image> <output_image> --version <0|1|2|3|...> [--runs N]\n\n"
           << "Positional arguments:\n"
           << "  <left_image>        Path to left RGB image (Image A, reference frame)\n"
           << "  <right_image>       Path to right RGB image (Image B, to be warped onto A)\n"
           << "  <output_image>      Path to output panorama image (e.g. .jpg, .png)\n\n"
           << "Required options:\n"
           << "  --version <0|1|...> Implementation version:\n"
           << "                        0: V0 - Sequential CPU (Single-thread reference)\n"
           << "                        1: V1 - Basic CUDA (6-stage GPU kernels)\n"
           << "                        2: V2 - Device-Resident CUDA (Pinned + 2 Streams)\n"
           << "                        3: V3 - Memory-Optimized CUDA (SMEM + Coalesced + Constant)\n"
           << "                        4: V4 - Algorithmic CUDA (Stage 2 SMEM FAST-9 + Scan Radix Sort)\n\n"
           << "Optional options:\n"
           << "  --runs <N>          Number of timed benchmark repetitions (default: 5)\n"
           << "  -h, --help          Show this help message and exit\n"
           << "========================================================================\n";
    }

    /**
     * @brief Parses and validates command-line arguments.
     * @param argc Argument count
     * @param argv Argument vector
     * @param outOptions Resulting CliOptions struct
     * @param outError Error message if parsing or validation fails
     * @return true on success, false on error
     */
    static bool parse(int argc, char** argv, CliOptions& outOptions, std::string& outError) {
        std::vector<std::string> positionals;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];

            if (arg == "-h" || arg == "--help") {
                outOptions.help_requested = true;
                return true;
            }
            else if (arg == "--version") {
                if (i + 1 >= argc) {
                    outError = "Missing value for option '--version'.";
                    return false;
                }
                std::string val = argv[++i];
                try {
                    outOptions.version = std::stoi(val);
                    outOptions.has_version = true;
                }
                catch (...) {
                    outError = "Invalid integer value for '--version': '" + val + "'.";
                    return false;
                }
            }
            else if (arg.rfind("--version=", 0) == 0) {
                std::string val = arg.substr(10);
                try {
                    outOptions.version = std::stoi(val);
                    outOptions.has_version = true;
                }
                catch (...) {
                    outError = "Invalid integer value for '--version': '" + val + "'.";
                    return false;
                }
            }
            else if (arg == "--runs") {
                if (i + 1 >= argc) {
                    outError = "Missing value for option '--runs'.";
                    return false;
                }
                std::string val = argv[++i];
                try {
                    outOptions.runs = std::stoi(val);
                }
                catch (...) {
                    outError = "Invalid integer value for '--runs': '" + val + "'.";
                    return false;
                }
            }
            else if (arg.rfind("--runs=", 0) == 0) {
                std::string val = arg.substr(7);
                try {
                    outOptions.runs = std::stoi(val);
                }
                catch (...) {
                    outError = "Invalid integer value for '--runs': '" + val + "'.";
                    return false;
                }
            }
            else if (!arg.empty() && arg[0] == '-') {
                outError = "Unknown option: '" + arg + "'. Run with '--help' for usage.";
                return false;
            }
            else {
                positionals.push_back(arg);
            }
        }

        // Validate positional arguments
        if (positionals.size() < 3) {
            std::ostringstream oss;
            oss << "Missing required positional arguments. Expected 3 (<left_image> <right_image> <output_image>), received "
                << positionals.size() << ".";
            outError = oss.str();
            return false;
        }

        if (positionals.size() > 3) {
            std::ostringstream oss;
            oss << "Too many positional arguments. Expected 3 (<left_image> <right_image> <output_image>), received "
                << positionals.size() << ".";
            outError = oss.str();
            return false;
        }

        outOptions.left_image_path = positionals[0];
        outOptions.right_image_path = positionals[1];
        outOptions.output_image_path = positionals[2];

        // Validate --version presence
        if (!outOptions.has_version) {
            outError = "Missing required flag '--version <0|1|2|3|...>'.";
            return false;
        }

        if (outOptions.version < 0) {
            outError = "Invalid version ID: " + std::to_string(outOptions.version) + ". Must be >= 0.";
            return false;
        }

        // Validate --runs
        if (outOptions.runs < 1) {
            outError = "Invalid run count: " + std::to_string(outOptions.runs) + ". Must be >= 1.";
            return false;
        }

        return true;
    }
};
