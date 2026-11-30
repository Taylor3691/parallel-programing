/**
 * @file test_v1_stage4.cpp
 * @brief Exactness tests and multi-resolution benchmark for Stage 4 V1 (Basic CUDA) vs V0 (CPU).
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-11-30
 */

#include "V0-BRIEF.hpp"
#include "V0-FAST.hpp"
#include "V0-mactching.hpp"
#include "V0-preprocessing.hpp"
#include "V1-matching.hpp"
#include "cuda_device_types.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

/// Compares V0 and V1 outputs field by field; floats are compared bit-for-bit.
void assertExact(const Stage4Output& v0, const Stage4Output& v1, const std::string& context) {
    auto fail = [&](const std::string& what) {
        throw std::runtime_error("[" + context + "] " + what);
    };
    if (v0.query_count != v1.query_count) {
        fail("query_count mismatch");
    }
    if (v0.candidate_count != v1.candidate_count) {
        fail("candidate_count mismatch");
    }
    if (v0.rejected_count != v1.rejected_count) {
        std::ostringstream oss;
        oss << "rejected_count mismatch: V0=" << v0.rejected_count << " vs V1=" << v1.rejected_count;
        fail(oss.str());
    }
    if (v0.matches.size() != v1.matches.size()) {
        std::ostringstream oss;
        oss << "matches.size() mismatch: V0=" << v0.matches.size() << " vs V1=" << v1.matches.size();
        fail(oss.str());
    }
    for (std::size_t i = 0; i < v0.matches.size(); ++i) {
        const Match& a = v0.matches[i];
        const Match& b = v1.matches[i];
        const bool same_ratio = std::memcmp(&a.ratio, &b.ratio, sizeof(float)) == 0;
        if (a.index_a != b.index_a || a.index_b != b.index_b || a.distance != b.distance || !same_ratio) {
            std::ostringstream oss;
            oss << "match mismatch at " << i
                << ": V0=(" << a.index_a << "," << a.index_b << "," << a.distance << "," << a.ratio
                << ") vs V1=(" << b.index_a << "," << b.index_b << "," << b.distance << "," << b.ratio << ")";
            fail(oss.str());
        }
    }
}

DescribedKeypoint makeRandomDescriptor(std::mt19937& rng) {
    DescribedKeypoint dk;
    for (std::size_t w = 0; w < BriefDescriptor::kWordCount; ++w) {
        dk.descriptor.words[w] = rng();
    }
    return dk;
}

void flipRandomBits(DescribedKeypoint& dk, int count, std::mt19937& rng) {
    for (int k = 0; k < count; ++k) {
        const std::uint32_t bit = rng() % 256u;
        dk.descriptor.words[bit / 32u] ^= (1u << (bit % 32u));
    }
}

/// A random; B alternates between noisy copies of A entries (real matches) and random descriptors.
Stage4Input makeSyntheticInput(std::size_t num_a, std::size_t num_b, std::uint32_t seed) {
    std::mt19937 rng(seed);
    Stage4Input in;
    for (std::size_t i = 0; i < num_a; ++i) {
        in.descriptors_a.push_back(makeRandomDescriptor(rng));
    }
    for (std::size_t j = 0; j < num_b; ++j) {
        if (j % 2 == 0 && num_a > 0) {
            DescribedKeypoint dk = in.descriptors_a[(j * 7) % num_a];
            flipRandomBits(dk, static_cast<int>(j % 40), rng);
            in.descriptors_b.push_back(dk);
        } else {
            in.descriptors_b.push_back(makeRandomDescriptor(rng));
        }
    }
    return in;
}

void compareRun(const Stage4Input& in, const MatchingConfig& cfg, const std::string& context) {
    const Stage4Output v0 = V0__matching_brute_force(in, cfg);
    double transfer_ms = 0.0;
    const Stage4Output v1 = V1_match(in, cfg, &transfer_ms);
    assertExact(v0, v1, context);
    if (in.empty()) {
        require(transfer_ms == 0.0, context + ": expected zero transfer_ms for empty input");
    } else {
        require(transfer_ms > 0.0, context + ": expected positive transfer_ms");
    }
}

void testSyntheticRandom() {
    const Stage4Input in = makeSyntheticInput(2000, 2000, 12345u);
    std::size_t last_matches = 0;
    for (int cc = 0; cc < 2; ++cc) {
        for (int sort = 0; sort < 2; ++sort) {
            MatchingConfig cfg;
            cfg.cross_check = (cc != 0);
            cfg.sort_by_distance = (sort != 0);
            const std::string ctx = std::string("SyntheticRandom cross_check=") + (cc ? "1" : "0") +
                                    " sort=" + (sort ? "1" : "0");
            const Stage4Output v0 = V0__matching_brute_force(in, cfg);
            const Stage4Output v1 = V1_match(in, cfg);
            assertExact(v0, v1, ctx);
            require(!v1.matches.empty(), ctx + ": expected some matches");
            last_matches = v1.matches.size();
        }
    }
    std::cout << "[PASS] testSyntheticRandom (2000x2000, 4 config combos, last=" << last_matches
              << " matches, 100% exact)\n";
}

void testEdgeCases() {
    const MatchingConfig cfg;

    // Empty A / empty B
    compareRun(makeSyntheticInput(0, 50, 1u), cfg, "N_A=0");
    compareRun(makeSyntheticInput(50, 0, 2u), cfg, "N_B=0");
    compareRun(makeSyntheticInput(0, 0, 3u), cfg, "both empty");

    // Single candidate: ratio test skipped, ratio = best / 999999 sentinel
    compareRun(makeSyntheticInput(100, 1, 4u), cfg, "N_B=1");
    {
        MatchingConfig c = cfg;
        c.cross_check = true;
        compareRun(makeSyntheticInput(100, 1, 4u), c, "N_B=1 cross_check");
    }

    // Single query
    compareRun(makeSyntheticInput(1, 200, 5u), cfg, "N_A=1");

    // Duplicated descriptors in B (ties -> lowest index must win)
    {
        Stage4Input in = makeSyntheticInput(64, 64, 6u);
        for (std::size_t j = 0; j < in.descriptors_b.size(); ++j) {
            in.descriptors_b[j] = in.descriptors_b[j % 4];
        }
        MatchingConfig c = cfg;
        c.ratio_threshold = 1.0f;
        compareRun(in, c, "DuplicatedB");
        c.cross_check = true;
        compareRun(in, c, "DuplicatedB cross_check");
    }

    // All-identical descriptors (best = second = 0)
    {
        Stage4Input in;
        std::mt19937 rng(7u);
        const DescribedKeypoint same = makeRandomDescriptor(rng);
        in.descriptors_a.assign(40, same);
        in.descriptors_b.assign(40, same);
        compareRun(in, cfg, "AllIdentical");
        MatchingConfig c = cfg;
        c.cross_check = true;
        compareRun(in, c, "AllIdentical cross_check");
    }

    // Absolute distance threshold rejects most matches
    {
        MatchingConfig c = cfg;
        c.max_hamming_distance = 40;
        compareRun(makeSyntheticInput(500, 500, 8u), c, "MaxHamming=40");
    }

    // Permissive ratio threshold
    {
        MatchingConfig c = cfg;
        c.ratio_threshold = 1.0f;
        compareRun(makeSyntheticInput(500, 500, 9u), c, "Ratio=1.0");
    }

    // N_A not a multiple of the block size (256) -> exercises the bounds check
    {
        MatchingConfig c = cfg;
        compareRun(makeSyntheticInput(257, 300, 10u), c, "N_A=257");
        c.cross_check = true;
        compareRun(makeSyntheticInput(257, 300, 10u), c, "N_A=257 cross_check");
    }

    std::cout << "[PASS] testEdgeCases (100% exact)\n";
}

struct ResolutionBenchSpec {
    std::string name;
    std::string suffix;
};

void runRealDatasetVerificationAndBenchmark() {
    int total_pairs = 0;
    const std::vector<ResolutionBenchSpec> resolutions = {
        { "small",  "1280x720" },
        { "medium", "1920x1080" },
        { "large",  "3840x2160" }
    };

    fs::path dataset_root;
    if (fs::exists("datasets/processed/small/standard")) {
        dataset_root = fs::path("datasets/processed");
    } else if (fs::exists("data/processed/small/standard")) {
        dataset_root = fs::path("data/processed");
    } else {
        std::cout << "[SKIP] Neither datasets/processed/ nor data/processed/ found; skipping real-image benchmark.\n";
        return;
    }

    // Same Stage 1-3 configs as the pipeline (defaults of FASTConfig / BriefConfig match them).
    FASTConfig fast_cfg;
    fast_cfg.threshold = 20;
    fast_cfg.consecutive_pixels = 9;
    fast_cfg.use_nms = true;
    fast_cfg.max_keypoints = 5000;
    BriefConfig brief_cfg;
    brief_cfg.descriptor_bits = 256;
    brief_cfg.patch_radius = 15;
    brief_cfg.pattern_seed = 0x42524945u;
    const MatchingConfig match_cfg; // pipeline: ratio 0.75, max distance 256, no cross-check
    constexpr int kTimedRuns = 5;

    std::cout << "\n========================================================================\n";
    std::cout << " Stage 4 V1 (Basic CUDA) vs V0 (CPU) - Real Dataset Verification & Bench\n";
    std::cout << " GPU: " << getActiveGpuDeviceName() << "\n";
    std::cout << " Dataset: " << dataset_root.string() << "\n";
    std::cout << " Protocol: 1 warmup + " << kTimedRuns << " timed runs per pair\n";
    std::cout << "========================================================================\n";
    std::cout << std::left
              << std::setw(8) << "Res"
              << std::setw(8) << "Pairs"
              << std::setw(12) << "V0 (ms)"
              << std::setw(14) << "V1 Comp(ms)"
              << std::setw(14) << "V1 Xfer(ms)"
              << std::setw(14) << "V1 Tot(ms)"
              << std::setw(12) << "Spd(Comp)"
              << std::setw(12) << "Spd(Tot)"
              << "\n";
    std::cout << std::string(94, '-') << "\n";
    std::cout << "Comp = GPU kernels + host compaction/sort (excl. transfers)\n";

    for (const auto& res : resolutions) {
        double sum_v0_ms = 0.0;
        double sum_v1_kernel_ms = 0.0;
        double sum_v1_xfer_ms = 0.0;
        int pair_count = 0;

        const fs::path std_dir = dataset_root / res.name / "standard";
        if (!fs::exists(std_dir)) {
            std::cout << "[SKIP] " << std_dir.string() << " not found\n";
            continue;
        }

        const std::string left_suffix = "_left_" + res.suffix + ".jpg";
        std::vector<fs::path> left_files;
        for (const auto& entry : fs::directory_iterator(std_dir)) {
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
            const std::string left_name = left_path.filename().string();
            const std::string pair_prefix = left_name.substr(0, left_name.size() - left_suffix.size());
            const fs::path right_path = std_dir / (pair_prefix + "_right_" + res.suffix + ".jpg");
            if (!fs::exists(right_path)) {
                continue;
            }

            // Stages 1-3 on CPU (V0) to obtain the descriptors of both images
            ColorImage img_a, img_b;
            require(img_a.load(left_path.string()), "Failed to load " + left_path.string());
            require(img_b.load(right_path.string()), "Failed to load " + right_path.string());

            V0PreprocessingController prep_ctrl;
            const Stage1Output s1_a = prep_ctrl.V0_grayscaleThenBlur(Stage1Input(img_a, "A"));
            const Stage1Output s1_b = prep_ctrl.V0_grayscaleThenBlur(Stage1Input(img_b, "B"));

            V0FASTController fast_ctrl(fast_cfg);
            const Stage2Output s2_a = fast_ctrl.V0_keypoint_detection_FAST(Stage2Input(s1_a));
            const Stage2Output s2_b = fast_ctrl.V0_keypoint_detection_FAST(Stage2Input(s1_b));

            const Stage3Output s3_a = V0__description_BRIEF(Stage3Input(s2_a), brief_cfg);
            const Stage3Output s3_b = V0__description_BRIEF(Stage3Input(s2_b), brief_cfg);

            const Stage4Input s4_in(s3_a, s3_b, "A", "B");

            // Exactness check (also acts as CUDA warm-up)
            const Stage4Output v0_ref = V0__matching_brute_force(s4_in, match_cfg);
            const Stage4Output v1_warm = V1_match(s4_in, match_cfg);
            assertExact(v0_ref, v1_warm, res.name + "/" + pair_prefix);

            MatchingConfig cc_cfg = match_cfg;
            cc_cfg.cross_check = true;
            assertExact(V0__matching_brute_force(s4_in, cc_cfg), V1_match(s4_in, cc_cfg),
                        res.name + "/" + pair_prefix + " cross_check");

            // Timed runs
            double pair_v0_acc = 0.0;
            double pair_v1_kern_acc = 0.0;
            double pair_v1_xfer_acc = 0.0;
            for (int r = 0; r < kTimedRuns; ++r) {
                const Stage4Output v0 = V0__matching_brute_force(s4_in, match_cfg);
                pair_v0_acc += v0.timing.total_ms;

                double xfer = 0.0;
                const Stage4Output v1 = V1_match(s4_in, match_cfg, &xfer);
                pair_v1_kern_acc += v1.timing.total_ms; // kernel + host filtering, no transfers
                pair_v1_xfer_acc += xfer;
            }

            sum_v0_ms += pair_v0_acc / kTimedRuns;
            sum_v1_kernel_ms += pair_v1_kern_acc / kTimedRuns;
            sum_v1_xfer_ms += pair_v1_xfer_acc / kTimedRuns;
            ++pair_count;
            ++total_pairs;
        }

        if (pair_count > 0) {
            const double avg_v0 = sum_v0_ms / pair_count;
            const double avg_kern = sum_v1_kernel_ms / pair_count;
            const double avg_xfer = sum_v1_xfer_ms / pair_count;
            const double avg_tot = avg_kern + avg_xfer;

            std::cout << std::left << std::fixed << std::setprecision(2)
                      << std::setw(8) << res.name
                      << std::setw(8) << pair_count
                      << std::setw(12) << avg_v0
                      << std::setw(14) << avg_kern
                      << std::setw(14) << avg_xfer
                      << std::setw(14) << avg_tot
                      << std::setw(12) << (std::to_string(avg_v0 / avg_kern).substr(0, 6) + "x")
                      << std::setw(12) << (std::to_string(avg_v0 / avg_tot).substr(0, 6) + "x")
                      << "\n";
        }
    }
    std::cout << "========================================================================\n";
    if (total_pairs == 0) {
        std::cout << "[SKIP] No image pairs found in dataset; real-data verification not run.\n";
        return;
    }
    std::cout << "[PASS] Real dataset 100% exact verification passed across all pairs!\n";
}

} // namespace

int main() {
    std::cout << "======================================================\n";
    std::cout << "     Running Stage 4 V1 (Basic CUDA) Test Suite       \n";
    std::cout << "======================================================\n";
    std::cout << "[INFO] Active GPU: " << getActiveGpuDeviceName() << "\n";

    try {
        require(cudaIsAvailable(), "CUDA GPU is required to run test_v1_stage4");
        testSyntheticRandom();
        testEdgeCases();
        runRealDatasetVerificationAndBenchmark();
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }

    std::cout << "ALL STAGE 4 V1 CUDA TESTS PASSED!\n";
    return 0;
}
