/**
 * @file test_v3_stage4.cpp
 * @brief Exactness tests and V2-vs-V3 benchmark for Stage 4 V3 (shared-memory tiled matching).
 * @authors Hoàng Minh Trung (23122014)
 * @date 2026-12-04
 */

#include "V0-BRIEF.hpp"
#include "V0-FAST.hpp"
#include "V0-mactching.hpp"
#include "V0-preprocessing.hpp"
#include "V1-matching.hpp"
#include "V3-stage-tests.hpp"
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
#include <typeinfo>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

/// Compares V1 and V3 outputs field by field; floats are compared bit-for-bit.
void assertExact(const Stage4Output& v1, const Stage4Output& v3, const std::string& context) {
    auto fail = [&](const std::string& what) {
        throw std::runtime_error("[" + context + "] " + what);
    };
    if (v1.query_count != v3.query_count) {
        fail("query_count mismatch");
    }
    if (v1.candidate_count != v3.candidate_count) {
        fail("candidate_count mismatch");
    }
    if (v1.rejected_count != v3.rejected_count) {
        std::ostringstream oss;
        oss << "rejected_count mismatch: V1=" << v1.rejected_count << " vs V3=" << v3.rejected_count;
        fail(oss.str());
    }
    if (v1.matches.size() != v3.matches.size()) {
        std::ostringstream oss;
        oss << "matches.size() mismatch: V1=" << v1.matches.size() << " vs V3=" << v3.matches.size();
        fail(oss.str());
    }
    for (std::size_t i = 0; i < v1.matches.size(); ++i) {
        const Match& a = v1.matches[i];
        const Match& b = v3.matches[i];
        const bool same_ratio = std::memcmp(&a.ratio, &b.ratio, sizeof(float)) == 0;
        if (a.index_a != b.index_a || a.index_b != b.index_b || a.distance != b.distance || !same_ratio) {
            std::ostringstream oss;
            oss << "match mismatch at " << i
                << ": V1=(" << a.index_a << "," << a.index_b << "," << a.distance << "," << a.ratio
                << ") vs V3=(" << b.index_a << "," << b.index_b << "," << b.distance << "," << b.ratio << ")";
            fail(oss.str());
        }
    }
}

/// Result of running one implementation: either an output or the type of the exception it threw.
struct Outcome {
    bool threw = false;
    std::string exception_type;
    Stage4Output output;
};

template <typename Fn>
Outcome runGuarded(Fn&& fn) {
    Outcome o;
    try {
        o.output = fn();
    } catch (const std::exception& e) {
        o.threw = true;
        o.exception_type = typeid(e).name();
    }
    return o;
}

/// V3 must behave like V1: same exception type if V1 throws, bit-exact output otherwise.
void compareRun(const Stage4Input& in, const MatchingConfig& cfg, const std::string& context) {
    const Outcome v1 = runGuarded([&] { return V1_match(in, cfg); });
    const Outcome v3 = runGuarded([&] { return V3_test_stage4_standalone(in, cfg); });
    require(v1.threw == v3.threw, context + ": V1 and V3 disagree on throwing");
    if (v1.threw) {
        require(v1.exception_type == v3.exception_type, context + ": different exception types");
        return;
    }
    assertExact(v1.output, v3.output, context);
}

/// Runs compareRun for cross_check = false / true.
void compareBothCrossCheck(const Stage4Input& in, MatchingConfig cfg, const std::string& context) {
    for (int cc = 0; cc < 2; ++cc) {
        cfg.cross_check = (cc != 0);
        compareRun(in, cfg, context + (cc ? " cross_check=1" : " cross_check=0"));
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

void testSyntheticSizes() {
    // Sizes around the tile / block size (256) and a larger case.
    const std::vector<std::pair<std::size_t, std::size_t>> sizes = {
        {1, 1}, {1, 2}, {300, 257}, {257, 1}, {255, 255}, {256, 256}, {993, 1182}, {5000, 5000}
    };
    std::uint32_t seed = 100u;
    for (const auto& s : sizes) {
        const Stage4Input in = makeSyntheticInput(s.first, s.second, seed++);
        std::ostringstream ctx;
        ctx << "Synthetic " << s.first << "x" << s.second;
        compareBothCrossCheck(in, MatchingConfig{}, ctx.str());
        MatchingConfig no_sort;
        no_sort.sort_by_distance = false;
        no_sort.ratio_threshold = 1.0f;
        compareBothCrossCheck(in, no_sort, ctx.str() + " nosort ratio=1");
    }
    std::cout << "[PASS] testSyntheticSizes (" << sizes.size() << " sizes, both cross_check modes, 100% exact)\n";
}

void testTiesAndDuplicates() {
    MatchingConfig cfg;
    cfg.ratio_threshold = 1.0f;

    // B contains exact duplicates across tile boundaries (lowest index must win ties).
    {
        Stage4Input in = makeSyntheticInput(600, 700, 21u);
        for (std::size_t j = 0; j < in.descriptors_b.size(); ++j) {
            in.descriptors_b[j] = in.descriptors_b[j % 5];
        }
        compareBothCrossCheck(in, cfg, "DuplicatedB");
    }

    // Duplicates in A too (cross-check reverse ties).
    {
        Stage4Input in = makeSyntheticInput(600, 700, 22u);
        for (std::size_t i = 0; i < in.descriptors_a.size(); ++i) {
            in.descriptors_a[i] = in.descriptors_a[i % 7];
        }
        compareBothCrossCheck(in, cfg, "DuplicatedA");
        compareBothCrossCheck(in, MatchingConfig{}, "DuplicatedA default ratio");
    }

    // All-identical descriptors: distance 0 everywhere -> second_distance == 0 path.
    for (const std::size_t n : {std::size_t(40), std::size_t(300), std::size_t(513)}) {
        Stage4Input in;
        std::mt19937 rng(7u);
        const DescribedKeypoint same = makeRandomDescriptor(rng);
        in.descriptors_a.assign(n, same);
        in.descriptors_b.assign(n, same);
        compareBothCrossCheck(in, MatchingConfig{}, "AllIdentical n=" + std::to_string(n));
    }

    // Absolute distance threshold rejects most matches.
    {
        MatchingConfig c;
        c.max_hamming_distance = 40;
        compareBothCrossCheck(makeSyntheticInput(500, 500, 8u), c, "MaxHamming=40");
    }

    std::cout << "[PASS] testTiesAndDuplicates (100% exact)\n";
}

void testEmpty() {
    const MatchingConfig cfg;
    compareRun(makeSyntheticInput(0, 50, 1u), cfg, "N_A=0");
    compareRun(makeSyntheticInput(50, 0, 2u), cfg, "N_B=0");
    compareRun(makeSyntheticInput(0, 0, 3u), cfg, "both empty");
    std::cout << "[PASS] testEmpty (same behaviour as V1)\n";
}

struct ResolutionSpec {
    std::string name;
    std::string suffix;
};

struct RealPair {
    std::string label;
    Stage4Input input;
};

/// Stages 1-3 on CPU (V0) with the pipeline configs -> descriptors of both images of a pair.
Stage4Input buildStage4Input(const fs::path& left_path, const fs::path& right_path) {
    FASTConfig fast_cfg;
    fast_cfg.threshold = 20;
    fast_cfg.consecutive_pixels = 9;
    fast_cfg.use_nms = true;
    fast_cfg.max_keypoints = 5000;
    BriefConfig brief_cfg;
    brief_cfg.descriptor_bits = 256;
    brief_cfg.patch_radius = 15;
    brief_cfg.pattern_seed = 0x42524945u;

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
    return Stage4Input(s3_a, s3_b, "A", "B");
}

/// Collects all (left,right) pairs of one resolution/category directory, sorted by name.
std::vector<RealPair> collectPairs(const fs::path& dir, const ResolutionSpec& res, const std::string& category) {
    std::vector<RealPair> pairs;
    if (!fs::exists(dir)) {
        return pairs;
    }
    const std::string left_suffix = "_left_" + res.suffix + ".jpg";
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
        const std::string left_name = left_path.filename().string();
        const std::string prefix = left_name.substr(0, left_name.size() - left_suffix.size());
        const fs::path right_path = dir / (prefix + "_right_" + res.suffix + ".jpg");
        if (!fs::exists(right_path)) {
            continue;
        }
        pairs.push_back({res.name + "/" + category + "/" + prefix, buildStage4Input(left_path, right_path)});
    }
    return pairs;
}

std::string speedup(double a, double b) {
    if (b <= 0.0) {
        return "n/a";
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << (a / b) << "x";
    return oss.str();
}

void runRealDatasetVerificationAndBenchmark() {
    const std::vector<ResolutionSpec> resolutions = {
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
        std::cout << "[SKIP] Neither datasets/processed/ nor data/processed/ found; skipping real-data tests.\n";
        return;
    }

    constexpr int kBenchPairs = 5;
    constexpr int kWarmupRuns = 1;
    constexpr int kTimedRuns = 5;
    const MatchingConfig match_cfg; // pipeline: ratio 0.75, max distance 256, no cross-check

    struct BenchRow {
        std::string name;
        int pairs = 0;
        double avg_na = 0.0, avg_nb = 0.0;
        double v2_ham = 0.0, v2_filter = 0.0, v3_ham = 0.0, v3_filter = 0.0, d2h = 0.0;
    };
    std::vector<BenchRow> rows;
    int verified_pairs = 0;

    for (const auto& res : resolutions) {
        BenchRow row;
        row.name = res.name;
        for (const std::string category : {"standard", "challenging"}) {
            const std::vector<RealPair> pairs =
                collectPairs(dataset_root / res.name / category, res, category);
            int bench_done = 0;
            for (const auto& p : pairs) {
                compareBothCrossCheck(p.input, match_cfg, p.label);
                ++verified_pairs;

                if (category == "standard" && bench_done < kBenchPairs) {
                    const V3Stage4BenchMetrics m =
                        V3_bench_stage4_v2_vs_v3(p.input, match_cfg, kWarmupRuns, kTimedRuns);
                    row.avg_na += m.num_a;
                    row.avg_nb += m.num_b;
                    row.v2_ham += m.v2_hamming_ms;
                    row.v2_filter += m.v2_filter_ms;
                    row.v3_ham += m.v3_hamming_ms;
                    row.v3_filter += m.v3_filter_ms;
                    row.d2h += m.d2h_ms;
                    ++row.pairs;
                    ++bench_done;
                }
            }
        }
        if (row.pairs > 0) {
            const double inv = 1.0 / row.pairs;
            row.avg_na *= inv; row.avg_nb *= inv;
            row.v2_ham *= inv; row.v2_filter *= inv;
            row.v3_ham *= inv; row.v3_filter *= inv; row.d2h *= inv;
        }
        rows.push_back(row);
    }

    std::cout << "\n========================================================================================\n";
    std::cout << " Stage 4 V3 (tiled) vs V2 - GPU event times, standard pairs (cross_check off)\n";
    std::cout << " GPU: " << getActiveGpuDeviceName() << "\n";
    std::cout << " Protocol: " << kWarmupRuns << " warmup + " << kTimedRuns << " timed runs per pair, up to "
              << kBenchPairs << " pairs per resolution\n";
    std::cout << "========================================================================================\n";
    std::cout << std::left
              << std::setw(8) << "Res"
              << std::setw(7) << "Pairs"
              << std::setw(14) << "avg NAxNB"
              << std::setw(11) << "V2 Ham"
              << std::setw(11) << "V2 Filt"
              << std::setw(11) << "V3 Ham"
              << std::setw(11) << "V3 Filt"
              << std::setw(9) << "D2H"
              << std::setw(11) << "Spd(Ham)"
              << std::setw(11) << "Spd(GPU)"
              << "\n";
    std::cout << std::string(104, '-') << "\n";
    for (const auto& row : rows) {
        if (row.pairs == 0) {
            std::cout << "[SKIP] " << row.name << ": 0 standard pairs found\n";
            continue;
        }
        const double v2_total = row.v2_ham + row.v2_filter + row.d2h;
        const double v3_total = row.v3_ham + row.v3_filter + row.d2h;
        std::ostringstream dims;
        dims << std::fixed << std::setprecision(0) << row.avg_na << "x" << row.avg_nb;
        std::cout << std::left << std::fixed << std::setprecision(3)
                  << std::setw(8) << row.name
                  << std::setw(7) << row.pairs
                  << std::setw(14) << dims.str()
                  << std::setw(11) << row.v2_ham
                  << std::setw(11) << row.v2_filter
                  << std::setw(11) << row.v3_ham
                  << std::setw(11) << row.v3_filter
                  << std::setw(9) << row.d2h
                  << std::setw(11) << speedup(row.v2_ham, row.v3_ham)
                  << std::setw(11) << speedup(v2_total, v3_total)
                  << "\n";
    }
    std::cout << "========================================================================================\n";
    std::cout << "(times in ms; Spd(GPU) = (Ham + Filt + D2H) V2 / V3; D2H identical in both (same copies), measured on V3)\n";

    if (verified_pairs == 0) {
        std::cout << "[SKIP] No image pairs found in dataset; real-data verification not run.\n";
        return;
    }
    std::cout << "[PASS] Real dataset: " << verified_pairs
              << " pairs bit-exact vs V1 (both cross_check modes)\n";
}

} // namespace

int main() {
    std::cout << "======================================================\n";
    std::cout << "     Running Stage 4 V3 (Tiled CUDA) Test Suite       \n";
    std::cout << "======================================================\n";
    std::cout << "[INFO] Active GPU: " << getActiveGpuDeviceName() << "\n";

    try {
        require(cudaIsAvailable(), "CUDA GPU is required to run test_v3_stage4");
        testSyntheticSizes();
        testTiesAndDuplicates();
        testEmpty();
        runRealDatasetVerificationAndBenchmark();
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }

    std::cout << "ALL STAGE 4 V3 CUDA TESTS PASSED!\n";
    return 0;
}
