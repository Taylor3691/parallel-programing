#include "V0-mactching.hpp"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int g_tests_run = 0;
static int g_tests_passed = 0;

#define TEST_ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "[-] Assertion FAILED: " << msg << " (" << __FILE__ << ":" << __LINE__ << ")" << std::endl; \
            return false; \
        } \
    } while (0)

#define RUN_TEST(tc_code, fn) \
    do { \
        g_tests_run++; \
        std::cout << "[RUN] " << tc_code << ": " << #fn << "..." << std::flush; \
        if (fn()) { \
            std::cout << " [PASS]" << std::endl; \
            g_tests_passed++; \
        } else { \
            std::cout << " [FAIL]" << std::endl; \
        } \
    } while (0)

// Helper: create dummy descriptor with specific pattern
static DescribedKeypoint makeKeypoint(float x, float y, uint32_t word0, uint32_t word1 = 0) {
    DescribedKeypoint dk;
    dk.keypoint.x = x;
    dk.keypoint.y = y;
    dk.descriptor.words[0] = word0;
    dk.descriptor.words[1] = word1;
    return dk;
}

// -----------------------------------------------------------------------------
// TC-Stage4-01: Hamming Distance Calculation
// -----------------------------------------------------------------------------
bool test_hamming_distance() {
    BriefDescriptor a{}, b{}, c{};

    // a and b are identical -> distance = 0
    TEST_ASSERT(V0__matching_hamming_distance(a, b) == 0, "Distance between identical descriptors must be 0");

    // c has all bits inverted (0xFFFFFFFF) -> distance = 256
    c.words.fill(0xFFFFFFFFu);
    TEST_ASSERT(V0__matching_hamming_distance(a, c) == 256, "Distance between fully inverted descriptors must be 256");

    // Word 0 has 5 bits set
    BriefDescriptor d{};
    d.words[0] = 0b10101011u; // 5 bits set
    TEST_ASSERT(V0__matching_hamming_distance(a, d) == 5, "Hamming distance calculation mismatch");

    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage4-02: Nearest Neighbors Search (Best & Second Best)
// -----------------------------------------------------------------------------
bool test_update_best_candidates() {
    std::size_t best_idx = 0;
    int best_dist = 999999;
    std::size_t second_best_idx = 0;
    int second_best_dist = 999999;

    V0__matching_update_best_candidates(0, 50, best_idx, best_dist, second_best_idx, second_best_dist);
    TEST_ASSERT(best_idx == 0 && best_dist == 50, "First candidate must become best");

    V0__matching_update_best_candidates(1, 30, best_idx, best_dist, second_best_idx, second_best_dist);
    TEST_ASSERT(best_idx == 1 && best_dist == 30, "Smaller distance candidate must become new best");
    TEST_ASSERT(second_best_idx == 0 && second_best_dist == 50, "Previous best must become second best");

    V0__matching_update_best_candidates(2, 40, best_idx, best_dist, second_best_idx, second_best_dist);
    TEST_ASSERT(best_idx == 1 && best_dist == 30, "Best candidate must remain unchanged");
    TEST_ASSERT(second_best_idx == 2 && second_best_dist == 40, "Candidate between best and second best must update second best");

    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage4-03: Max Hamming Distance Threshold
// -----------------------------------------------------------------------------
bool test_max_hamming_distance_threshold() {
    MatchingConfig cfg;
    cfg.max_hamming_distance = 64;

    TEST_ASSERT(V0__matching_pass_distance_threshold(0, cfg), "0 <= 64 must pass threshold");
    TEST_ASSERT(V0__matching_pass_distance_threshold(64, cfg), "64 <= 64 must pass threshold");
    TEST_ASSERT(!V0__matching_pass_distance_threshold(65, cfg), "65 > 64 must fail threshold");
    TEST_ASSERT(!V0__matching_pass_distance_threshold(128, cfg), "128 > 64 must fail threshold");

    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage4-04: Lowe's Ratio Test
// -----------------------------------------------------------------------------
bool test_lowe_ratio_test() {
    MatchingConfig cfg;
    cfg.ratio_threshold = 0.75f;

    // 30 / 50 = 0.60 <= 0.75 -> Pass
    TEST_ASSERT(V0__matching_pass_ratio_test(30, 50, cfg), "30/50 ratio must pass");
    // 40 / 50 = 0.80 > 0.75 -> Fail
    TEST_ASSERT(!V0__matching_pass_ratio_test(40, 50, cfg), "40/50 ratio must fail");
    // Equal distances: 30 / 30 = 1.0 > 0.75 -> Fail (ambiguous match)
    TEST_ASSERT(!V0__matching_pass_ratio_test(30, 30, cfg), "Ambiguous identical distance must fail");

    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage4-05: Cross-Check / Mutual Nearest Neighbor
// -----------------------------------------------------------------------------
bool test_cross_check() {
    Stage4Input input;
    // Feature A0, A1
    input.descriptors_a.push_back(makeKeypoint(10, 10, 0b0001));
    input.descriptors_a.push_back(makeKeypoint(20, 20, 0b0100));

    // Feature B0, B1
    input.descriptors_b.push_back(makeKeypoint(10, 10, 0b0001)); // Matches A0 perfectly
    input.descriptors_b.push_back(makeKeypoint(20, 20, 0b0011)); // Closer to A0 than A1

    MatchingConfig cfg_no_cc;
    cfg_no_cc.cross_check = false;
    cfg_no_cc.ratio_threshold = 1.0f; // Accept all

    MatchingConfig cfg_cc;
    cfg_cc.cross_check = true;
    cfg_cc.ratio_threshold = 1.0f;

    Stage4Output out_no_cc = V0__matching_brute_force(input, cfg_no_cc);
    Stage4Output out_cc = V0__matching_brute_force(input, cfg_cc);

    TEST_ASSERT(out_no_cc.matches.size() >= out_cc.matches.size(), "Cross-check should filter out or equal non-cross-check matches");

    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage4-06: Sort by Distance
// -----------------------------------------------------------------------------
bool test_sort_by_distance() {
    Stage4Input input;
    input.descriptors_a.push_back(makeKeypoint(10, 10, 0b0000));
    input.descriptors_a.push_back(makeKeypoint(20, 20, 0b0000));
    input.descriptors_a.push_back(makeKeypoint(30, 30, 0b0000));

    input.descriptors_b.push_back(makeKeypoint(10, 10, 0b0111)); // dist = 3
    input.descriptors_b.push_back(makeKeypoint(20, 20, 0b0001)); // dist = 1
    input.descriptors_b.push_back(makeKeypoint(30, 30, 0b0011)); // dist = 2

    MatchingConfig cfg;
    cfg.sort_by_distance = true;
    cfg.ratio_threshold = 1.0f;
    cfg.max_hamming_distance = 256;

    Stage4Output out = V0__matching_brute_force(input, cfg);

    for (std::size_t i = 1; i < out.matches.size(); ++i) {
        TEST_ASSERT(out.matches[i - 1].distance <= out.matches[i].distance, "Matches must be sorted in ascending order of distance");
    }

    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage4-07: Integration Flow and Pipeline Chaining
// -----------------------------------------------------------------------------
bool test_pipeline_chaining_and_integration() {
    Stage3Output s3A, s3B;
    for (int i = 0; i < 5; ++i) {
        s3A.descriptors.push_back(makeKeypoint(static_cast<float>(i * 10), static_cast<float>(i * 10), static_cast<uint32_t>(i + 1)));
        s3B.descriptors.push_back(makeKeypoint(static_cast<float>(i * 10), static_cast<float>(i * 10), static_cast<uint32_t>(i + 1)));
    }

    Stage4Input s4Input(s3A, s3B, "cam_left", "cam_right");
    TEST_ASSERT(s4Input.sizeA() == 5, "Size A mismatch");
    TEST_ASSERT(s4Input.sizeB() == 5, "Size B mismatch");

    V0BruteMatchingController controller;
    Stage4Output s4Out = controller.V0_match(s4Input);
    TEST_ASSERT(s4Out.matches.size() == 5, "Chained matching count mismatch");

    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage4-08: Data Container & Service Polymorphism
// -----------------------------------------------------------------------------
bool test_data_container_and_polymorphism() {
    Stage4Input input;
    input.descriptors_a.push_back(makeKeypoint(10, 10, 1));
    input.descriptors_b.push_back(makeKeypoint(10, 10, 1));

    TEST_ASSERT(input.getType() == "Stage4Input", "Stage4Input getType mismatch");
    TEST_ASSERT(!input.printInfo().empty(), "Stage4Input printInfo empty");

    std::unique_ptr<Object> cloneObj(input.clone());
    TEST_ASSERT(cloneObj != nullptr && cloneObj->getType() == "Stage4Input", "clone() failed");

    V0BruteMatchingController controller;
    const Service* svc = &controller;
    std::unique_ptr<Output> rawOut(svc->execute(&input));
    TEST_ASSERT(rawOut != nullptr, "Service::execute returned null");
    auto* s4Out = dynamic_cast<Stage4Output*>(rawOut.get());
    TEST_ASSERT(s4Out != nullptr && s4Out->matches.size() == 1, "Polymorphic execute output mismatch");
    TEST_ASSERT(s4Out->getType() == "Stage4Output", "Stage4Output getType mismatch");
    TEST_ASSERT(!s4Out->printInfo().empty(), "Stage4Output printInfo empty");

    std::unique_ptr<Object> cloneOut(s4Out->clone());
    TEST_ASSERT(cloneOut != nullptr && cloneOut->getType() == "Stage4Output", "Stage4Output clone failed");

    // Serialization test
    fs::create_directories("build");
    std::string csv_path = "build/test_matches.csv";
    std::string json_path = "build/test_matches.json";
    TEST_ASSERT(s4Out->saveToCsv(csv_path), "saveToCsv failed");
    TEST_ASSERT(s4Out->saveToJson(json_path), "saveToJson failed");
    TEST_ASSERT(fs::exists(csv_path) && fs::file_size(csv_path) > 0, "CSV file is empty or missing");
    TEST_ASSERT(fs::exists(json_path) && fs::file_size(json_path) > 0, "JSON file is empty or missing");
    fs::remove(csv_path);
    fs::remove(json_path);

    // Clear verification
    input.clear();
    TEST_ASSERT(input.descriptors_a.empty() && input.descriptors_b.empty(), "Stage4Input clear failed");
    s4Out->clear();
    TEST_ASSERT(s4Out->matches.empty(), "Stage4Output clear failed");

    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage4-09: Parameter Study: ratio_threshold
// -----------------------------------------------------------------------------
bool test_ratio_threshold_study() {
    Stage4Input input;
    // Create 10 keypoints with varying distinctive properties
    for (int i = 0; i < 10; ++i) {
        input.descriptors_a.push_back(makeKeypoint(i * 10.0f, i * 10.0f, i));
        input.descriptors_b.push_back(makeKeypoint(i * 10.0f, i * 10.0f, i));
    }
    // Add an ambiguous descriptor
    input.descriptors_b.push_back(makeKeypoint(5.0f, 5.0f, 1));

    float thresholds[] = { 0.6f, 0.75f, 0.8f, 1.0f };
    size_t prev_count = 0;

    for (float r : thresholds) {
        MatchingConfig cfg;
        cfg.ratio_threshold = r;
        cfg.cross_check = false;
        Stage4Output out = V0__matching_brute_force(input, cfg);
        TEST_ASSERT(out.matches.size() >= prev_count, "Increasing ratio threshold must yield >= matches");
        prev_count = out.matches.size();
    }

    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage4-10: Parameter Study: max_hamming_distance
// -----------------------------------------------------------------------------
bool test_max_distance_study() {
    Stage4Input input;
    input.descriptors_a.push_back(makeKeypoint(10, 10, 0x00000000u));

    // Descriptors with 16, 32, 64, 128 bit differences
    BriefDescriptor d16{}, d32{}, d64{}, d128{};
    d16.words[0] = 0x0000FFFFu; // 16 bits set
    d32.words[0] = 0xFFFFFFFFu; // 32 bits set
    d64.words[0] = 0xFFFFFFFFu; d64.words[1] = 0xFFFFFFFFu; // 64 bits set
    d128.words[0] = 0xFFFFFFFFu; d128.words[1] = 0xFFFFFFFFu;
    d128.words[2] = 0xFFFFFFFFu; d128.words[3] = 0xFFFFFFFFu; // 128 bits set

    DescribedKeypoint dk16, dk32, dk64, dk128;
    dk16.descriptor = d16; dk32.descriptor = d32; dk64.descriptor = d64; dk128.descriptor = d128;

    input.descriptors_b.push_back(dk16);
    input.descriptors_b.push_back(dk32);
    input.descriptors_b.push_back(dk64);
    input.descriptors_b.push_back(dk128);

    MatchingConfig cfg32; cfg32.max_hamming_distance = 32; cfg32.ratio_threshold = 1.0f;
    MatchingConfig cfg64; cfg64.max_hamming_distance = 64; cfg64.ratio_threshold = 1.0f;

    Stage4Output out32 = V0__matching_brute_force(input, cfg32);
    Stage4Output out64 = V0__matching_brute_force(input, cfg64);

    TEST_ASSERT(out32.matches.size() == 1, "Max dist 32 should match best candidate (dist 16)");
    TEST_ASSERT(out64.matches.size() == 1, "Max dist 64 should match best candidate (dist 16)");

    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage4-11: Edge Case: Self-Matching (Distance must be strictly 0)
// -----------------------------------------------------------------------------
bool test_self_matching_edge_case() {
    Stage4Input input;
    for (int i = 0; i < 5; ++i) {
        DescribedKeypoint dk = makeKeypoint(i * 15.0f, i * 15.0f, (i + 1) * 1111);
        input.descriptors_a.push_back(dk);
        input.descriptors_b.push_back(dk); // Self matching
    }

    MatchingConfig cfg;
    cfg.ratio_threshold = 1.0f;
    cfg.cross_check = true;

    Stage4Output out = V0__matching_brute_force(input, cfg);

    TEST_ASSERT(out.matches.size() == 5, "Self-matching must find 5 matches");
    for (const auto& m : out.matches) {
        TEST_ASSERT(m.index_a == m.index_b, "Self-matching must map each keypoint to itself");
        TEST_ASSERT(m.distance == 0, "Self-matching distance must be strictly 0");
    }

    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage4-12: Edge Case: Empty Descriptor Sets
// -----------------------------------------------------------------------------
bool test_empty_descriptor_sets_edge_case() {
    Stage4Input empty_both;
    MatchingConfig cfg;
    Stage4Output out_both = V0__matching_brute_force(empty_both, cfg);
    TEST_ASSERT(out_both.matches.empty(), "Empty input sets must produce empty output");

    Stage4Input empty_a;
    empty_a.descriptors_b.push_back(makeKeypoint(10, 10, 1));
    Stage4Output out_a = V0__matching_brute_force(empty_a, cfg);
    TEST_ASSERT(out_a.matches.empty(), "Empty set A must produce empty output without crashing");

    Stage4Input empty_b;
    empty_b.descriptors_a.push_back(makeKeypoint(10, 10, 1));
    Stage4Output out_b = V0__matching_brute_force(empty_b, cfg);
    TEST_ASSERT(out_b.matches.empty(), "Empty set B must produce empty output without crashing");

    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage4-13: Detailed Timing Getters
// -----------------------------------------------------------------------------
bool test_stage4_timing_breakdown() {
    Stage4Input input;
    for (int i = 0; i < 10; ++i) {
        input.descriptors_a.push_back(makeKeypoint(i * 10, i * 10, i));
        input.descriptors_b.push_back(makeKeypoint(i * 10, i * 10, i));
    }

    V0BruteMatchingController controller;
    controller.resetTiming();

    Stage4Output out = controller.V0_match(input);

    TEST_ASSERT(controller.getTotalTime() >= 0.0, "Total time must be non-negative");
    TEST_ASSERT(controller.getValidationTime() >= 0.0, "Validation time must be non-negative");
    TEST_ASSERT(controller.getHammingTime() >= 0.0, "Hamming time must be non-negative");
    TEST_ASSERT(controller.getSearchTime() >= 0.0, "Search time must be non-negative");
    TEST_ASSERT(controller.getFilteringTime() >= 0.0, "Filtering time must be non-negative");

    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage4-14: Timing Reset and Cumulative Measurement
// -----------------------------------------------------------------------------
bool test_stage4_timing_reset_and_cumulative() {
    Stage4Input input;
    for (int i = 0; i < 5; ++i) {
        input.descriptors_a.push_back(makeKeypoint(i * 10, i * 10, i));
        input.descriptors_b.push_back(makeKeypoint(i * 10, i * 10, i));
    }

    V0BruteMatchingController controller;
    controller.resetTiming();
    TEST_ASSERT(controller.getTotalTime() == 0.0, "Initial time after reset must be 0");

    controller.V0_match(input);
    double time1 = controller.getTotalTime();
    TEST_ASSERT(time1 >= 0.0, "Time after run 1 must be non-negative");

    controller.V0_match(input);
    double time2 = controller.getTotalTime();
    TEST_ASSERT(time2 >= time1, "Time after run 2 must accumulate (>= run 1)");

    controller.resetTiming();
    TEST_ASSERT(controller.getTotalTime() == 0.0, "Time must be 0 after resetTiming()");

    return true;
}

// -----------------------------------------------------------------------------
// Main Test Runner
// -----------------------------------------------------------------------------
int main() {
    std::cout << "======================================================" << std::endl;
    std::cout << "       Running Stage 4 (Matching V0) Unit Test Suite  " << std::endl;
    std::cout << "======================================================" << std::endl;

    RUN_TEST("TC-Stage4-01", test_hamming_distance);
    RUN_TEST("TC-Stage4-02", test_update_best_candidates);
    RUN_TEST("TC-Stage4-03", test_max_hamming_distance_threshold);
    RUN_TEST("TC-Stage4-04", test_lowe_ratio_test);
    RUN_TEST("TC-Stage4-05", test_cross_check);
    RUN_TEST("TC-Stage4-06", test_sort_by_distance);
    RUN_TEST("TC-Stage4-07", test_pipeline_chaining_and_integration);
    RUN_TEST("TC-Stage4-08", test_data_container_and_polymorphism);
    RUN_TEST("TC-Stage4-09", test_ratio_threshold_study);
    RUN_TEST("TC-Stage4-10", test_max_distance_study);
    RUN_TEST("TC-Stage4-11", test_self_matching_edge_case);
    RUN_TEST("TC-Stage4-12", test_empty_descriptor_sets_edge_case);
    RUN_TEST("TC-Stage4-13", test_stage4_timing_breakdown);
    RUN_TEST("TC-Stage4-14", test_stage4_timing_reset_and_cumulative);

    std::cout << "======================================================" << std::endl;
    std::cout << "Summary: " << g_tests_passed << "/" << g_tests_run << " tests passed." << std::endl;
    std::cout << "======================================================" << std::endl;

    return (g_tests_passed == g_tests_run) ? 0 : 1;
}
