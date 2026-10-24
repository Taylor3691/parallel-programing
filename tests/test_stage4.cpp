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

#define RUN_TEST(fn) \
    do { \
        g_tests_run++; \
        std::cout << "[RUN] " << #fn << "..." << std::flush; \
        if (fn()) { \
            std::cout << " [PASS]" << std::endl; \
            g_tests_passed++; \
        } else { \
            std::cout << " [FAIL]" << std::endl; \
        } \
    } while (0)

// -----------------------------------------------------------------------------
// Test 1: Hamming Distance Accuracy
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
// Test 2: Best Candidates Update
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
// Test 3: Threshold and Lowe's Ratio Test
// -----------------------------------------------------------------------------
bool test_threshold_and_ratio_test() {
    MatchingConfig cfg;
    cfg.max_hamming_distance = 64;
    cfg.ratio_threshold = 0.75f;

    TEST_ASSERT(V0__matching_pass_distance_threshold(60, cfg), "60 <= 64 must pass threshold");
    TEST_ASSERT(!V0__matching_pass_distance_threshold(65, cfg), "65 > 64 must fail threshold");

    // Ratio test: best / second_best <= 0.75
    // 30 / 50 = 0.60 <= 0.75 -> Pass
    TEST_ASSERT(V0__matching_pass_ratio_test(30, 50, cfg), "30/50 ratio must pass");
    // 40 / 50 = 0.80 > 0.75 -> Fail
    TEST_ASSERT(!V0__matching_pass_ratio_test(40, 50, cfg), "40/50 ratio must fail");

    return true;
}

// -----------------------------------------------------------------------------
// Test 4: Match Construction and Validation
// -----------------------------------------------------------------------------
bool test_match_creation_and_validation() {
    Match m = V0__matching_create_match(2, 5, 20, 40);
    TEST_ASSERT(m.index_a == 2, "index_a mismatch");
    TEST_ASSERT(m.index_b == 5, "index_b mismatch");
    TEST_ASSERT(m.distance == 20, "distance mismatch");
    TEST_ASSERT(std::abs(m.ratio - 0.5f) < 1e-4f, "ratio mismatch");

    Stage4Input in;
    in.descriptors_a.resize(5);
    in.descriptors_b.resize(10);

    TEST_ASSERT(V0__matching_validate_match(m, in), "Valid match rejected");

    Match invalid_m = m;
    invalid_m.index_a = 10; // Out of bounds
    TEST_ASSERT(!V0__matching_validate_match(invalid_m, in), "Out of bounds match must be invalid");

    return true;
}

// -----------------------------------------------------------------------------
// Test 5: Brute-Force Matching Synthetic Pairs
// -----------------------------------------------------------------------------
bool test_brute_force_matching() {
    Stage4Input input;
    input.image_id_a = "syn_a";
    input.image_id_b = "syn_b";

    // Create 5 descriptors for A
    for (int i = 0; i < 5; ++i) {
        DescribedKeypoint dk;
        dk.keypoint = Keypoint{ 10.0f * i, 10.0f * i, 5.0f, 1.0f, 0.0f, "syn_a" };
        dk.descriptor.words[0] = static_cast<uint32_t>(i * 1000 + 1);
        input.descriptors_a.push_back(dk);
    }

    // Create descriptors for B: 5 matches + 2 distractors
    for (int i = 0; i < 5; ++i) {
        DescribedKeypoint dk;
        dk.keypoint = Keypoint{ 10.0f * i + 2, 10.0f * i + 2, 5.0f, 1.0f, 0.0f, "syn_b" };
        dk.descriptor.words[0] = static_cast<uint32_t>(i * 1000 + 1); // Exact match
        input.descriptors_b.push_back(dk);
    }
    // Distractor 1 & 2
    DescribedKeypoint dist1, dist2;
    dist1.descriptor.words.fill(0xAAAAAAAAu);
    dist2.descriptor.words.fill(0x55555555u);
    input.descriptors_b.push_back(dist1);
    input.descriptors_b.push_back(dist2);

    MatchingConfig cfg;
    cfg.max_hamming_distance = 64;
    cfg.ratio_threshold = 0.8f;
    cfg.sort_by_distance = true;

    Stage4Output out = V0__matching_brute_force(input, cfg);

    TEST_ASSERT(out.matches.size() == 5, "Expected exactly 5 matches");
    for (const auto& m : out.matches) {
        TEST_ASSERT(m.index_a == m.index_b, "Mismatch in ground truth correspondence");
        TEST_ASSERT(m.distance == 0, "Distance of exact match must be 0");
    }

    return true;
}

// -----------------------------------------------------------------------------
// Test 6: Cross-Check (Mutual Consistency)
// -----------------------------------------------------------------------------
bool test_cross_check() {
    Stage4Input input;
    // Query A has 1 descriptor
    DescribedKeypoint a;
    a.descriptor.words[0] = 0b00000001u;
    input.descriptors_a.push_back(a);

    // Candidates B has 2 descriptors:
    // b0 is closer to a than b1
    DescribedKeypoint b0, b1;
    b0.descriptor.words[0] = 0b00000011u; // dist = 1
    b1.descriptor.words[0] = 0b11111111u; // dist = 7
    input.descriptors_b.push_back(b0);
    input.descriptors_b.push_back(b1);

    MatchingConfig cfg;
    cfg.cross_check = true;
    cfg.ratio_threshold = 0.9f;

    Stage4Output out = V0__matching_brute_force(input, cfg);
    TEST_ASSERT(out.matches.size() == 1, "Cross check must accept mutual best candidate");
    TEST_ASSERT(out.matches[0].index_a == 0 && out.matches[0].index_b == 0, "Match index mismatch");

    return true;
}

// -----------------------------------------------------------------------------
// Test 7: Controller Execution and Timing Breakdown
// -----------------------------------------------------------------------------
bool test_controller_execution() {
    Stage4Input input;
    for (int i = 0; i < 4; ++i) {
        DescribedKeypoint d;
        d.descriptor.words[0] = i;
        input.descriptors_a.push_back(d);
        input.descriptors_b.push_back(d);
    }

    V0BruteMatchingController controller;
    controller.resetTiming();

    TEST_ASSERT(controller.getTotalTime() == 0.0, "Initial time must be 0");

    Stage4Output out = controller.V0_match(input);
    TEST_ASSERT(out.matches.size() == 4, "Controller match count mismatch");
    TEST_ASSERT(controller.getTotalTime() >= 0.0, "Total time must be non-negative");
    TEST_ASSERT(controller.getHammingTime() >= 0.0, "Hamming time must be non-negative");
    TEST_ASSERT(controller.getSearchTime() >= 0.0, "Search time must be non-negative");
    TEST_ASSERT(controller.getFilteringTime() >= 0.0, "Filtering time must be non-negative");

    // Polymorphic interface
    const Service* svc = &controller;
    std::unique_ptr<Output> raw_out(svc->execute(&input));
    TEST_ASSERT(raw_out != nullptr, "execute() returned null");
    auto* s4_out = dynamic_cast<Stage4Output*>(raw_out.get());
    TEST_ASSERT(s4_out != nullptr, "Output must be Stage4Output");
    TEST_ASSERT(s4_out->matches.size() == 4, "Polymorphic match count mismatch");

    return true;
}

// -----------------------------------------------------------------------------
// Test 8: Object Interface and Serialization
// -----------------------------------------------------------------------------
bool test_object_and_serialization() {
    Stage4Input input;
    input.image_id_a = "imgA";
    input.image_id_b = "imgB";
    TEST_ASSERT(input.getType() == "Stage4Input", "Stage4Input getType mismatch");

    std::unique_ptr<Object> input_clone(input.clone());
    TEST_ASSERT(input_clone != nullptr, "clone() returned null");
    TEST_ASSERT(input_clone->getType() == "Stage4Input", "cloned type mismatch");

    input.clear();
    TEST_ASSERT(input.empty(), "clear() did not empty input");

    Stage4Output output;
    output.matches.push_back(Match{ 1, 2, 10, 0.5f });
    TEST_ASSERT(output.getType() == "Stage4Output", "Stage4Output getType mismatch");

    fs::create_directories("build");
    std::string csv_path = "build/test_matches.csv";
    std::string json_path = "build/test_matches.json";

    TEST_ASSERT(output.saveToCsv(csv_path), "Failed to save matches CSV");
    TEST_ASSERT(output.saveToJson(json_path), "Failed to save matches JSON");
    TEST_ASSERT(fs::exists(csv_path) && fs::file_size(csv_path) > 0, "Invalid CSV file on disk");
    TEST_ASSERT(fs::exists(json_path) && fs::file_size(json_path) > 0, "Invalid JSON file on disk");

    return true;
}

// -----------------------------------------------------------------------------
// Test 9: Pipeline Chaining (Stage3Output -> Stage4Input)
// -----------------------------------------------------------------------------
bool test_pipeline_chaining() {
    Stage3Output s3A, s3B;
    for (int i = 0; i < 3; ++i) {
        DescribedKeypoint dk;
        dk.keypoint.x = static_cast<float>(i * 10);
        dk.keypoint.y = static_cast<float>(i * 10);
        dk.descriptor.words[0] = static_cast<uint32_t>(i + 1);
        s3A.descriptors.push_back(dk);
        s3B.descriptors.push_back(dk);
    }

    // Direct construction from Stage 3 outputs
    Stage4Input s4Input(s3A, s3B, "left_cam", "right_cam");
    TEST_ASSERT(s4Input.sizeA() == 3, "Size A mismatch");
    TEST_ASSERT(s4Input.sizeB() == 3, "Size B mismatch");
    TEST_ASSERT(s4Input.image_id_a == "left_cam", "Image ID A mismatch");
    TEST_ASSERT(s4Input.image_id_b == "right_cam", "Image ID B mismatch");

    V0BruteMatchingController controller;
    Stage4Output s4Out = controller.V0_match(s4Input);
    TEST_ASSERT(s4Out.matches.size() == 3, "Chained matching count mismatch");

    return true;
}

// -----------------------------------------------------------------------------
// Main Test Runner
// -----------------------------------------------------------------------------
int main() {
    std::cout << "======================================================" << std::endl;
    std::cout << "       Running Stage 4 (Matching V0) Unit Test Suite  " << std::endl;
    std::cout << "======================================================" << std::endl;

    RUN_TEST(test_hamming_distance);
    RUN_TEST(test_update_best_candidates);
    RUN_TEST(test_threshold_and_ratio_test);
    RUN_TEST(test_match_creation_and_validation);
    RUN_TEST(test_brute_force_matching);
    RUN_TEST(test_cross_check);
    RUN_TEST(test_controller_execution);
    RUN_TEST(test_object_and_serialization);
    RUN_TEST(test_pipeline_chaining);

    std::cout << "======================================================" << std::endl;
    std::cout << "Summary: " << g_tests_passed << "/" << g_tests_run << " tests passed." << std::endl;
    std::cout << "======================================================" << std::endl;

    return (g_tests_passed == g_tests_run) ? 0 : 1;
}
