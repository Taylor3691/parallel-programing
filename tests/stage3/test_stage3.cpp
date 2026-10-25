#include "V0-BRIEF.hpp"

#include "image.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// Simple test harness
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

// Helper: Hamming distance between two BRIEF descriptors
int computeHammingDistance(const BriefDescriptor& a, const BriefDescriptor& b) {
    int dist = 0;
    for (std::size_t i = 0; i < BriefDescriptor::kWordCount; ++i) {
        dist += __builtin_popcount(a.words[i] ^ b.words[i]);
    }
    return dist;
}

// -----------------------------------------------------------------------------
// Test 1: Pattern Generation Determinism
// -----------------------------------------------------------------------------
bool test_pattern_generation_determinism() {
    BriefConfig cfg;
    cfg.pattern_seed = 0x42524945u;
    cfg.descriptor_bits = 256;
    cfg.patch_radius = 15;

    BriefPattern p1 = V0__description_generate_pattern(cfg);
    BriefPattern p2 = V0__description_generate_pattern(cfg);

    TEST_ASSERT(p1.tests.size() == 256, "Pattern 1 test count mismatch");
    TEST_ASSERT(p2.tests.size() == 256, "Pattern 2 test count mismatch");

    for (std::size_t i = 0; i < p1.tests.size(); ++i) {
        TEST_ASSERT(p1.tests[i].first.x == p2.tests[i].first.x, "Determinism mismatch p1.x");
        TEST_ASSERT(p1.tests[i].first.y == p2.tests[i].first.y, "Determinism mismatch p1.y");
        TEST_ASSERT(p1.tests[i].second.x == p2.tests[i].second.x, "Determinism mismatch p2.x");
        TEST_ASSERT(p1.tests[i].second.y == p2.tests[i].second.y, "Determinism mismatch p2.y");
    }
    return true;
}

// -----------------------------------------------------------------------------
// Test 2: Pattern Offsets Bounded and Non-Degenerate & Inside Patch Check
// -----------------------------------------------------------------------------
bool test_pattern_bounded_offsets() {
    BriefConfig cfg;
    cfg.patch_radius = 15;
    BriefPattern pattern = V0__description_generate_pattern(cfg);

    for (const auto& pair : pattern.tests) {
        TEST_ASSERT(std::abs(pair.first.x) <= 15, "first.x out of patch bounds");
        TEST_ASSERT(std::abs(pair.first.y) <= 15, "first.y out of patch bounds");
        TEST_ASSERT(std::abs(pair.second.x) <= 15, "second.x out of patch bounds");
        TEST_ASSERT(std::abs(pair.second.y) <= 15, "second.y out of patch bounds");
        TEST_ASSERT(pair.first.x != pair.second.x || pair.first.y != pair.second.y,
                    "Degenerate pair where p1 == p2");
    }

    // Border check verification with is_description_inside_patch
    GrayImage img(100, 100, 128);
    Keypoint safe_kp{ 50.0f, 50.0f, 1.0f, 1.0f, 0.0f, "safe" };
    Keypoint border_kp{ 10.0f, 10.0f, 1.0f, 1.0f, 0.0f, "border" };
    TEST_ASSERT(V0__is_description_inside_patch(img, safe_kp, pattern, cfg), "Safe keypoint must be inside patch");
    TEST_ASSERT(!V0__is_description_inside_patch(img, border_kp, pattern, cfg), "Border keypoint (< 15 px) must not be inside patch");

    return true;
}

// -----------------------------------------------------------------------------
// Test 3: Exact Binary Comparison Rule (I(p) < I(q) => 1, else 0) & Bit Packing
// -----------------------------------------------------------------------------
bool test_binary_comparison_rule() {
    GrayImage img(10, 10, 50);
    // Point p at (1, 1), Point q at (2, 2)
    BriefSamplePair pair1{ { 1, 1 }, { 2, 2 } };

    // Case 1: p = 50, q = 50 -> false (equal)
    TEST_ASSERT(!V0__description_compare_samples(img, pair1), "Equal intensities must yield bit 0");

    // Case 2: p = 40, q = 50 -> true (p < q)
    img.at(1, 1) = 40;
    img.at(2, 2) = 50;
    TEST_ASSERT(V0__description_compare_samples(img, pair1), "p < q must yield bit 1");

    // Case 3: p = 60, q = 50 -> false (p > q)
    img.at(1, 1) = 60;
    img.at(2, 2) = 50;
    TEST_ASSERT(!V0__description_compare_samples(img, pair1), "p > q must yield bit 0");

    // Bit manipulation verification on BriefDescriptor
    BriefDescriptor desc{};
    for (std::size_t w = 0; w < BriefDescriptor::kWordCount; ++w) {
        TEST_ASSERT(desc.words[w] == 0, "Initial descriptor must be 0");
    }

    std::vector<std::size_t> test_bits = { 0, 1, 31, 32, 33, 63, 64, 127, 128, 255 };
    for (auto b : test_bits) {
        V0__description_set_descriptor_bit(desc, b, true);
    }

    for (std::size_t i = 0; i < 256; ++i) {
        bool expected = (std::find(test_bits.begin(), test_bits.end(), i) != test_bits.end());
        TEST_ASSERT(desc.getBit(i) == expected, "Bit retrieval mismatch");
    }

    // Clear bit 31
    V0__description_set_descriptor_bit(desc, 31, false);
    TEST_ASSERT(!desc.getBit(31), "Bit 31 should be cleared");

    return true;
}

// -----------------------------------------------------------------------------
// Test 4: Compute Descriptor on Image Patch
// -----------------------------------------------------------------------------
bool test_compute_descriptor() {
    const int W = 64, H = 64;
    GrayImage img(W, H, 0);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            img.at(x, y) = static_cast<uint8_t>((x * 4) % 256);
        }
    }
    BriefConfig cfg;
    BriefPattern pattern = V0__description_generate_pattern(cfg);
    Keypoint kp{ 32.0f, 32.0f, 10.0f, 1.0f, 0.0f, "kp_grad" };

    BriefDescriptor desc = V0__description_compute_descriptor(img, kp, pattern, cfg);
    TEST_ASSERT(BriefDescriptor::kWordCount == 8, "Descriptor word count must be 8");

    int ones = 0;
    for (std::size_t i = 0; i < 256; ++i) {
        if (desc.getBit(i)) ones++;
    }
    TEST_ASSERT(ones > 0 && ones < 256, "Gradient descriptor must have valid mix of 0s and 1s");
    return true;
}

// -----------------------------------------------------------------------------
// Test 6: Border Rejection Policy
// -----------------------------------------------------------------------------
bool test_border_rejection() {
    GrayImage img(50, 50, 100);
    BriefConfig cfg; // patch_radius = 15
    BriefPattern pattern = V0__description_generate_pattern(cfg);

    // Keypoints near boundary (< 15 px) should be rejected
    Keypoint kp_corner{ 5.0f, 5.0f, 1.0f, 1.0f, 0.0f, "corner" };
    Keypoint kp_left{ 10.0f, 25.0f, 1.0f, 1.0f, 0.0f, "left" };
    Keypoint kp_right{ 48.0f, 25.0f, 1.0f, 1.0f, 0.0f, "right" };
    Keypoint kp_nan{ std::numeric_limits<float>::quiet_NaN(), 25.0f, 1.0f, 1.0f, 0.0f, "nan" };

    // Center keypoints (>= 15 and <= 50 - 15 - 1 = 34) should be valid
    Keypoint kp_center{ 25.0f, 25.0f, 1.0f, 1.0f, 0.0f, "center" };

    Stage3Input input;
    input.image = img;
    input.keypoints = { kp_corner, kp_left, kp_right, kp_nan, kp_center };

    Stage3Output output = V0__description_BRIEF(input, cfg);

    TEST_ASSERT(output.skipped_border_keypoints == 4, "Expected 4 keypoints to be rejected");
    TEST_ASSERT(output.descriptors.size() == 1, "Expected 1 keypoint descriptor generated");
    TEST_ASSERT(output.descriptors[0].keypoint.image_id == "center", "Accepted keypoint mismatch");

    return true;
}

// -----------------------------------------------------------------------------
// Test 7: Photometric Invariance (Strict Monotonic Contrast & Brightness Change)
// -----------------------------------------------------------------------------
bool test_photometric_invariance() {
    const int W = 64, H = 64;
    GrayImage base(W, H, 0);

    // Create synthetic gradient image
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            base.at(x, y) = static_cast<uint8_t>((x * 3 + y * 2) % 200);
        }
    }

    // Modified 1: Add constant brightness offset +30
    GrayImage bright(W, H, 0);
    for (int i = 0; i < W * H; ++i) {
        bright.at(i % W, i / W) = static_cast<uint8_t>(std::min(255, base.at(i % W, i / W) + 30));
    }

    // Modified 2: Linear contrast scaling * 1.2
    GrayImage contrast(W, H, 0);
    for (int i = 0; i < W * H; ++i) {
        contrast.at(i % W, i / W) = static_cast<uint8_t>(std::min(255, static_cast<int>(base.at(i % W, i / W) * 1.2f)));
    }

    BriefConfig cfg;
    BriefPattern pattern = V0__description_generate_pattern(cfg);
    Keypoint kp{ 32.0f, 32.0f, 5.0f, 1.0f, 0.0f, "gradient_kp" };

    BriefDescriptor d_base = V0__description_compute_descriptor(base, kp, pattern, cfg);
    BriefDescriptor d_bright = V0__description_compute_descriptor(bright, kp, pattern, cfg);
    BriefDescriptor d_contrast = V0__description_compute_descriptor(contrast, kp, pattern, cfg);

    int dist_bright = computeHammingDistance(d_base, d_bright);
    int dist_contrast = computeHammingDistance(d_base, d_contrast);

    TEST_ASSERT(dist_bright == 0, "Descriptor must be strictly invariant to brightness shifts");
    TEST_ASSERT(dist_contrast == 0, "Descriptor must be strictly invariant to monotonic contrast scaling");

    return true;
}

// -----------------------------------------------------------------------------
// Test 8: Spatial Translation Invariance
// -----------------------------------------------------------------------------
bool test_spatial_translation_invariance() {
    const int W = 128, H = 128;
    GrayImage img(W, H, 10);

    // Draw a synthetic square at (30, 30)
    for (int y = 20; y <= 40; ++y) {
        for (int x = 20; x <= 40; ++x) {
            img.at(x, y) = static_cast<uint8_t>(100 + (x - 20) * 3 + (y - 20) * 2);
        }
    }

    // Draw an identical square translated to (80, 80)
    for (int y = 70; y <= 90; ++y) {
        for (int x = 70; x <= 90; ++x) {
            img.at(x, y) = static_cast<uint8_t>(100 + (x - 70) * 3 + (y - 70) * 2);
        }
    }

    BriefConfig cfg;
    BriefPattern pattern = V0__description_generate_pattern(cfg);

    Keypoint kp1{ 30.0f, 30.0f, 1.0f, 1.0f, 0.0f, "pattern_original" };
    Keypoint kp2{ 80.0f, 80.0f, 1.0f, 1.0f, 0.0f, "pattern_translated" };

    BriefDescriptor d1 = V0__description_compute_descriptor(img, kp1, pattern, cfg);
    BriefDescriptor d2 = V0__description_compute_descriptor(img, kp2, pattern, cfg);

    int dist = computeHammingDistance(d1, d2);
    TEST_ASSERT(dist == 0, "Descriptor must be strictly identical under pure spatial translation");

    return true;
}

// -----------------------------------------------------------------------------
// Test 9: Steered Rotation Support (use_keypoint_angle)
// -----------------------------------------------------------------------------
bool test_steered_rotation_support() {
    // Test that angle transformation executes without crashing and rotates offsets
    BriefConfig cfg;
    cfg.use_keypoint_angle = true;

    Keypoint kp{ 30.0f, 30.0f, 1.0f, 1.0f, static_cast<float>(M_PI / 2.0), "rotated" };
    BriefTestPair test{ { 10, 0 }, { 0, 10 } };

    BriefSamplePair transformed = V0__description_transform_test_pair(kp, test, cfg);

    // Offset (10, 0) rotated by 90 deg -> (0, 10)
    // Offset (0, 10) rotated by 90 deg -> (-10, 0)
    TEST_ASSERT(transformed.first.x == 30, "Rotated p1.x mismatch");
    TEST_ASSERT(transformed.first.y == 40, "Rotated p1.y mismatch");
    TEST_ASSERT(transformed.second.x == 20, "Rotated p2.x mismatch");
    TEST_ASSERT(transformed.second.y == 30, "Rotated p2.y mismatch");

    return true;
}

// -----------------------------------------------------------------------------
// Test 7: Data Container and Service Interface (getType, clone, clear, execute)
// -----------------------------------------------------------------------------
bool test_data_container_and_service() {
    // 1. Stage3Input object interface
    Stage3Input input;
    input.image = GrayImage(10, 10, 1);
    input.image_id = "test_obj";
    input.keypoints.push_back(Keypoint{ 5.0f, 5.0f, 1.0f, 1.0f, 0.0f, "test_kp" });

    TEST_ASSERT(input.getType() == "Stage3Input", "Input type mismatch");
    TEST_ASSERT(!input.printInfo().empty(), "Input printInfo empty");

    std::unique_ptr<Object> cloned_input(input.clone());
    auto* s3_clone = dynamic_cast<Stage3Input*>(cloned_input.get());
    TEST_ASSERT(s3_clone != nullptr, "Clone failed");
    TEST_ASSERT(s3_clone->image.width == 10, "Cloned image width mismatch");
    TEST_ASSERT(s3_clone->keypoints.size() == 1, "Cloned keypoints size mismatch");

    s3_clone->clear();
    TEST_ASSERT(s3_clone->image.empty(), "Cleared image must be empty");
    TEST_ASSERT(s3_clone->keypoints.empty(), "Cleared keypoints must be empty");

    // 2. Stage3Output object interface
    Stage3Output output;
    output.descriptors.push_back(DescribedKeypoint{});
    TEST_ASSERT(output.getType() == "Stage3Output", "Output type mismatch");
    TEST_ASSERT(!output.printInfo().empty(), "Output printInfo empty");

    std::unique_ptr<Object> cloned_output(output.clone());
    auto* out_clone = dynamic_cast<Stage3Output*>(cloned_output.get());
    TEST_ASSERT(out_clone != nullptr && out_clone->descriptors.size() == 1, "Output clone failed");
    out_clone->clear();
    TEST_ASSERT(out_clone->descriptors.empty(), "Output clear failed");

    // 3. Service polymorphic execute
    BriefConfig cfg;
    V0BriefController controller(cfg);
    TEST_ASSERT(controller.getName() == "V0BriefController", "Service name mismatch");

    GrayImage img(64, 64, 50);
    Stage3Input polyInput;
    polyInput.image = img;
    polyInput.keypoints.push_back(Keypoint{ 32.0f, 32.0f, 10.0f, 1.0f, 0.0f, "kp1" });
    polyInput.keypoints.push_back(Keypoint{ 5.0f, 5.0f, 5.0f, 1.0f, 0.0f, "border_kp" });

    const Service* svc = &controller;
    std::unique_ptr<Output> raw_out(svc->execute(&polyInput));
    TEST_ASSERT(raw_out != nullptr, "Service returned null output");
    auto* s3_out = dynamic_cast<Stage3Output*>(raw_out.get());
    TEST_ASSERT(s3_out != nullptr, "Output must be castable to Stage3Output");
    TEST_ASSERT(s3_out->descriptors.size() == 1, "Descriptors count mismatch");
    TEST_ASSERT(s3_out->skipped_border_keypoints == 1, "Skipped border count mismatch");
    TEST_ASSERT(svc->getExecutionTime() >= 0.0, "Service execution time must be non-negative");

    return true;
}

// -----------------------------------------------------------------------------
// Test 10: Edge Cases (Uniform Image, Empty Keypoints, Out-of-Bounds Keypoints)
// -----------------------------------------------------------------------------
bool test_edge_cases() {
    BriefConfig cfg;
    V0BriefController controller(cfg);

    // Case 1: Uniform image -> descriptor is strictly 0
    GrayImage img_uni(64, 64, 128);
    Keypoint kp_uni{ 32.0f, 32.0f, 10.0f, 1.0f, 0.0f, "img_uniform" };
    BriefPattern pattern = V0__description_generate_pattern(cfg);
    BriefDescriptor desc_uni = V0__description_compute_descriptor(img_uni, kp_uni, pattern, cfg);
    for (std::size_t w = 0; w < BriefDescriptor::kWordCount; ++w) {
        TEST_ASSERT(desc_uni.words[w] == 0, "Descriptor words on uniform patch must be strictly 0");
    }

    // Case 2: Empty keypoints list -> empty output without crashing
    Stage3Input empty_input;
    empty_input.image = img_uni;
    Stage3Output empty_output = controller.V0_description_BRIEF(empty_input);
    TEST_ASSERT(empty_output.descriptors.empty(), "Empty input keypoints must yield empty descriptors");
    TEST_ASSERT(empty_output.skipped_border_keypoints == 0, "Empty input must have 0 skipped keypoints");

    // Case 3: Out-of-bounds keypoints (negative or exceeding width/height)
    Stage3Input oob_input;
    oob_input.image = img_uni;
    oob_input.keypoints.push_back(Keypoint{ -10.0f, -10.0f, 1.0f, 1.0f, 0.0f, "neg" });
    oob_input.keypoints.push_back(Keypoint{ 200.0f, 200.0f, 1.0f, 1.0f, 0.0f, "oob" });
    Stage3Output oob_output = controller.V0_description_BRIEF(oob_input);
    TEST_ASSERT(oob_output.descriptors.empty(), "Out-of-bounds keypoints must be rejected");
    TEST_ASSERT(oob_output.skipped_border_keypoints == 2, "Expected 2 rejected out-of-bounds keypoints");

    return true;
}

// -----------------------------------------------------------------------------
// Test 12: Config Serialization & Deserialization
// -----------------------------------------------------------------------------
bool test_config_io() {
    fs::create_directories("build");
    std::string tmp_path = "build/tmp_test_config.ini";
    BriefConfig original;
    original.descriptor_bits = 256;
    original.patch_radius = 12;
    original.use_keypoint_angle = true;
    original.pattern_seed = 0x12345678u;

    TEST_ASSERT(save_brief_config(tmp_path, original), "Failed to save test config");

    BriefConfig loaded = load_brief_config(tmp_path);
    TEST_ASSERT(loaded.descriptor_bits == original.descriptor_bits, "Loaded bits mismatch");
    TEST_ASSERT(loaded.patch_radius == original.patch_radius, "Loaded radius mismatch");
    TEST_ASSERT(loaded.use_keypoint_angle == original.use_keypoint_angle, "Loaded angle mode mismatch");
    TEST_ASSERT(loaded.pattern_seed == original.pattern_seed, "Loaded seed mismatch");

    fs::remove(tmp_path);
    return true;
}

// -----------------------------------------------------------------------------
// Test 13: Output JSON and CSV Export
// -----------------------------------------------------------------------------
bool test_output_export() {
    Stage3Output out;
    out.timing.total_ms = 1.234;
    out.skipped_border_keypoints = 2;

    DescribedKeypoint dk;
    dk.keypoint = Keypoint{ 25.0f, 25.0f, 15.5f, 1.0f, 0.0f, "export_kp" };
    dk.descriptor.words = { 1, 2, 3, 4, 5, 6, 7, 8 };
    out.descriptors.push_back(dk);

    fs::create_directories("build");
    std::string csv_path = "build/test_out.csv";
    std::string json_path = "build/test_out.json";

    TEST_ASSERT(out.saveToCsv(csv_path), "Failed to save CSV");
    TEST_ASSERT(out.saveToJson(json_path), "Failed to save JSON");

    TEST_ASSERT(fs::exists(csv_path) && fs::file_size(csv_path) > 0, "CSV file invalid");
    TEST_ASSERT(fs::exists(json_path) && fs::file_size(json_path) > 0, "JSON file invalid");

    fs::remove(csv_path);
    fs::remove(json_path);
    return true;
}

// -----------------------------------------------------------------------------
// Test 14: Generate Worked Example for Report
// -----------------------------------------------------------------------------
bool test_generate_worked_example() {
    fs::create_directories("output");
    const int W = 64, H = 64;
    GrayImage img(W, H, 40);

    // Draw an asymmetric corner + gradient target
    for (int y = 15; y < 45; ++y) {
        for (int x = 15; x < 45; ++x) {
            int val = 40 + (x - 15) * 5 + (y - 15) * 2;
            img.at(x, y) = static_cast<uint8_t>(std::clamp(val, 0, 255));
        }
    }
    // High-contrast quadrant
    for (int y = 15; y < 30; ++y) {
        for (int x = 15; x < 30; ++x) {
            img.at(x, y) = 220;
        }
    }

    BriefConfig cfg;
    cfg.pattern_seed = 0x42524945u;
    BriefPattern pattern = V0__description_generate_pattern(cfg);

    Keypoint kp{ 30.0f, 30.0f, 25.0f, 1.0f, 0.0f, "worked_example_kp" };

    Stage3Input input;
    input.image = img;
    input.image_id = "worked_example_synthetic";
    input.keypoints.push_back(kp);

    Stage3Output output = V0__description_BRIEF(input, cfg);

    TEST_ASSERT(output.descriptors.size() == 1, "Failed to describe worked example");

    std::string json_file = "output/stage3_example.json";
    TEST_ASSERT(output.saveToJson(json_file), "Failed to save worked example JSON");

    std::string csv_file = "output/stage3_example.csv";
    TEST_ASSERT(output.saveToCsv(csv_file), "Failed to save worked example CSV");

    // Also export patch pixels for notebook visualization
    std::ofstream pf("output/stage3_patch.csv");
    pf << "x,y,intensity\n";
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            pf << x << "," << y << "," << static_cast<int>(img.at(x, y)) << "\n";
        }
    }

    // Export the 256 test pair coordinates for visualization
    std::ofstream tf("output/stage3_tests.csv");
    tf << "pair_idx,p1_x,p1_y,p2_x,p2_y,bit_val\n";
    for (std::size_t i = 0; i < pattern.tests.size(); ++i) {
        BriefSamplePair s = V0__description_transform_test_pair(kp, pattern.tests[i], cfg);
        bool bit = V0__description_compare_samples(img, s);
        tf << i << "," << s.first.x << "," << s.first.y << ","
           << s.second.x << "," << s.second.y << "," << (bit ? 1 : 0) << "\n";
    }

    std::cout << "\n  -> Generated worked example artifacts in output/" << std::endl;
    return true;
}

// -----------------------------------------------------------------------------
// Main Test Runner
// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
// Test 15: Stage 2 -> Stage 3 Interoperability
// -----------------------------------------------------------------------------
bool test_stage2_stage3_interoperability() {
    const int W = 100, H = 100;
    GrayImage img(W, H, 128);
    for (int y = 20; y < 80; ++y) {
        for (int x = 20; x < 80; ++x) {
            img.at(x, y) = static_cast<uint8_t>((x * 7 + y * 13) % 256);
        }
    }

    std::vector<Keypoint> kps;
    kps.emplace_back(50.0f, 50.0f, 40.0f, 16.0f, 0.0f, 0);
    kps.emplace_back(30.0f, 30.0f, 50.0f, 16.0f, 0.0f, 0);

    Stage2Output s2Out(kps, img, "interop_test_img");

    // 1. Direct construction of Stage3Input from Stage2Output
    Stage3Input s3In(s2Out);
    TEST_ASSERT(s3In.image_id == "interop_test_img", "Image ID not propagated to Stage3Input");
    TEST_ASSERT(s3In.keypoints.size() == 2, "Keypoints count mismatch in Stage3Input conversion");
    TEST_ASSERT(s3In.image.getWidth() == W && s3In.image.getHeight() == H, "Image dimensions mismatch");

    // 2. Typed call to V0BriefController::V0_description_BRIEF(Stage2Output)
    V0BriefController controller;
    Stage3Output s3Out1 = controller.V0_description_BRIEF(s2Out);
    TEST_ASSERT(s3Out1.descriptors.size() == 2, "Expected 2 descriptors from typed call");

    // 3. Polymorphic call to Service::execute with Stage3Input constructed from Stage2Output
    const Service* svc = &controller;
    std::unique_ptr<Output> outPtr(svc->execute(&s3In));
    TEST_ASSERT(outPtr != nullptr, "Polymorphic execute returned null pointer");
    auto* s3OutPolymorphic = dynamic_cast<Stage3Output*>(outPtr.get());
    TEST_ASSERT(s3OutPolymorphic != nullptr, "Polymorphic output is not Stage3Output");
    TEST_ASSERT(s3OutPolymorphic->descriptors.size() == 2, "Expected 2 descriptors from polymorphic call");

    return true;
}

// -----------------------------------------------------------------------------
// Test 11: Detailed Timing Breakdown and Min/Max Image Tracking
// -----------------------------------------------------------------------------
bool test_stage3_timing_breakdown() {
    V0BriefController controller;
    controller.resetTiming();

    TEST_ASSERT(controller.getStageTotalTime() == 0.0, "Initial stage total time must be 0");
    TEST_ASSERT(controller.getAlgorithmTime() == 0.0, "Initial algorithm time must be 0");
    TEST_ASSERT(controller.getPatternTime() == 0.0, "Initial pattern time must be 0");
    TEST_ASSERT(controller.getBorderCheckTime() == 0.0, "Initial border check time must be 0");
    TEST_ASSERT(controller.getDescriptorTime() == 0.0, "Initial descriptor time must be 0");
    TEST_ASSERT(controller.getMinImageTime() == 0.0, "Initial min image time must be 0");
    TEST_ASSERT(controller.getMaxImageTime() == 0.0, "Initial max image time must be 0");

    // Run Image 1
    GrayImage img1(80, 80, 100);
    std::vector<Keypoint> kps1;
    for (int i = 0; i < 5; ++i) {
        kps1.emplace_back(20.0f + i * 8.0f, 20.0f + i * 8.0f, 10.0f, 1.0f, 0.0f, "img1");
    }
    Stage3Input input1(img1, kps1, "img1");
    Stage3Output out1 = controller.V0_description_BRIEF(input1);

    TEST_ASSERT(out1.descriptors.size() == 5, "Descriptors size mismatch");
    TEST_ASSERT(controller.getPatternTime() >= 0.0, "Pattern time must be non-negative");
    TEST_ASSERT(controller.getBorderCheckTime() >= 0.0, "Border check time must be non-negative");
    TEST_ASSERT(controller.getDescriptorTime() >= 0.0, "Descriptor time must be non-negative");
    TEST_ASSERT(controller.getAlgorithmTime() >= 0.0, "Algorithm time must be non-negative");
    TEST_ASSERT(controller.getStageTotalTime() >= 0.0, "Stage total time must be non-negative");
    TEST_ASSERT(controller.getMinImageTime() > 0.0, "Min image time must be > 0 after image 1");
    TEST_ASSERT(controller.getMaxImageTime() > 0.0, "Max image time must be > 0 after image 1");
    TEST_ASSERT(controller.getMinImageTime() == controller.getMaxImageTime(), "Min and Max must match for 1 image");

    return true;
}

// -----------------------------------------------------------------------------
// Test 12: Timing Reset and Cumulative Measurement Across Multiple Images
// -----------------------------------------------------------------------------
bool test_stage3_timing_reset_and_cumulative() {
    V0BriefController controller;
    controller.resetTiming();
    TEST_ASSERT(controller.getStageTotalTime() == 0.0, "Initial stage total time must be 0");

    GrayImage img1(80, 80, 100);
    std::vector<Keypoint> kps1;
    for (int i = 0; i < 5; ++i) {
        kps1.emplace_back(20.0f + i * 8.0f, 20.0f + i * 8.0f, 10.0f, 1.0f, 0.0f, "img1");
    }
    Stage3Input input1(img1, kps1, "img1");
    controller.V0_description_BRIEF(input1);
    double timeImg1 = controller.getStageTotalTime();
    TEST_ASSERT(timeImg1 >= 0.0, "Time after run 1 must be non-negative");

    GrayImage img2(120, 120, 120);
    std::vector<Keypoint> kps2;
    for (int i = 0; i < 20; ++i) {
        kps2.emplace_back(20.0f + (i % 5) * 15.0f, 20.0f + (i / 5) * 15.0f, 10.0f, 1.0f, 0.0f, "img2");
    }
    Stage3Input input2(img2, kps2, "img2");
    controller.V0_description_BRIEF(input2);

    TEST_ASSERT(controller.getMinImageTime() <= controller.getMaxImageTime(), "Min must be <= Max after multiple images");
    TEST_ASSERT(controller.getStageTotalTime() >= timeImg1, "Stage total time must accumulate across runs");

    // Test resetTiming
    controller.resetTiming();
    TEST_ASSERT(controller.getStageTotalTime() == 0.0, "Stage total time must be reset to 0");
    TEST_ASSERT(controller.getAlgorithmTime() == 0.0, "Algorithm time must be reset to 0");
    TEST_ASSERT(controller.getMinImageTime() == 0.0, "Min image time must be reset to 0");
    TEST_ASSERT(controller.getMaxImageTime() == 0.0, "Max image time must be reset to 0");

    return true;
}

int main() {
    std::cout << "======================================================" << std::endl;
    std::cout << "       Running Stage 3 (BRIEF V0) Unit Test Suite     " << std::endl;
    std::cout << "======================================================" << std::endl;

    RUN_TEST("TC-Stage3-01", test_pattern_generation_determinism);
    RUN_TEST("TC-Stage3-02", test_pattern_bounded_offsets);
    RUN_TEST("TC-Stage3-03", test_binary_comparison_rule);
    RUN_TEST("TC-Stage3-04", test_compute_descriptor);
    RUN_TEST("TC-Stage3-05", test_generate_worked_example);
    RUN_TEST("TC-Stage3-06", test_stage2_stage3_interoperability);
    RUN_TEST("TC-Stage3-07", test_data_container_and_service);
    RUN_TEST("TC-Stage3-08", test_border_rejection);
    RUN_TEST("TC-Stage3-09", test_config_io);
    RUN_TEST("TC-Stage3-10", test_edge_cases);
    RUN_TEST("TC-Stage3-11", test_stage3_timing_breakdown);
    RUN_TEST("TC-Stage3-12", test_stage3_timing_reset_and_cumulative);
    RUN_TEST("TC-Stage3-13", test_output_export);
    RUN_TEST("TC-Stage3-14", test_photometric_invariance);

    std::cout << "======================================================" << std::endl;
    std::cout << "Summary: " << g_tests_passed << "/" << g_tests_run << " tests passed." << std::endl;
    std::cout << "======================================================" << std::endl;

    return (g_tests_passed == g_tests_run) ? 0 : 1;
}
