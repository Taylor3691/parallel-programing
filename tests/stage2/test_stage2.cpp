#include "V0-FAST.hpp"
#include "V0-preprocessing.hpp"
#include "image.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int g_tests_run = 0;
static int g_tests_passed = 0;

#define TEST_ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "\n[-] Assertion FAILED: " << msg << " (" << __FILE__ << ":" << __LINE__ << ")" << std::endl; \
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

static std::string resolvePath(const std::string& relPath) {
    if (fs::exists(relPath)) return relPath;
    if (fs::exists("../" + relPath)) return "../" + relPath;
    if (fs::exists("../../" + relPath)) return "../../" + relPath;
    return relPath;
}

static std::string resolveDemoStage2Binary() {
    for (const auto& candidate : {
        std::string("./build/demo_stage2"),
        std::string("./demo_stage2"),
        std::string("../build/demo_stage2"),
        std::string("./build/demo_stage2.exe"),
        std::string("./demo_stage2.exe")
    }) {
        if (fs::exists(candidate)) return candidate;
    }
    return "./build/demo_stage2";
}

// Bresenham 16-pixel circle offsets of radius 3 (matches V0-FAST-algorithm.cpp)
static const int kCircle16[16][2] = {
    { 0, -3}, { 1, -3}, { 2, -2}, { 3, -1},
    { 3,  0}, { 3,  1}, { 2,  2}, { 1,  3},
    { 0,  3}, {-1,  3}, {-2,  2}, {-3,  1},
    {-3,  0}, {-3, -1}, {-2, -2}, {-1, -3}
};

// Helper: load preprocessed Stage2Input from standard dataset image
static Stage2Input loadStandardStage2Input(const std::string& id = "site_03_left") {
    std::string imgPath = resolvePath("data/processed/small/standard/site_03_pair_01_left_1280x720.jpg");
    Stage1Input s1In(imgPath, id);
    V0PreprocessingController s1Ctrl;
    Stage1Output s1Out = s1Ctrl.V0_grayscaleThenBlur(s1In);
    return Stage2Input(s1Out);
}

// -----------------------------------------------------------------------------
// TC-Stage2-01: Kiểm tra Bước 1: Lọc ứng viên nhanh qua 4 điểm cực 1, 5, 9, 13
// -----------------------------------------------------------------------------
bool test_step1_filter_candidates() {
    V0FASTController controller;
    const int threshold = 20;

    // 1. Small image (< 7x7) must return 0 candidates
    GrayImage tiny(6, 6, 100);
    auto tinyCands = controller.V0_keypoint_detection_FAST_filter_candidates(tiny, threshold);
    TEST_ASSERT(tinyCands.empty(), "Image smaller than 7x7 must return empty candidates");

    // 2. Synthetic 21x21 image with controlled cardinal points:
    // - At (6, 6): 3 bright cardinal pixels (1, 5, 9) > 100 + 20 -> MUST PASS
    // - At (14, 6): 2 bright cardinal pixels (1, 5) > 100 + 20 -> MUST BE REJECTED
    // - At (10, 14): 4 dark cardinal pixels (1, 5, 9, 13) < 100 - 20 -> MUST PASS
    GrayImage img(21, 21, 100);

    // Candidate A at (6, 6): pixels 1(0,-3), 5(3,0), 9(0,3) set to 150
    img.setPixel(6, 3, 150);
    img.setPixel(9, 6, 150);
    img.setPixel(6, 9, 150);

    // Non-candidate B at (14, 6): only pixels 1(0,-3) and 5(3,0) set to 150
    img.setPixel(14, 3, 150);
    img.setPixel(17, 6, 150);

    // Candidate C at (10, 14): pixels 1, 5, 9, 13 set to 50 (dark)
    img.setPixel(10, 11, 50);
    img.setPixel(13, 14, 50);
    img.setPixel(10, 17, 50);
    img.setPixel(7, 14, 50);

    auto cands = controller.V0_keypoint_detection_FAST_filter_candidates(img, threshold);
    bool foundA = false, foundB = false, foundC = false;
    for (const auto& [cx, cy] : cands) {
        TEST_ASSERT(cx >= 3 && cx < 21 - 3 && cy >= 3 && cy < 21 - 3, "Candidate out of safe border [3, W-4]x[3, H-4]");
        if (cx == 6 && cy == 6) foundA = true;
        if (cx == 14 && cy == 6) foundB = true;
        if (cx == 10 && cy == 14) foundC = true;
    }
    TEST_ASSERT(foundA, "Point (6,6) with 3 bright cardinal pixels must pass Step 1");
    TEST_ASSERT(!foundB, "Point (14,6) with only 2 bright cardinal pixels must be rejected by Step 1");
    TEST_ASSERT(foundC, "Point (10,14) with 4 dark cardinal pixels must pass Step 1");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-02: Kiểm tra Bước 2: Kiểm tra toàn bộ đường tròn 16 điểm Bresenham (test_circle)
// -----------------------------------------------------------------------------
bool test_step2_test_circle_bresenham() {
    V0FASTController controller;
    const int threshold = 20;
    GrayImage img(31, 31, 100);

    // Point 1 at (8, 8): 9 consecutive bright pixels wrapping around index 14,15,0,1,2,3,4,5,6 -> TRUE corner
    const int wrapIndices[9] = {14, 15, 0, 1, 2, 3, 4, 5, 6};
    for (int idx : wrapIndices) {
        img.setPixel(8 + kCircle16[idx][0], 8 + kCircle16[idx][1], 140);
    }

    // Point 2 at (22, 8): 3 bright cardinal pixels (0, 4, 8) + scattered pixels (not 9 contiguous) -> FALSE corner
    for (int idx : {0, 1, 4, 5, 8, 9, 12}) {
        img.setPixel(22 + kCircle16[idx][0], 8 + kCircle16[idx][1], 140);
    }

    // Point 3 at (15, 22): 12 consecutive dark pixels (indices 2..13) -> TRUE corner for both FAST-9 and FAST-12
    for (int idx = 2; idx <= 13; ++idx) {
        img.setPixel(15 + kCircle16[idx][0], 22 + kCircle16[idx][1], 60);
    }

    std::vector<std::pair<int, int>> candidates = {{8, 8}, {22, 8}, {15, 22}};

    auto corners9 = controller.V0_keypoint_detection_FAST_test_circle(img, candidates, threshold, 9);
    TEST_ASSERT(corners9.size() == 2, "Expected 2 corners for FAST-9, got " + std::to_string(corners9.size()));
    TEST_ASSERT(corners9[0] == std::make_pair(8, 8) && corners9[1] == std::make_pair(15, 22),
                "FAST-9 confirmed corners mismatch");

    auto corners12 = controller.V0_keypoint_detection_FAST_test_circle(img, candidates, threshold, 12);
    TEST_ASSERT(corners12.size() == 1 && corners12[0] == std::make_pair(15, 22),
                "Expected only (15,22) to pass FAST-12 circle test");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-03: Kiểm tra Bước 3: Tính điểm số góc FAST response score (compute_scores)
// -----------------------------------------------------------------------------
bool test_step3_compute_scores() {
    FASTConfig cfg;
    cfg.threshold = 20;
    cfg.consecutive_pixels = 9;
    V0FASTController controller(cfg);

    GrayImage img(31, 31, 100);
    // Corner 1 at (8, 15): 9 contiguous pixels with intensity 140 (diff = +40, excess over threshold = 20 each -> score = 9 * 20 = 180)
    for (int idx = 0; idx < 9; ++idx) {
        img.setPixel(8 + kCircle16[idx][0], 15 + kCircle16[idx][1], 140);
    }
    // Corner 2 at (22, 15): 9 contiguous pixels with intensity 180 (diff = +80, excess over threshold = 60 each -> score = 9 * 60 = 540)
    for (int idx = 0; idx < 9; ++idx) {
        img.setPixel(22 + kCircle16[idx][0], 15 + kCircle16[idx][1], 180);
    }

    std::vector<std::pair<int, int>> corners = {{8, 15}, {22, 15}};
    auto kps = controller.V0_keypoint_detection_FAST_compute_scores(img, corners, cfg.threshold);

    TEST_ASSERT(kps.size() == 2, "compute_scores must return 2 keypoints");
    TEST_ASSERT(std::isfinite(kps[0].response) && kps[0].response > 0.0f, "Keypoint 0 response must be positive and finite");
    TEST_ASSERT(std::isfinite(kps[1].response) && kps[1].response > 0.0f, "Keypoint 1 response must be positive and finite");
    TEST_ASSERT(std::abs(kps[0].response - 180.0f) < 1e-4f, "Expected score 180.0 for Corner 1, got " + std::to_string(kps[0].response));
    TEST_ASSERT(std::abs(kps[1].response - 540.0f) < 1e-4f, "Expected score 540.0 for Corner 2, got " + std::to_string(kps[1].response));
    TEST_ASSERT(kps[1].response > kps[0].response, "Higher-contrast corner must have higher response score");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-04: Kiểm tra Bước 4: Khử cực đại địa phương NMS (non_max_suppression)
// -----------------------------------------------------------------------------
bool test_step4_non_max_suppression() {
    V0FASTController controller;
    GrayImage img(20, 20, 100);

    // Cluster 1 around (5,5) within 3x3 (radius=1): (5,5) has peak response 300
    // Cluster 2 around (14,14) with tie scores 250 at (14,14) and (15,14) -> tie-breaker keeps top-left (14,14)
    std::vector<Keypoint> rawKps = {
        Keypoint(4.0f, 5.0f, 120.0f),
        Keypoint(5.0f, 5.0f, 300.0f),
        Keypoint(6.0f, 6.0f, 210.0f),
        Keypoint(14.0f, 14.0f, 250.0f),
        Keypoint(15.0f, 14.0f, 250.0f)
    };

    auto nmsKps = controller.V0_keypoint_detection_FAST_non_max_suppression(img, rawKps, 1);
    TEST_ASSERT(nmsKps.size() == 2, "Expected 2 surviving keypoints after 3x3 NMS, got " + std::to_string(nmsKps.size()));
    TEST_ASSERT(nmsKps[0].x == 5.0f && nmsKps[0].y == 5.0f && nmsKps[0].response == 300.0f,
                "Peak (5,5) with score 300 must survive NMS");
    TEST_ASSERT(nmsKps[1].x == 14.0f && nmsKps[1].y == 14.0f && nmsKps[1].response == 250.0f,
                "Tie-breaker must keep (14,14)");

    // Verify minimum Chebyshev distance > nmsRadius for all pairs
    for (std::size_t i = 0; i < nmsKps.size(); ++i) {
        for (std::size_t j = i + 1; j < nmsKps.size(); ++j) {
            int dx = std::abs(static_cast<int>(nmsKps[i].x) - static_cast<int>(nmsKps[j].x));
            int dy = std::abs(static_cast<int>(nmsKps[i].y) - static_cast<int>(nmsKps[j].y));
            TEST_ASSERT(std::max(dx, dy) > 1, "Two surviving keypoints violate NMS radius = 1");
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-05: Kiểm tra Bước 5: Sắp xếp và chọn lọc Top-K keypoints (select_top_k)
// -----------------------------------------------------------------------------
bool test_step5_select_top_k() {
    V0FASTController controller;
    std::vector<Keypoint> inputKps;
    const std::vector<float> scores = {45.0f, 310.0f, 120.0f, 520.0f, 80.0f, 290.0f, 410.0f, 15.0f, 195.0f, 380.0f};
    for (std::size_t i = 0; i < scores.size(); ++i) {
        inputKps.emplace_back(static_cast<float>(i * 5 + 5), 10.0f, scores[i]);
    }

    auto top4 = controller.V0_keypoint_detection_FAST_select_top_k(inputKps, 4);
    TEST_ASSERT(top4.size() == 4, "select_top_k(4) must return 4 keypoints");

    const std::vector<float> expectedTop4 = {520.0f, 410.0f, 380.0f, 310.0f};
    for (std::size_t i = 0; i < 4; ++i) {
        TEST_ASSERT(std::abs(top4[i].response - expectedTop4[i]) < 1e-5f,
                    "Top-4 ranking mismatch at index " + std::to_string(i));
        if (i > 0) {
            TEST_ASSERT(top4[i - 1].response >= top4[i].response, "Top-K output must be sorted descending");
        }
    }

    // When maxKeypoints <= 0 or >= size, all keypoints are retained
    auto allNeg = controller.V0_keypoint_detection_FAST_select_top_k(inputKps, -1);
    TEST_ASSERT(allNeg.size() == inputKps.size(), "select_top_k(-1) must keep all keypoints");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-06: Kiểm tra luồng tích hợp toàn bộ Stage 2 (V0_keypoint_detection_FAST)
// -----------------------------------------------------------------------------
bool test_stage2_full_integration() {
    Stage2Input s2Input = loadStandardStage2Input("tc06_full");
    TEST_ASSERT(!s2Input.empty(), "Failed to prepare Stage2Input");

    FASTConfig cfg;
    cfg.threshold = 20;
    cfg.consecutive_pixels = 9;
    cfg.use_nms = true;
    cfg.nms_radius = 3;
    cfg.max_keypoints = 500;

    V0FASTController controller(cfg);
    Stage2Output out1 = controller.V0_keypoint_detection_FAST(s2Input);
    Stage2Output out2 = controller.V0_keypoint_detection_FAST(s2Input);

    const auto& kps1 = out1.getKeypoints();
    const auto& kps2 = out2.getKeypoints();
    TEST_ASSERT(!kps1.empty(), "Detected keypoints must not be empty on real image");
    TEST_ASSERT(kps1.size() <= 500, "Keypoint count must respect max_keypoints=500");
    TEST_ASSERT(kps1.size() == kps2.size(), "Execution must be 100% deterministic across runs");

    int w = s2Input.getWidth();
    int h = s2Input.getHeight();
    for (std::size_t i = 0; i < kps1.size(); ++i) {
        TEST_ASSERT(kps1[i].x >= 3.0f && kps1[i].x < w - 3.0f, "Keypoint x out of safe boundary [3, W-4]");
        TEST_ASSERT(kps1[i].y >= 3.0f && kps1[i].y < h - 3.0f, "Keypoint y out of safe boundary [3, H-4]");
        TEST_ASSERT(std::isfinite(kps1[i].response) && kps1[i].response > 0.0f, "Keypoint response must be > 0 and finite");
        TEST_ASSERT(kps1[i].x == kps2[i].x && kps1[i].y == kps2[i].y && kps1[i].response == kps2[i].response,
                    "Determinism check failed at keypoint " + std::to_string(i));
        if (i > 0) {
            TEST_ASSERT(kps1[i - 1].response >= kps1[i].response, "Keypoints must be sorted descending by response");
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-07: Kiểm tra luồng liên kết Pipeline: Handoff dữ liệu từ Stage 1 sang Stage 2
// -----------------------------------------------------------------------------
bool test_stage1_to_stage2_handoff() {
    std::string imgPath = resolvePath("data/processed/small/standard/site_03_pair_01_left_1280x720.jpg");
    Stage1Input s1Input(imgPath, "handoff_site_03");
    TEST_ASSERT(!s1Input.getImage().empty(), "Failed to load Stage 1 image");

    V0PreprocessingController s1Controller;
    Stage1Output s1Output = s1Controller.V0_grayscaleThenBlur(s1Input);
    TEST_ASSERT(!s1Output.getGrayImage().empty(), "Stage 1 output must not be empty");
    TEST_ASSERT(s1Output.getImageId() == "handoff_site_03", "Stage 1 output must preserve imageId");

    // Direct handoff constructor: Stage2Input(const Stage1Output&)
    Stage2Input s2Input(s1Output);
    TEST_ASSERT(s2Input.getImageId() == "handoff_site_03", "Stage2Input must preserve imageId from Stage1Output");
    TEST_ASSERT(s2Input.getWidth() == s1Output.getGrayImage().getWidth() &&
                s2Input.getHeight() == s1Output.getGrayImage().getHeight(),
                "Stage2Input dimensions must match Stage1Output");

    V0FASTController s2Controller;
    Stage2Output s2Output = s2Controller.V0_keypoint_detection_FAST(s2Input);
    TEST_ASSERT(s2Output.getImageId() == "handoff_site_03", "Stage2Output must preserve imageId");
    TEST_ASSERT(s2Output.getKeypointCount() > 0, "Handoff pipeline must detect > 0 keypoints");
    TEST_ASSERT(s2Output.getSourceImage().getWidth() == 1280 && s2Output.getSourceImage().getHeight() == 720,
                "Stage2Output sourceImage must match 1280x720");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-08: Kiểm tra tính toàn vẹn Data Container và thực thi đa hình Service
// -----------------------------------------------------------------------------
bool test_stage2_containers_and_service() {
    GrayImage gray(40, 30, 120);
    Stage2Input inOrig(gray, "s2_in_id");
    TEST_ASSERT(inOrig.getType() == "Stage2Input", "Stage2Input::getType() mismatch");
    TEST_ASSERT(inOrig.printInfo().find("s2_in_id") != std::string::npos, "Stage2Input::printInfo() missing id");

    std::unique_ptr<Object> inCloneObj(inOrig.clone());
    auto* inClone = dynamic_cast<Stage2Input*>(inCloneObj.get());
    TEST_ASSERT(inClone != nullptr, "Stage2Input::clone() must return Stage2Input*");
    inClone->setImage(GrayImage(40, 30, 0));
    TEST_ASSERT(inOrig.getImage().getPixel(0, 0) == 120, "Stage2Input::clone() must be a deep copy");
    inClone->clear();
    TEST_ASSERT(inClone->empty() && inClone->getImageId().empty(), "Stage2Input::clear() failed");

    std::vector<Keypoint> kps = {Keypoint(10.0f, 12.0f, 95.0f), Keypoint(20.0f, 18.0f, 150.0f)};
    Stage2Output outOrig(kps, gray, "s2_out_id");
    TEST_ASSERT(outOrig.getType() == "Stage2Output", "Stage2Output::getType() mismatch");
    TEST_ASSERT(outOrig.printInfo().find("s2_out_id") != std::string::npos, "Stage2Output::printInfo() missing id");

    std::unique_ptr<Object> outCloneObj(outOrig.clone());
    auto* outClone = dynamic_cast<Stage2Output*>(outCloneObj.get());
    TEST_ASSERT(outClone != nullptr && outClone->getKeypointCount() == 2, "Stage2Output::clone() mismatch");
    outClone->clear();
    TEST_ASSERT(outClone->getKeypointCount() == 0 && outClone->getSourceImage().empty() && outClone->getImageId().empty(),
                "Stage2Output::clear() must reset keypoints, sourceImage, and imageId");

    // Polymorphic Service execution
    V0FASTController controller;
    Service* service = &controller;
    TEST_ASSERT(service->getName() == "V0FASTController", "Service::getName() mismatch");
    TEST_ASSERT(service->execute(nullptr) == nullptr, "execute(nullptr) must return nullptr");

    Stage1Input wrongInput(ColorImage(10, 10), "wrong_type");
    TEST_ASSERT(service->execute(&wrongInput) == nullptr, "execute(Stage1Input*) on Stage 2 must return nullptr");

    Stage2Input realInput = loadStandardStage2Input("poly_s2");
    controller.resetTiming();
    std::unique_ptr<Output> polyOut(service->execute(&realInput));
    TEST_ASSERT(polyOut != nullptr, "execute(Stage2Input*) must return non-null Output*");
    auto* s2PolyOut = dynamic_cast<Stage2Output*>(polyOut.get());
    TEST_ASSERT(s2PolyOut != nullptr && s2PolyOut->getKeypointCount() > 0, "Valid Stage2Output expected from execute()");
    TEST_ASSERT(service->getExecutionTime() == controller.getStageTotalTime() && service->getExecutionTime() > 0.0,
                "Service::getExecutionTime() must match getStageTotalTime()");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-09: Kiểm tra tham số ngưỡng sáng threshold (tính đơn điệu: 10, 20, 50, 80)
// -----------------------------------------------------------------------------
bool test_parameter_threshold_monotonicity() {
    Stage2Input s2Input = loadStandardStage2Input("tc09_threshold");
    const std::vector<int> thresholds = {10, 20, 50, 80};
    std::vector<std::size_t> counts;

    FASTConfig cfg;
    cfg.consecutive_pixels = 9;
    cfg.use_nms = true;
    cfg.nms_radius = 3;
    cfg.max_keypoints = -1; // Unlimited to observe true count monotonicity

    V0FASTController controller;
    for (int t : thresholds) {
        cfg.threshold = t;
        controller.setConfig(cfg);
        Stage2Output out = controller.V0_keypoint_detection_FAST(s2Input, cfg);
        counts.push_back(out.getKeypointCount());
    }

    // Strictly non-increasing: N(10) >= N(20) >= N(50) >= N(80) > 0, and N(10) > N(80)
    for (std::size_t i = 1; i < counts.size(); ++i) {
        TEST_ASSERT(counts[i] <= counts[i - 1],
                    "Monotonicity violated between threshold " + std::to_string(thresholds[i - 1]) +
                    " (" + std::to_string(counts[i - 1]) + ") and " + std::to_string(thresholds[i]) +
                    " (" + std::to_string(counts[i]) + ")");
    }
    TEST_ASSERT(counts.front() > counts.back() && counts.back() > 0,
                "Threshold 10 must produce strictly more keypoints than threshold 80");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-10: Kiểm tra tham số consecutive_pixels (FAST-9 vs FAST-12)
// -----------------------------------------------------------------------------
bool test_parameter_consecutive_pixels() {
    Stage2Input s2Input = loadStandardStage2Input("tc10_fast9_vs_12");

    FASTConfig cfg9;
    cfg9.threshold = 20;
    cfg9.consecutive_pixels = 9;
    cfg9.use_nms = false;
    cfg9.max_keypoints = -1;
    V0FASTController ctrl9(cfg9);
    Stage2Output out9 = ctrl9.V0_keypoint_detection_FAST(s2Input, cfg9);

    FASTConfig cfg12 = cfg9;
    cfg12.consecutive_pixels = 12;
    V0FASTController ctrl12(cfg12);
    Stage2Output out12 = ctrl12.V0_keypoint_detection_FAST(s2Input, cfg12);

    TEST_ASSERT(out12.getKeypointCount() > 0, "FAST-12 should detect corners on real image");
    TEST_ASSERT(out12.getKeypointCount() < out9.getKeypointCount(),
                "FAST-12 (" + std::to_string(out12.getKeypointCount()) +
                ") must be stricter than FAST-9 (" + std::to_string(out9.getKeypointCount()) + ")");

    // Every raw corner in FAST-12 must also be a valid corner in FAST-9
    std::set<std::pair<int, int>> set9;
    for (const auto& kp : out9.getKeypoints()) {
        set9.emplace(static_cast<int>(kp.x), static_cast<int>(kp.y));
    }
    for (const auto& kp12 : out12.getKeypoints()) {
        TEST_ASSERT(set9.count({static_cast<int>(kp12.x), static_cast<int>(kp12.y)}) > 0,
                    "FAST-12 corner must be a subset of FAST-9 corners");
    }
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-11: Kiểm tra tham số bật/tắt NMS (use_nms) và bán kính lân cận (nms_radius)
// -----------------------------------------------------------------------------
bool test_parameter_nms_toggle_and_radius() {
    Stage2Input s2Input = loadStandardStage2Input("tc11_nms");

    FASTConfig cfg;
    cfg.threshold = 20;
    cfg.consecutive_pixels = 9;
    cfg.max_keypoints = -1;

    // 1. NMS disabled
    cfg.use_nms = false;
    V0FASTController ctrl(cfg);
    std::size_t countNoNms = ctrl.V0_keypoint_detection_FAST(s2Input, cfg).getKeypointCount();

    // 2. NMS enabled with radius 1 (3x3), radius 2 (5x5), radius 3 (7x7)
    cfg.use_nms = true;
    cfg.nms_radius = 1;
    std::size_t countR1 = ctrl.V0_keypoint_detection_FAST(s2Input, cfg).getKeypointCount();

    cfg.nms_radius = 2;
    std::size_t countR2 = ctrl.V0_keypoint_detection_FAST(s2Input, cfg).getKeypointCount();

    cfg.nms_radius = 3;
    std::size_t countR3 = ctrl.V0_keypoint_detection_FAST(s2Input, cfg).getKeypointCount();

    TEST_ASSERT(countNoNms > countR1, "Disabling NMS must yield more keypoints than NMS r=1");
    TEST_ASSERT(countR1 >= countR2 && countR2 >= countR3 && countR1 > countR3,
                "Increasing NMS radius must monotonically reduce keypoint count");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-12: Kiểm tra tham số giới hạn số lượng điểm đặc trưng max_keypoints (Top-K)
// -----------------------------------------------------------------------------
bool test_parameter_max_keypoints_limit() {
    Stage2Input s2Input = loadStandardStage2Input("tc12_topk");

    FASTConfig cfg;
    cfg.threshold = 20;
    cfg.consecutive_pixels = 9;
    cfg.use_nms = true;
    cfg.nms_radius = 1; // 3x3 NMS window yields > 1500 keypoints on 1280x720 image

    V0FASTController ctrl;

    cfg.max_keypoints = -1;
    Stage2Output outUnlimited = ctrl.V0_keypoint_detection_FAST(s2Input, cfg);
    std::size_t totalAfterNms = outUnlimited.getKeypointCount();
    TEST_ASSERT(totalAfterNms > 1000, "Expected > 1000 keypoints on standard 1280x720 image with threshold=20, nms_radius=1");

    for (int k : {100, 500, 1000}) {
        cfg.max_keypoints = k;
        Stage2Output outK = ctrl.V0_keypoint_detection_FAST(s2Input, cfg);
        std::size_t expectedCount = std::min(totalAfterNms, static_cast<std::size_t>(k));
        TEST_ASSERT(outK.getKeypointCount() <= static_cast<std::size_t>(k) && outK.getKeypointCount() == expectedCount,
                    "Expected " + std::to_string(expectedCount) + " keypoints, got " + std::to_string(outK.getKeypointCount()));
        // Verify sorted descending order
        const auto& kps = outK.getKeypoints();
        for (std::size_t i = 1; i < kps.size(); ++i) {
            TEST_ASSERT(kps[i - 1].response >= kps[i].response, "Top-K keypoints must be sorted descending");
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-13: Kiểm tra xử lý trường hợp biên: ảnh phẳng đồng nhất và ảnh rỗng
// -----------------------------------------------------------------------------
bool test_stage2_uniform_and_empty_edge_cases() {
    V0FASTController controller;

    // 1. Empty GrayImage
    Stage2Input emptyIn(GrayImage(), "empty_s2");
    Stage2Output emptyOut = controller.V0_keypoint_detection_FAST(emptyIn);
    TEST_ASSERT(emptyOut.getKeypointCount() == 0, "Empty image must return 0 keypoints safely");

    // 2. Image smaller than 7x7 Bresenham circle diameter
    Stage2Input smallIn(GrayImage(5, 5, 128), "small_5x5");
    Stage2Output smallOut = controller.V0_keypoint_detection_FAST(smallIn);
    TEST_ASSERT(smallOut.getKeypointCount() == 0, "5x5 image must return 0 keypoints safely");

    // 3. Uniform flat images (0, 128, 255)
    for (uint8_t val : {static_cast<uint8_t>(0), static_cast<uint8_t>(128), static_cast<uint8_t>(255)}) {
        Stage2Input flatIn(GrayImage(128, 96, val), "flat_" + std::to_string(val));
        Stage2Output flatOut = controller.V0_keypoint_detection_FAST(flatIn);
        TEST_ASSERT(flatOut.getKeypointCount() == 0,
                    "Uniform image (val=" + std::to_string(val) + ") must return 0 keypoints");
    }
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-14: Kiểm tra các hàm đo thời gian chi tiết 5 bước thuật toán FAST
// -----------------------------------------------------------------------------
bool test_stage2_timing_breakdown() {
    Stage2Input s2Input = loadStandardStage2Input("tc14_timing");

    FASTConfig cfg;
    cfg.threshold = 20;
    cfg.consecutive_pixels = 9;
    cfg.use_nms = true;
    cfg.nms_radius = 3;
    cfg.max_keypoints = 500; // Ensures Step 5 (select_top_k) is triggered since total > 500

    V0FASTController controller(cfg);
    controller.resetTiming();

    Stage2Output out = controller.V0_keypoint_detection_FAST(s2Input, cfg);
    TEST_ASSERT(out.getKeypointCount() == 500, "Expected 500 keypoints to trigger all 5 steps");

    double t1 = controller.getCandidateFilterTime();
    double t2 = controller.getCircleTestTime();
    double t3 = controller.getScoreCalculationTime();
    double t4 = controller.getNmsTime();
    double t5 = controller.getTopKSelectionTime();
    double tAlgo = controller.getAlgorithmTime();
    double tStage = controller.getStageTotalTime();

    TEST_ASSERT(std::isfinite(t1) && t1 > 0.0, "Step 1 (filter_candidates) time must be > 0");
    TEST_ASSERT(std::isfinite(t2) && t2 > 0.0, "Step 2 (test_circle) time must be > 0");
    TEST_ASSERT(std::isfinite(t3) && t3 > 0.0, "Step 3 (compute_scores) time must be > 0");
    TEST_ASSERT(std::isfinite(t4) && t4 > 0.0, "Step 4 (NMS) time must be > 0");
    TEST_ASSERT(std::isfinite(t5) && t5 > 0.0, "Step 5 (select_top_k) time must be > 0");

    double sumSteps = t1 + t2 + t3 + t4 + t5;
    TEST_ASSERT(tAlgo >= sumSteps * 0.99, "Algorithm time must be >= sum of 5 sub-steps");
    TEST_ASSERT(tStage >= tAlgo, "Stage total time must be >= algorithm time");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-15: Kiểm tra tính năng resetTiming và cộng dồn thời gian lũy tiến của Stage 2
// -----------------------------------------------------------------------------
bool test_stage2_timing_reset_and_accumulation() {
    Stage2Input s2Input = loadStandardStage2Input("tc15_accumulation");

    FASTConfig cfg;
    cfg.threshold = 20;
    cfg.consecutive_pixels = 9;
    cfg.use_nms = true;
    cfg.nms_radius = 3;
    cfg.max_keypoints = 500;

    V0FASTController controller(cfg);
    controller.resetTiming();

    TEST_ASSERT(controller.getCandidateFilterTime() == 0.0 &&
                controller.getCircleTestTime() == 0.0 &&
                controller.getScoreCalculationTime() == 0.0 &&
                controller.getNmsTime() == 0.0 &&
                controller.getTopKSelectionTime() == 0.0 &&
                controller.getAlgorithmTime() == 0.0 &&
                controller.getStageTotalTime() == 0.0,
                "All 7 timing fields must be 0.0 after resetTiming()");

    // Run 1
    controller.V0_keypoint_detection_FAST(s2Input, cfg);
    double algo1 = controller.getAlgorithmTime();
    double stage1 = controller.getStageTotalTime();
    TEST_ASSERT(algo1 > 0.0 && stage1 > 0.0, "Run 1 times must be positive");

    // Run 2 (cumulative)
    controller.V0_keypoint_detection_FAST(s2Input, cfg);
    double algo2 = controller.getAlgorithmTime();
    double stage2 = controller.getStageTotalTime();
    TEST_ASSERT(algo2 > algo1 && stage2 > stage1, "Run 2 times must strictly accumulate over Run 1");

    // Run 3 (cumulative)
    controller.V0_keypoint_detection_FAST(s2Input, cfg);
    double algo3 = controller.getAlgorithmTime();
    double stage3 = controller.getStageTotalTime();
    TEST_ASSERT(algo3 > algo2 && stage3 > stage2, "Run 3 times must strictly accumulate over Run 2");

    // Reset again
    controller.resetTiming();
    TEST_ASSERT(controller.getAlgorithmTime() == 0.0 && controller.getStageTotalTime() == 0.0 &&
                controller.getCandidateFilterTime() == 0.0,
                "resetTiming() must clear accumulated timings back to 0.0");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-16: Kiểm tra lưu và xuất dữ liệu keypoints ra file CSV và ảnh visualization
// -----------------------------------------------------------------------------
bool test_stage2_export_csv_and_visualization() {
    Stage2Input s2Input = loadStandardStage2Input("tc16_export_img");
    FASTConfig cfg;
    cfg.threshold = 20;
    cfg.max_keypoints = 250;
    V0FASTController controller(cfg);
    Stage2Output output = controller.V0_keypoint_detection_FAST(s2Input, cfg);

    std::string outDir = resolvePath("output/stage2/test_suite");
    fs::create_directories(outDir);
    std::string csvPath = outDir + "/tc16_keypoints.csv";
    std::string visPath = outDir + "/tc16_keypoints_vis.png"; // PNG lossless to verify exact red crosshair pixel

    TEST_ASSERT(output.saveKeypointsToText(csvPath), "saveKeypointsToText() returned false");
    TEST_ASSERT(fs::exists(csvPath) && fs::file_size(csvPath) > 0, "CSV file missing or empty");

    std::ifstream inCsv(csvPath);
    std::string line1, line2, line3;
    std::getline(inCsv, line1);
    std::getline(inCsv, line2);
    std::getline(inCsv, line3);
    TEST_ASSERT(line1.find("# image_id: tc16_export_img") != std::string::npos, "CSV header image_id mismatch");
    TEST_ASSERT(line2.find("# total_keypoints: " + std::to_string(output.getKeypointCount())) != std::string::npos,
                "CSV header total_keypoints mismatch");
    TEST_ASSERT(line3 == "x,y,response,size,angle,octave", "CSV column header mismatch");

    std::size_t dataRows = 0;
    std::string row;
    while (std::getline(inCsv, row)) {
        if (!row.empty()) dataRows++;
    }
    TEST_ASSERT(dataRows == output.getKeypointCount(), "CSV row count must equal keypoint count");

    // Visualization check
    TEST_ASSERT(output.saveVisualization(visPath), "saveVisualization() returned false");
    TEST_ASSERT(fs::exists(visPath) && fs::file_size(visPath) > 0, "Visualization image missing or empty");

    ColorImage visImg(visPath);
    TEST_ASSERT(visImg.getWidth() == s2Input.getWidth() && visImg.getHeight() == s2Input.getHeight(),
                "Visualization dimensions must match source image");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage2-17: Kiểm tra CLI demo_stage2 chạy mặc định, chạy với ảnh tùy chọn và xử lý lỗi
// -----------------------------------------------------------------------------
bool test_stage2_cli_execution() {
    std::string bin = resolveDemoStage2Binary();
    std::string logDir = resolvePath("output/stage2/test_suite");
    fs::create_directories(logDir);

    // 1. Default execution (no arguments)
    std::string logDefault = logDir + "/cli_tc17_default.log";
    int rcDef = std::system((bin + " > " + logDefault + " 2>&1").c_str());
    TEST_ASSERT(rcDef == 0, "demo_stage2 default mode exited with non-zero code");

    std::string csvOut = resolvePath("output/stage2/demo/fast_keypoints.csv");
    std::string visOut = resolvePath("output/stage2/demo/fast_keypoints_vis.jpg");
    TEST_ASSERT(fs::exists(csvOut) && fs::file_size(csvOut) > 0, "Missing output/stage2/demo/fast_keypoints.csv");
    TEST_ASSERT(fs::exists(visOut) && fs::file_size(visOut) > 0, "Missing output/stage2/demo/fast_keypoints_vis.jpg");

    // 2. Custom image argument
    std::string customImg = resolvePath("data/processed/small/challenging/site_01_pair_01_left_1280x720.jpg");
    std::string logCustom = logDir + "/cli_tc17_custom.log";
    int rcCustom = std::system((bin + " " + customImg + " > " + logCustom + " 2>&1").c_str());
    TEST_ASSERT(rcCustom == 0, "demo_stage2 custom image mode exited with non-zero code");

    // 3. Non-existent image argument (must fail with exit code != 0 and print [ERROR] Khong the doc anh)
    std::string logErr = logDir + "/cli_tc17_error.log";
    int rcErr = std::system((bin + " data/non_existent_stage2.jpg > " + logErr + " 2>&1").c_str());
    TEST_ASSERT(rcErr != 0, "demo_stage2 with non-existent file must return non-zero exit code");

    std::ifstream errStream(logErr);
    std::string errText((std::istreambuf_iterator<char>(errStream)), std::istreambuf_iterator<char>());
    TEST_ASSERT(errText.find("[ERROR] Khong the doc anh") != std::string::npos,
                "Expected '[ERROR] Khong the doc anh' in stderr/stdout");
    return true;
}

int main() {
    std::cout << "======================================================" << std::endl;
    std::cout << "  Running Stage 2 (FAST Keypoint V0) Unit Test Suite  " << std::endl;
    std::cout << "======================================================" << std::endl;

    RUN_TEST("TC-Stage2-01", test_step1_filter_candidates);
    RUN_TEST("TC-Stage2-02", test_step2_test_circle_bresenham);
    RUN_TEST("TC-Stage2-03", test_step3_compute_scores);
    RUN_TEST("TC-Stage2-04", test_step4_non_max_suppression);
    RUN_TEST("TC-Stage2-05", test_step5_select_top_k);
    RUN_TEST("TC-Stage2-06", test_stage2_full_integration);
    RUN_TEST("TC-Stage2-07", test_stage1_to_stage2_handoff);
    RUN_TEST("TC-Stage2-08", test_stage2_containers_and_service);
    RUN_TEST("TC-Stage2-09", test_parameter_threshold_monotonicity);
    RUN_TEST("TC-Stage2-10", test_parameter_consecutive_pixels);
    RUN_TEST("TC-Stage2-11", test_parameter_nms_toggle_and_radius);
    RUN_TEST("TC-Stage2-12", test_parameter_max_keypoints_limit);
    RUN_TEST("TC-Stage2-13", test_stage2_uniform_and_empty_edge_cases);
    RUN_TEST("TC-Stage2-14", test_stage2_timing_breakdown);
    RUN_TEST("TC-Stage2-15", test_stage2_timing_reset_and_accumulation);
    RUN_TEST("TC-Stage2-16", test_stage2_export_csv_and_visualization);
    RUN_TEST("TC-Stage2-17", test_stage2_cli_execution);

    std::cout << "======================================================" << std::endl;
    std::cout << "Summary: " << g_tests_passed << "/" << g_tests_run << " tests passed." << std::endl;
    std::cout << "======================================================" << std::endl;

    return (g_tests_passed == g_tests_run) ? 0 : 1;
}

