/**
 * @file test_stage2.cpp
 * @brief Comprehensive functional and validation tests for Stage 2 Harris Detector
 *        evaluating on two complementary synthetic test images generated on the fly.
 */

#include "V0-harris.hpp"
#include "image_io.hpp"

#include <iostream>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <string>

namespace fs = std::filesystem;

void testSample(
    const std::string& title,
    const GrayImage& image,
    const std::string& prefix,
    const Stage2Config& config
) {
    std::cout << "\n--------------------------------------------------------\n";
    std::cout << "Testing: " << title << "\n";
    std::cout << "Dimensions: " << image.width << "x" << image.height << "\n";
    std::cout << "--------------------------------------------------------\n";

    int width = image.width;
    int height = image.height;

    // Save input image
    ImageIO::saveBMP(prefix + "_input.bmp", image);
    std::cout << "[Pass] Saved input BMP: " << prefix << "_input.bmp\n";

    Stage2Input input(image, prefix);

    // 1. Procedural Execution
    Stage2Result result = V0__keypoint_detection_process(input, config);

    std::cout << "[Pass] Keypoints detected: " << result.keypoints.size() << "\n";
    assert(!result.keypoints.empty() && "Keypoints list should not be empty on synthetic image!");
    if (config.max_keypoints > 0) {
        assert(static_cast<int>(result.keypoints.size()) <= config.max_keypoints && "Keypoint count must not exceed max_keypoints!");
    }

    // 2. Validate all keypoints (Coordinates, boundaries, finite numbers, sorting)
    for (size_t i = 0; i < result.keypoints.size(); ++i) {
        const auto& kp = result.keypoints[i];
        assert(std::isfinite(kp.x) && std::isfinite(kp.y) && "Coordinates must be finite!");
        assert(std::isfinite(kp.response) && "Response must be finite!");
        assert(kp.x >= config.border_size && kp.x < width - config.border_size && "Keypoint x out of valid boundary!");
        assert(kp.y >= config.border_size && kp.y < height - config.border_size && "Keypoint y out of valid boundary!");

        if (i > 0) {
            // Check descending order of response
            assert(kp.response <= result.keypoints[i - 1].response + 1e-5f && "Keypoints must be sorted by descending response!");
        }
    }
    std::cout << "[Pass] All keypoints verified (bounds, finiteness, sorting order).\n";

    // 3. Test determinism across multiple runs
    Stage2Result result2 = V0__keypoint_detection_process(input, config);
    assert(result.keypoints.size() == result2.keypoints.size() && "Output count must be deterministic!");
    for (size_t i = 0; i < result.keypoints.size(); ++i) {
        assert(result.keypoints[i].x == result2.keypoints[i].x && "Keypoint x must match across runs!");
        assert(result.keypoints[i].y == result2.keypoints[i].y && "Keypoint y must match across runs!");
        assert(std::abs(result.keypoints[i].response - result2.keypoints[i].response) < 1e-6f && "Response must match across runs!");
    }
    std::cout << "[Pass] Determinism verified: identical keypoints across multiple runs.\n";

    // 4. Test Service Polymorphic execution
    HarrisKeypointService service(config);
    Output* serviceOutput = service.execute(&input);
    assert(serviceOutput != nullptr && "Service execution must return non-null output!");
    auto* sResult = dynamic_cast<Stage2Result*>(serviceOutput);
    assert(sResult != nullptr && "Service output must be Stage2Result!");
    assert(sResult->keypoints.size() == result.keypoints.size() && "Service output must match procedural function!");
    delete serviceOutput;
    std::cout << "[Pass] Polymorphic HarrisKeypointService verified.\n";

    // 5. Save outputs
    bool csvOk = result.saveKeypointsCSV(prefix + "_keypoints.csv");
    assert(csvOk && "Saving keypoints CSV must succeed!");
    bool jsonOk = result.saveKeypointsJSON(prefix + "_keypoints.json");
    assert(jsonOk && "Saving keypoints JSON must succeed!");

    bool rMapOk = ImageIO::saveNormalizedFloatBMP(prefix + "_response_map.bmp", result.response_map);
    assert(rMapOk && "Saving response map BMP must succeed!");

    ColorImage visualization = ImageIO::drawKeypoints(image, result.keypoints);
    bool visOk = ImageIO::saveBMP(prefix + "_visualization.bmp", visualization);
    assert(visOk && "Saving visualization BMP must succeed!");

    std::cout << "[Pass] Successfully exported CSV, JSON, Response Map, and Visualization BMPs for " << prefix << ".\n";
    std::cout << result.timing.printInfo() << "\n";
}

void runTests() {
    std::cout << "========================================================\n";
    std::cout << "     RUNNING STAGE 2 (HARRIS CORNER DETECTOR) TESTS     \n";
    std::cout << "========================================================\n";

    fs::create_directories("output");

    Stage2Config config;
    config.harris_window_size = 3;
    config.harris_k = 0.04f;
    config.response_threshold = 10.0f;
    config.nms_radius = 2;
    config.max_keypoints = 200;
    config.border_size = 15;

    // Sample 1: Geometric Checkerboard & Shapes
    GrayImage sample1 = ImageIO::createSyntheticCornerTestImage(400, 300);
    testSample("Sample 1 - Geometric Checkerboard & Diamond Shapes", sample1, "output/synthetic1", config);

    // Sample 2: Multi-Polygon & Step Contrast
    GrayImage sample2 = ImageIO::createSyntheticMultiShapeImage(400, 300);
    testSample("Sample 2 - Multi-Polygon, Star & Contrast Wedge", sample2, "output/synthetic2", config);

    std::cout << "========================================================\n";
    std::cout << "         ALL STAGE 2 TESTS PASSED SUCCESSFULLY!         \n";
    std::cout << "========================================================\n";
}

int main() {
    try {
        runTests();
    }
    catch (const std::exception& e) {
        std::cerr << "Test failed with exception: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
