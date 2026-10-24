#include "V0-homography.hpp"
#include "V0-homography-config.hpp"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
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
// Test 1: Identity Homography Mapping
// -----------------------------------------------------------------------------
bool test_homography_identity() {
    HomographyMatrix H; // Default is identity
    Point2D p{ 45.5f, 82.3f };
    Point2D p_prime = H.project(p);

    TEST_ASSERT(std::abs(p_prime.x - p.x) < 1e-5f, "Identity project x mismatch");
    TEST_ASSERT(std::abs(p_prime.y - p.y) < 1e-5f, "Identity project y mismatch");
    return true;
}

// -----------------------------------------------------------------------------
// Test 2: 4-Point DLT on Pure Translation
// -----------------------------------------------------------------------------
bool test_dlt_pure_translation() {
    float dx = 25.0f;
    float dy = -15.0f;

    std::vector<PointCorrespondence> corrs = {
        { { 10.0f + dx, 10.0f + dy }, { 10.0f, 10.0f } },
        { { 100.0f + dx, 20.0f + dy }, { 100.0f, 20.0f } },
        { { 90.0f + dx, 80.0f + dy }, { 90.0f, 80.0f } },
        { { 15.0f + dx, 75.0f + dy }, { 15.0f, 75.0f } }
    };

    std::array<int, 4> indices = { 0, 1, 2, 3 };
    HomographyMatrix H;
    TEST_ASSERT(V0__homography_solve_4pt_dlt(corrs, indices, H), "Failed to solve DLT for pure translation");

    for (int i = 0; i < 4; ++i) {
        double err = V0__homography_compute_error(H, corrs[i]);
        TEST_ASSERT(err < 1e-4, "Translation reprojection error too high");
    }

    // Verify matrix values
    TEST_ASSERT(std::abs(H.at(0, 0) - 1.0) < 1e-4, "H(0,0) should be 1");
    TEST_ASSERT(std::abs(H.at(0, 2) - dx) < 1e-3, "H(0,2) translation x mismatch");
    TEST_ASSERT(std::abs(H.at(1, 2) - dy) < 1e-3, "H(1,2) translation y mismatch");
    return true;
}

// -----------------------------------------------------------------------------
// Test 3: 4-Point DLT on Affine Scaling and Rotation
// -----------------------------------------------------------------------------
bool test_dlt_affine_scale_rotation() {
    double angle = 0.5235987756; // 30 degrees in radians
    double scale = 1.25;
    double c = std::cos(angle) * scale;
    double s = std::sin(angle) * scale;
    double tx = 40.0;
    double ty = 30.0;

    std::vector<Point2D> pts_b = {
        { 20.0f, 30.0f },
        { 120.0f, 40.0f },
        { 110.0f, 150.0f },
        { 30.0f, 140.0f }
    };

    std::vector<PointCorrespondence> corrs;
    for (const auto& pb : pts_b) {
        float ua = static_cast<float>(c * pb.x - s * pb.y + tx);
        float va = static_cast<float>(s * pb.x + c * pb.y + ty);
        corrs.push_back({ { ua, va }, pb });
    }

    std::array<int, 4> indices = { 0, 1, 2, 3 };
    HomographyMatrix H;
    TEST_ASSERT(V0__homography_solve_4pt_dlt(corrs, indices, H), "Failed to solve DLT for affine");

    for (int i = 0; i < 4; ++i) {
        double err = V0__homography_compute_error(H, corrs[i]);
        TEST_ASSERT(err < 1e-3, "Affine reprojection error too high");
    }
    return true;
}

// -----------------------------------------------------------------------------
// Test 4: 4-Point DLT on General Perspective (Projective) Warp
// -----------------------------------------------------------------------------
bool test_dlt_projective_warp() {
    // Known ground truth projective matrix H_gt
    HomographyMatrix H_gt;
    H_gt.data = {
        1.15,  0.12,  35.0,
       -0.08,  1.05, -20.0,
        0.0003, 0.0002, 1.0
    };

    std::vector<Point2D> pts_b = {
        { 50.0f, 60.0f },
        { 350.0f, 70.0f },
        { 320.0f, 280.0f },
        { 60.0f, 270.0f }
    };

    std::vector<PointCorrespondence> corrs;
    for (const auto& pb : pts_b) {
        Point2D pa = H_gt.project(pb);
        corrs.push_back({ pa, pb });
    }

    std::array<int, 4> indices = { 0, 1, 2, 3 };
    HomographyMatrix H_est;
    TEST_ASSERT(V0__homography_solve_4pt_dlt(corrs, indices, H_est), "Failed to solve DLT for projective warp");

    for (int i = 0; i < 4; ++i) {
        double err = V0__homography_compute_error(H_est, corrs[i]);
        TEST_ASSERT(err < 1e-3, "Projective reprojection error too high");
    }

    // Verify matrix values match ground truth
    for (int i = 0; i < 9; ++i) {
        TEST_ASSERT(std::abs(H_est.data[i] - H_gt.data[i]) < 1e-3, "H_est matrix element mismatch");
    }
    return true;
}

// -----------------------------------------------------------------------------
// Test 5: Collinear Point Degeneracy Detection
// -----------------------------------------------------------------------------
bool test_collinear_point_detection() {
    Point2D p1{ 10.0f, 10.0f };
    Point2D p2{ 20.0f, 20.0f };
    Point2D p3{ 30.0f, 30.0f }; // Exactly on line y = x
    Point2D p4{ 10.0f, 50.0f };

    TEST_ASSERT(V0__homography_check_collinear(p1, p2, p3), "Failed to detect collinear triplet");
    TEST_ASSERT(!V0__homography_check_collinear(p1, p2, p4), "False positive collinear detection");

    std::vector<PointCorrespondence> corrs = {
        { p1, p1 },
        { p2, p2 },
        { p3, p3 },
        { p4, p4 }
    };
    std::array<int, 4> indices = { 0, 1, 2, 3 };
    TEST_ASSERT(V0__homography_check_subset_collinear(corrs, indices), "Failed to detect subset collinearity");

    return true;
}

// -----------------------------------------------------------------------------
// Test 6: RANSAC on Clean Data (100% Inliers)
// -----------------------------------------------------------------------------
bool test_ransac_clean_data() {
    HomographyMatrix H_gt;
    H_gt.data = {
        1.05, -0.05, 20.0,
        0.04,  0.98, 15.0,
        0.0001, 0.0001, 1.0
    };

    Stage5Input input;
    for (int x = 50; x <= 300; x += 50) {
        for (int y = 50; y <= 300; y += 50) {
            Point2D pb{ static_cast<float>(x), static_cast<float>(y) };
            Point2D pa = H_gt.project(pb);
            input.correspondences.push_back({ pa, pb });
        }
    }

    HomographyConfig cfg;
    cfg.max_iterations = 200;
    cfg.inlier_threshold = 2.0;

    Stage5Output out = V0__homography_RANSAC(input, cfg);

    TEST_ASSERT(out.inlier_count == static_cast<int>(input.correspondences.size()),
                "All clean correspondences must be inliers");
    TEST_ASSERT(out.avg_inlier_error < 1e-3, "Clean data average inlier error must be near 0");

    for (int i = 0; i < 9; ++i) {
        TEST_ASSERT(std::abs(out.homography.data[i] - H_gt.data[i]) < 1e-3, "Recovered H mismatch");
    }
    return true;
}

// -----------------------------------------------------------------------------
// Test 7: RANSAC on Heavy Outlier Data (50% Outliers)
// -----------------------------------------------------------------------------
bool test_ransac_heavy_outliers() {
    HomographyMatrix H_gt;
    H_gt.data = {
        1.1,  0.05, 30.0,
       -0.03, 1.05, -25.0,
        0.0002, -0.0001, 1.0
    };

    Stage5Input input;
    const int num_inliers = 30;
    const int num_outliers = 30;

    // 30 true inliers
    for (int i = 0; i < num_inliers; ++i) {
        float x = 50.0f + (i % 6) * 45.0f;
        float y = 50.0f + (i / 6) * 45.0f;
        Point2D pb{ x, y };
        Point2D pa = H_gt.project(pb);
        input.correspondences.push_back({ pa, pb });
    }

    // 30 wild outliers
    for (int i = 0; i < num_outliers; ++i) {
        Point2D pb{ 100.0f + i * 5.0f, 100.0f + i * 4.0f };
        Point2D pa{ 500.0f - i * 8.0f, 20.0f + i * 12.0f }; // Random mismatch
        input.correspondences.push_back({ pa, pb });
    }

    HomographyConfig cfg;
    cfg.max_iterations = 1000;
    cfg.inlier_threshold = 2.5;
    cfg.seed = 42;

    Stage5Output out = V0__homography_RANSAC(input, cfg);

    TEST_ASSERT(out.inlier_count >= num_inliers, "RANSAC must recover all true inliers");
    TEST_ASSERT(out.avg_inlier_error < 1.0, "Average inlier error must be small");

    // Check that none of the outlier indices (30 to 59) are classified as inliers
    int false_inliers = 0;
    for (int idx : out.inlier_indices) {
        if (idx >= num_inliers) false_inliers++;
    }
    TEST_ASSERT(false_inliers == 0, "No outliers should be classified as inliers");

    return true;
}

// -----------------------------------------------------------------------------
// Test 8: Determinism Across Runs
// -----------------------------------------------------------------------------
bool test_determinism_across_runs() {
    Stage5Input input;
    for (int i = 0; i < 20; ++i) {
        input.correspondences.push_back({
            { 10.0f + i * 5.0f, 20.0f + i * 4.0f },
            { 10.0f + i * 5.0f + 15.0f, 20.0f + i * 4.0f - 10.0f }
        });
    }

    HomographyConfig cfg;
    cfg.seed = 0x12345678u;
    cfg.max_iterations = 200;

    Stage5Output out1 = V0__homography_RANSAC(input, cfg);
    Stage5Output out2 = V0__homography_RANSAC(input, cfg);

    TEST_ASSERT(out1.inlier_count == out2.inlier_count, "Determinism inlier count mismatch");
    TEST_ASSERT(out1.inlier_indices == out2.inlier_indices, "Determinism inlier indices mismatch");
    for (int i = 0; i < 9; ++i) {
        TEST_ASSERT(out1.homography.data[i] == out2.homography.data[i], "Determinism H matrix mismatch");
    }
    return true;
}

// -----------------------------------------------------------------------------
// Test 9: Polymorphic Service Execution
// -----------------------------------------------------------------------------
bool test_polymorphic_service_controller() {
    HomographyConfig cfg;
    V0HomographyController controller(cfg);

    TEST_ASSERT(controller.getName() == "V0HomographyController", "Controller name mismatch");

    Stage5Input input;
    for (int i = 0; i < 8; ++i) {
        float x = static_cast<float>(50 + (i % 4) * 50);
        float y = static_cast<float>(50 + (i / 4) * 60);
        input.correspondences.push_back({ { x, y }, { x, y } });
    }

    const Service* svc = &controller;
    Output* raw_out = svc->execute(&input);

    TEST_ASSERT(raw_out != nullptr, "Service execute returned null");
    auto* s5_out = dynamic_cast<Stage5Output*>(raw_out);
    TEST_ASSERT(s5_out != nullptr, "Output must be castable to Stage5Output");
    TEST_ASSERT(s5_out->inlier_count == 8, "Expected 8 inliers");
    TEST_ASSERT(svc->getExecutionTime() >= 0.0, "Service execution time must be non-negative");

    delete raw_out;
    return true;
}

// -----------------------------------------------------------------------------
// Test 10: Object Interface (clone, clear, printInfo, getType)
// -----------------------------------------------------------------------------
bool test_object_contracts() {
    Stage5Input input;
    input.image_id_a = "img_left";
    input.image_id_b = "img_right";
    input.correspondences.push_back({ { 10.0f, 10.0f }, { 15.0f, 15.0f } });

    TEST_ASSERT(input.getType() == "Stage5Input", "Input getType mismatch");
    TEST_ASSERT(!input.printInfo().empty(), "Input printInfo empty");

    Object* cloned_in = input.clone();
    auto* s5_clone = dynamic_cast<Stage5Input*>(cloned_in);
    TEST_ASSERT(s5_clone != nullptr, "Clone failed");
    TEST_ASSERT(s5_clone->correspondences.size() == 1, "Cloned correspondences size mismatch");

    s5_clone->clear();
    TEST_ASSERT(s5_clone->correspondences.empty(), "Cleared input must be empty");
    delete cloned_in;

    Stage5Output out;
    out.inlier_count = 15;
    out.total_matches = 20;
    TEST_ASSERT(out.getType() == "Stage5Output", "Output getType mismatch");
    TEST_ASSERT(!out.printInfo().empty(), "Output printInfo empty");

    Object* cloned_out = out.clone();
    auto* s5_out_clone = dynamic_cast<Stage5Output*>(cloned_out);
    TEST_ASSERT(s5_out_clone != nullptr, "Clone failed");
    TEST_ASSERT(s5_out_clone->inlier_count == 15, "Cloned inlier count mismatch");

    s5_out_clone->clear();
    TEST_ASSERT(s5_out_clone->inlier_count == 0, "Cleared output must reset inliers");
    delete cloned_out;

    return true;
}

// -----------------------------------------------------------------------------
// Test 11: Config Serialization and Deserialization
// -----------------------------------------------------------------------------
bool test_config_io() {
    std::string tmp_path = "build/tmp_test_stage5_config.ini";
    HomographyConfig original;
    original.max_iterations = 750;
    original.inlier_threshold = 2.5;
    original.seed = 9999;

    TEST_ASSERT(save_homography_config(tmp_path, original), "Failed to save config");

    HomographyConfig loaded = load_homography_config(tmp_path);
    TEST_ASSERT(loaded.max_iterations == original.max_iterations, "Loaded iterations mismatch");
    TEST_ASSERT(std::abs(loaded.inlier_threshold - original.inlier_threshold) < 1e-4, "Loaded threshold mismatch");
    TEST_ASSERT(loaded.seed == original.seed, "Loaded seed mismatch");

    fs::remove(tmp_path);
    return true;
}

// -----------------------------------------------------------------------------
// Test 12: Output Serialization (JSON & CSV)
// -----------------------------------------------------------------------------
bool test_output_serialization() {
    Stage5Output out;
    out.total_matches = 100;
    out.inlier_count = 80;
    out.inlier_ratio = 0.8;
    out.avg_inlier_error = 0.65;
    out.iterations_used = 500;
    out.inlier_indices = { 0, 1, 2, 3, 4 };
    out.timing.total_ms = 4.25;

    std::string json_path = "build/test_stage5.json";
    std::string csv_path = "build/test_stage5.csv";

    TEST_ASSERT(out.saveToJson(json_path), "Failed to save JSON");
    TEST_ASSERT(out.saveToCsv(csv_path), "Failed to save CSV");

    TEST_ASSERT(fs::exists(json_path) && fs::file_size(json_path) > 0, "Invalid JSON file");
    TEST_ASSERT(fs::exists(csv_path) && fs::file_size(csv_path) > 0, "Invalid CSV file");

    fs::remove(json_path);
    fs::remove(csv_path);
    return true;
}

// -----------------------------------------------------------------------------
// Test 13: Generate Worked Example Artifacts for Report
// -----------------------------------------------------------------------------
bool test_generate_worked_example() {
    fs::create_directories("output");

    // Ground truth homography: rotation ~ 10 deg, scale 1.05, translation (40, -25)
    HomographyMatrix H_gt;
    H_gt.data = {
        1.034, -0.182,  40.0,
        0.182,  1.034, -25.0,
        0.00015, -0.00008, 1.0
    };

    Stage5Input input;
    input.image_id_a = "worked_example_viewA";
    input.image_id_b = "worked_example_viewB";
    input.width_a = 640;
    input.height_a = 480;
    input.width_b = 640;
    input.height_b = 480;

    const int N_inliers = 36;
    const int N_outliers = 24;

    // Generate inliers with slight Gaussian-like noise (0.3 px)
    for (int i = 0; i < N_inliers; ++i) {
        float x = 60.0f + (i % 6) * 85.0f;
        float y = 60.0f + (i / 6) * 60.0f;
        Point2D pb{ x, y };
        Point2D pa_exact = H_gt.project(pb);
        float noise_x = ((i % 3) - 1) * 0.25f;
        float noise_y = (((i * 2) % 3) - 1) * 0.25f;
        Point2D pa{ pa_exact.x + noise_x, pa_exact.y + noise_y };
        input.correspondences.push_back({ pa, pb });
    }

    // Generate 24 random outliers (false matches)
    for (int i = 0; i < N_outliers; ++i) {
        float x_b = 80.0f + (i * 23) % 450;
        float y_b = 70.0f + (i * 37) % 350;
        float x_a = 50.0f + (i * 47) % 480;
        float y_a = 50.0f + (i * 19) % 380;
        input.correspondences.push_back({ { x_a, y_a }, { x_b, y_b } });
    }

    HomographyConfig cfg;
    cfg.max_iterations = 1000;
    cfg.inlier_threshold = 3.0;
    cfg.seed = 42;

    // Warmup so that reported timing reflects steady-state execution
    for (int w = 0; w < 5; ++w) {
        V0__homography_RANSAC(input, cfg);
    }
    Stage5Output output = V0__homography_RANSAC(input, cfg);

    TEST_ASSERT(output.inlier_count == N_inliers, "Worked example must classify exactly 36 inliers");
    TEST_ASSERT(output.saveToJson("output/stage5_example.json"), "Failed to save worked example JSON");

    // Export all correspondences with ground truth labels and classification result
    std::ofstream mf("output/stage5_matches.csv");
    mf << "match_idx,pt_b_x,pt_b_y,pt_a_x,pt_a_y,is_true_inlier,is_classified_inlier,error\n";
    for (std::size_t i = 0; i < input.correspondences.size(); ++i) {
        const auto& c = input.correspondences[i];
        bool true_inlier = (i < static_cast<std::size_t>(N_inliers));
        bool classified = (std::find(output.inlier_indices.begin(), output.inlier_indices.end(), static_cast<int>(i)) != output.inlier_indices.end());
        double err = V0__homography_compute_error(output.homography, c);
        mf << i << "," << c.pt_b.x << "," << c.pt_b.y << ","
           << c.pt_a.x << "," << c.pt_a.y << ","
           << (true_inlier ? 1 : 0) << ","
           << (classified ? 1 : 0) << ","
           << err << "\n";
    }

    std::cout << "\n  -> Generated worked example artifacts in output/" << std::endl;
    return true;
}

// -----------------------------------------------------------------------------
// Test 14: Hartley Coordinate Normalization Matrix Verification
// -----------------------------------------------------------------------------
bool test_coordinate_normalization_matrix() {
    std::array<Point2D, 4> pts = {{
        { 100.0f, 200.0f },
        { 3500.0f, 250.0f },
        { 3400.0f, 2000.0f },
        { 150.0f, 1900.0f }
    }};

    HomographyMatrix T, inv_T;
    TEST_ASSERT(V0__homography_compute_normalization_matrix(pts, T, inv_T), "Failed to compute normalization matrix");

    // Transform points using T
    double sum_x = 0.0;
    double sum_y = 0.0;
    std::array<Point2D, 4> norm_pts;
    for (int i = 0; i < 4; ++i) {
        norm_pts[i] = T.project(pts[i]);
        sum_x += norm_pts[i].x;
        sum_y += norm_pts[i].y;
    }

    // Centroid must be (0, 0)
    TEST_ASSERT(std::abs(sum_x * 0.25) < 1e-4, "Normalized centroid x must be 0");
    TEST_ASSERT(std::abs(sum_y * 0.25) < 1e-4, "Normalized centroid y must be 0");

    // Average distance must be sqrt(2)
    double dist_sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        dist_sum += std::sqrt(norm_pts[i].x * norm_pts[i].x + norm_pts[i].y * norm_pts[i].y);
    }
    double avg_dist = dist_sum * 0.25;
    TEST_ASSERT(std::abs(avg_dist - std::sqrt(2.0)) < 1e-4, "Normalized avg distance must be sqrt(2)");

    // T * inv_T must be Identity
    HomographyMatrix eye = inv_T * T;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double expected = (r == c) ? 1.0 : 0.0;
            TEST_ASSERT(std::abs(eye.at(r, c) - expected) < 1e-6, "inv_T * T must equal Identity");
        }
    }

    return true;
}

// -----------------------------------------------------------------------------
// Test 15: 4-Point Normalized DLT Numerical Stability on Large (4K) Coordinates
// -----------------------------------------------------------------------------
bool test_dlt_large_coordinates_4k_stability() {
    // 4K coordinate domain: coordinates > 2000 px, spanning up to 3840x2160
    HomographyMatrix H_gt;
    H_gt.data = {
        1.05, -0.05, 120.0,
        0.05,  1.02, -80.0,
        0.00003, -0.00001, 1.0
    };

    std::vector<Point2D> pts_b = {
        { 200.0f,  300.0f },
        { 3600.0f, 400.0f },
        { 3500.0f, 2100.0f },
        { 250.0f,  2000.0f }
    };

    std::vector<PointCorrespondence> corrs;
    for (const auto& pb : pts_b) {
        Point2D pa = H_gt.project(pb);
        corrs.push_back({ pa, pb });
    }

    std::array<int, 4> indices = { 0, 1, 2, 3 };
    HomographyMatrix H_est;
    TEST_ASSERT(V0__homography_solve_4pt_dlt(corrs, indices, H_est), "Normalized DLT failed on 4K coordinates");

    // Reprojection error must be < 10^-3 px across all 4 points
    for (int i = 0; i < 4; ++i) {
        double err = V0__homography_compute_error(H_est, corrs[i]);
        TEST_ASSERT(err < 1e-3, "4K reprojection error must be < 10^-3 px");
    }

    // Verify parameter recovery against ground truth
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double diff = std::abs(H_est.at(r, c) - H_gt.at(r, c));
            TEST_ASSERT(diff < 1e-2, "4K estimated H parameter deviation too high");
        }
    }

    return true;
}

// -----------------------------------------------------------------------------
// Main Test Suite Runner
// -----------------------------------------------------------------------------
int main() {
    std::cout << "======================================================" << std::endl;
    std::cout << "     Running Stage 5 (RANSAC Homography V0) Tests     " << std::endl;
    std::cout << "======================================================" << std::endl;

    RUN_TEST(test_homography_identity);
    RUN_TEST(test_dlt_pure_translation);
    RUN_TEST(test_dlt_affine_scale_rotation);
    RUN_TEST(test_dlt_projective_warp);
    RUN_TEST(test_collinear_point_detection);
    RUN_TEST(test_ransac_clean_data);
    RUN_TEST(test_ransac_heavy_outliers);
    RUN_TEST(test_determinism_across_runs);
    RUN_TEST(test_polymorphic_service_controller);
    RUN_TEST(test_object_contracts);
    RUN_TEST(test_config_io);
    RUN_TEST(test_output_serialization);
    RUN_TEST(test_generate_worked_example);
    RUN_TEST(test_coordinate_normalization_matrix);
    RUN_TEST(test_dlt_large_coordinates_4k_stability);

    std::cout << "======================================================" << std::endl;
    std::cout << "Summary: " << g_tests_passed << "/" << g_tests_run << " tests passed." << std::endl;
    std::cout << "======================================================" << std::endl;

    return (g_tests_passed == g_tests_run) ? 0 : 1;
}
