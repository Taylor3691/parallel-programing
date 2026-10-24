#include "V0-preprocessing.hpp"
#include "V0-FAST.hpp"
#include "V0-BRIEF.hpp"
#include "V0-mactching.hpp"
#include "image.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// Helper: resolve relative path
static std::string resolvePath(const std::string& relPath) {
    if (fs::exists(relPath)) return relPath;
    if (fs::exists("../" + relPath)) return "../" + relPath;
    if (fs::exists("../../" + relPath)) return "../../" + relPath;
    return relPath;
}

// Bresenham line drawer on ColorImage using setPixel
static void drawLine(ColorImage& img, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b) {
    int dx = std::abs(x1 - x0);
    int dy = std::abs(y1 - y0);
    int sx = (x0 < x1) ? 1 : -1;
    int sy = (y0 < y1) ? 1 : -1;
    int err = dx - dy;

    int w = img.getWidth();
    int h = img.getHeight();

    while (true) {
        if (x0 >= 0 && x0 < w && y0 >= 0 && y0 < h) {
            img.setPixel(x0, y0, r, g, b);
        }
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 > -dy) {
            err -= dy;
            x0 += sx;
        }
        if (e2 < dx) {
            err += dx;
            y0 += sy;
        }
    }
}

// Draw a small point / circle
static void drawPoint(ColorImage& img, int cx, int cy, int radius, uint8_t r, uint8_t g, uint8_t b) {
    int w = img.getWidth();
    int h = img.getHeight();
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            if (dx * dx + dy * dy <= radius * radius) {
                int px = cx + dx;
                int py = cy + dy;
                if (px >= 0 && px < w && py >= 0 && py < h) {
                    img.setPixel(px, py, r, g, b);
                }
            }
        }
    }
}

// Create side-by-side visualization of matches
static bool saveMatchesVisualization(
    const std::string& outPath,
    const ColorImage& imgA,
    const ColorImage& imgB,
    const std::vector<DescribedKeypoint>& kpsA,
    const std::vector<DescribedKeypoint>& kpsB,
    const std::vector<Match>& matches,
    int maxMatchesToDraw = 100
) {
    int wA = imgA.getWidth(), hA = imgA.getHeight();
    int wB = imgB.getWidth(), hB = imgB.getHeight();
    int canvasW = wA + wB;
    int canvasH = std::max(hA, hB);

    ColorImage canvas(canvasW, canvasH, 0, 0, 0);

    // Copy image A
    for (int y = 0; y < hA; ++y) {
        for (int x = 0; x < wA; ++x) {
            uint8_t r, g, b;
            imgA.getPixel(x, y, r, g, b);
            canvas.setPixel(x, y, r, g, b);
        }
    }

    // Copy image B
    for (int y = 0; y < hB; ++y) {
        for (int x = 0; x < wB; ++x) {
            uint8_t r, g, b;
            imgB.getPixel(x, y, r, g, b);
            canvas.setPixel(wA + x, y, r, g, b);
        }
    }

    // Draw matches
    int drawn = 0;
    for (const auto& m : matches) {
        if (drawn >= maxMatchesToDraw) break;
        if (m.index_a >= kpsA.size() || m.index_b >= kpsB.size()) continue;

        int x1 = static_cast<int>(std::round(kpsA[m.index_a].keypoint.x));
        int y1 = static_cast<int>(std::round(kpsA[m.index_a].keypoint.y));
        int x2 = wA + static_cast<int>(std::round(kpsB[m.index_b].keypoint.x));
        int y2 = static_cast<int>(std::round(kpsB[m.index_b].keypoint.y));

        // Distinct colors for matches
        uint8_t r = static_cast<uint8_t>((drawn * 67 + 50) % 256);
        uint8_t g = static_cast<uint8_t>((drawn * 131 + 100) % 256);
        uint8_t b = static_cast<uint8_t>((drawn * 193 + 150) % 256);

        drawPoint(canvas, x1, y1, 3, 255, 0, 0); // Red on left
        drawPoint(canvas, x2, y2, 3, 0, 0, 255); // Blue on right
        drawLine(canvas, x1, y1, x2, y2, r, g, b);

        drawn++;
    }

    return canvas.save(outPath);
}

static std::string resolveImagePath(const std::string& filename) {
    std::vector<std::string> candidates = {
        "data/processed/small/standard/" + filename,
        "data/processed/small/challenging/" + filename,
        "../data/processed/small/standard/" + filename,
        "../data/processed/small/challenging/" + filename,
        "data/processed/standard/" + filename,
        "data/processed/challenging/" + filename
    };
    for (const auto& c : candidates) {
        if (fs::exists(c)) return c;
    }
    return "";
}

// Data structure representing a stereo pair for batch testing
struct StereoPair {
    std::string name;
    std::string leftFile;
    std::string rightFile;
};

int main(int argc, char** argv) {
    std::cout << "======================================================================\n";
    std::cout << "       DEMO KIEM THU STAGE 4: FEATURE MATCHING (HAMMING V0)           \n";
    std::cout << "======================================================================\n";

    // -------------------------------------------------------------
    // PHẦN 1: DEMO TRÊN 1 CẶP ẢNH TIÊU CHUẨN (site_03)
    // -------------------------------------------------------------
    std::cout << "\n[PHAN 1] DEMO FEATURE MATCHING TREN 1 CAP ANH TIEU CHUAN\n";
    std::cout << "----------------------------------------------------------------------\n";

    std::string pathA = resolvePath("data/processed/small/standard/site_03_pair_01_left_1280x720.jpg");
    std::string pathB = resolvePath("data/processed/small/standard/site_03_pair_01_right_1280x720.jpg");

    std::cout << "  - Anh Left:  " << pathA << "\n";
    std::cout << "  - Anh Right: " << pathB << "\n";

    ColorImage imgA(pathA);
    ColorImage imgB(pathB);

    if (imgA.empty() || imgB.empty()) {
        std::cerr << "[-] Khong the doc anh dau vao!\n";
        return 1;
    }

    // Step 1: Preprocessing (Stage 1)
    std::cout << "\n[1] Tien xu ly anh qua Stage 1 (Grayscale + Gaussian Blur)...\n";
    V0PreprocessingController prepController;
    Stage1Output s1OutA = prepController.V0_grayscaleThenBlur(Stage1Input(imgA));
    Stage1Output s1OutB = prepController.V0_grayscaleThenBlur(Stage1Input(imgB));
    GrayImage grayA = s1OutA.getGrayImage();
    GrayImage grayB = s1OutB.getGrayImage();

    // Step 2: FAST Keypoint Detection (Stage 2)
    std::cout << "[2] Phat hien dac trung FAST qua Stage 2...\n";
    FASTConfig fastCfg;
    fastCfg.threshold = 20;
    fastCfg.consecutive_pixels = 9;
    fastCfg.use_nms = true;
    fastCfg.max_keypoints = 1000;

    V0FASTController fastController(fastCfg);
    Stage2Output s2OutA = fastController.V0_keypoint_detection_FAST(Stage2Input(grayA, "site_03_left"));
    Stage2Output s2OutB = fastController.V0_keypoint_detection_FAST(Stage2Input(grayB, "site_03_right"));

    std::cout << "    + Keypoints Left:  " << s2OutA.getKeypointCount() << " diem\n";
    std::cout << "    + Keypoints Right: " << s2OutB.getKeypointCount() << " diem\n";

    // Step 3: BRIEF Description (Stage 3)
    std::cout << "[3] Trich xuat descriptor BRIEF-256 qua Stage 3...\n";
    BriefConfig briefCfg;
    V0BriefController briefController(briefCfg);
    Stage3Output s3OutA = briefController.V0_description_BRIEF(s2OutA);
    Stage3Output s3OutB = briefController.V0_description_BRIEF(s2OutB);

    std::cout << "    + Descriptors Left:  " << s3OutA.descriptors.size() << " vector (256-bit)\n";
    std::cout << "    + Descriptors Right: " << s3OutB.descriptors.size() << " vector (256-bit)\n";

    // Step 4: Feature Matching (Stage 4)
    std::cout << "[4] Thuc thi Feature Matching qua Stage 4 (Brute-Force Hamming)...\n";
    MatchingConfig matchCfg;
    matchCfg.max_hamming_distance = 64;
    matchCfg.ratio_threshold = 0.75f;
    matchCfg.cross_check = true;
    matchCfg.sort_by_distance = true;

    V0BruteMatchingController matchController(matchCfg);
    matchController.resetTiming();

    Stage4Input s4Input(s3OutA, s3OutB, "site_03_left", "site_03_right");
    Stage4Output s4Output = matchController.V0_match(s4Input);

    std::cout << "\n[5] KET QUA MATCHING:\n";
    std::cout << "    - So cap match hop le:    " << s4Output.getMatchCount() << " cap\n";
    std::cout << "    - So query descriptor:    " << s4Output.query_count << "\n";
    std::cout << "    - So candidate (Right):   " << s4Output.candidate_count << "\n";
    std::cout << "    - So ung vien bi loai bo: " << s4Output.rejected_count << "\n";
    float matchRatio = (s4Output.query_count > 0)
        ? (static_cast<float>(s4Output.getMatchCount()) / s4Output.query_count * 100.0f) : 0.0f;
    std::cout << "    - Ti le ghep cap thanh cong: " << std::fixed << std::setprecision(1) << matchRatio << " %\n";

    std::cout << "\n[6] BANG PHAN TICH THOI GIAN THUC THI (STAGE 4 TIMING BREAKDOWN):\n";
    std::cout << "----------------------------------------------------------------------\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  * Buoc 1: Kiem tra du lieu (Validation):        " << matchController.getValidationTime() << " ms\n";
    std::cout << "  * Buoc 2: Tinh khoang cach Hamming:             " << matchController.getHammingTime() << " ms\n";
    std::cout << "  * Buoc 3: Tim kiem lang gieng (Search):         " << matchController.getSearchTime() << " ms\n";
    std::cout << "  * Buoc 4: Loc nguong, Ratio & Cross-check:      " << matchController.getFilteringTime() << " ms\n";
    std::cout << "  --------------------------------------------------------------------\n";
    std::cout << "  => TONG THOI GIAN STAGE 4 MATCHING:             " << matchController.getTotalTime() << " ms\n";
    std::cout << "======================================================================\n";

    // Step 5: Save Results
    std::string outDir = resolvePath("output/stage4/demo_single");
    fs::create_directories(outDir);

    std::string csvPath = outDir + "/matches.csv";
    std::string jsonPath = outDir + "/matches.json";
    std::string visPath = outDir + "/matches_vis.jpg";

    s4Output.saveToCsv(csvPath);
    s4Output.saveToJson(jsonPath);
    bool visOk = saveMatchesVisualization(visPath, imgA, imgB, s3OutA.descriptors, s3OutB.descriptors, s4Output.matches);

    std::cout << "[7] LUU FILE KET QUA:\n";
    std::cout << "    - File toa do matches (CSV):       [OK] " << csvPath << "\n";
    std::cout << "    - File thong tin chi tiet (JSON):  [OK] " << jsonPath << "\n";
    std::cout << "    - Anh truc quan hoa ghep cap:      " << (visOk ? "[OK] " : "[FAIL] ") << visPath << "\n";

    // -------------------------------------------------------------
    // PHẦN 2: BATCH TEST TREN TOAN BO 8 CAP ANH DATASET
    // -------------------------------------------------------------
    std::cout << "\n======================================================================\n";
    std::cout << "             PHAN 2: BATCH TEST TREN TOAN BO 8 CAP ANH DATASET         \n";
    std::cout << "======================================================================\n";

    std::vector<StereoPair> pairs = {
        { "site_01", "site_01_pair_01_left_1280x720.jpg", "site_01_pair_01_right_1280x720.jpg" },
        { "site_02", "site_02_pair_01_left_1280x720.jpg", "site_02_pair_01_right_1280x720.jpg" },
        { "site_03", "site_03_pair_01_left_1280x720.jpg", "site_03_pair_01_right_1280x720.jpg" },
        { "site_04", "site_04_pair_01_left_1280x720.jpg", "site_04_pair_01_right_1280x720.jpg" },
        { "site_05", "site_05_pair_01_left_1280x720.jpg", "site_05_pair_01_right_1280x720.jpg" },
        { "site_06", "site_06_pair_01_left_1280x720.jpg", "site_06_pair_01_right_1280x720.jpg" },
        { "site_07", "site_07_pair_01_left_1280x720.jpg", "site_07_pair_01_right_1280x720.jpg" },
        { "site_08", "site_08_pair_01_left_1280x720.jpg", "site_08_pair_01_right_1280x720.jpg" }
    };

    std::string batchOutDir = resolvePath("output/stage4/demo_all");
    fs::create_directories(batchOutDir);

    matchController.resetTiming();
    int pairCount = 0;

    std::cout << std::left
              << std::setw(5)  << "STT"
              << std::setw(12) << "Ten Cap"
              << std::setw(12) << "Kp Left"
              << std::setw(12) << "Kp Right"
              << std::setw(12) << "Matches"
              << std::setw(14) << "Hamming (ms)"
              << std::setw(12) << "Tong (ms)"
              << "\n";
    std::cout << "--------------------------------------------------------------------------------\n";

    for (std::size_t p = 0; p < pairs.size(); ++p) {
        std::string pathL = resolveImagePath(pairs[p].leftFile);
        std::string pathR = resolveImagePath(pairs[p].rightFile);

        if (pathL.empty() || pathR.empty()) {
            continue;
        }

        ColorImage cLeft(pathL);
        ColorImage cRight(pathR);

        Stage1Output s1L = prepController.V0_grayscaleThenBlur(Stage1Input(cLeft));
        Stage1Output s1R = prepController.V0_grayscaleThenBlur(Stage1Input(cRight));
        GrayImage gL = s1L.getGrayImage();
        GrayImage gR = s1R.getGrayImage();

        Stage2Output s2L = fastController.V0_keypoint_detection_FAST(Stage2Input(gL, pairs[p].name + "_L"));
        Stage2Output s2R = fastController.V0_keypoint_detection_FAST(Stage2Input(gR, pairs[p].name + "_R"));

        Stage3Output s3L = briefController.V0_description_BRIEF(s2L);
        Stage3Output s3R = briefController.V0_description_BRIEF(s2R);

        Stage4Input s4In(s3L, s3R, pairs[p].name + "_L", pairs[p].name + "_R");
        Stage4Output s4Out = matchController.V0_match(s4In);

        pairCount++;

        std::cout << std::left
                  << std::setw(5)  << (p + 1)
                  << std::setw(12) << pairs[p].name
                  << std::setw(12) << s3L.descriptors.size()
                  << std::setw(12) << s3R.descriptors.size()
                  << std::setw(12) << s4Out.getMatchCount()
                  << std::setw(14) << std::fixed << std::setprecision(2) << s4Out.timing.hamming_ms
                  << std::setw(12) << std::fixed << std::setprecision(2) << s4Out.timing.total_ms
                  << "\n";

        // Save visualization for each pair
        std::string pVisPath = batchOutDir + "/" + pairs[p].name + "_matches.jpg";
        saveMatchesVisualization(pVisPath, cLeft, cRight, s3L.descriptors, s3R.descriptors, s4Out.matches);
    }

    std::cout << "================================================================================\n";
    std::cout << "                 BANG TONG KET MATCHING TOAN BO DATASET                         \n";
    std::cout << "================================================================================\n";
    std::cout << "  * So cap anh xu ly thanh cong:   " << pairCount << " / " << pairs.size() << " cap\n";
    std::cout << "  * Tong thoi gian tinh Hamming:   " << matchController.getHammingTime() << " ms\n";
    std::cout << "  * Tong thoi gian Stage 4:        " << matchController.getTotalTime() << " ms\n";
    double avgTime = (pairCount > 0) ? (matchController.getTotalTime() / pairCount) : 0.0;
    std::cout << "  * Thoi gian trung binh moi cap:  " << std::fixed << std::setprecision(2) << avgTime << " ms/cap\n";
    double fps = (avgTime > 0.0) ? (1000.0 / avgTime) : 0.0;
    std::cout << "  * Toc do xu ly trung binh (FPS): " << std::fixed << std::setprecision(1) << fps << " FPS\n";
    std::cout << "================================================================================\n";

    return 0;
}
