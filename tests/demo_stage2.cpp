#include "V0-FAST.hpp"
#include "V0-preprocessing.hpp"

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// Helper tim file
static std::string resolvePath(const std::string& relPath) {
    if (std::filesystem::exists(relPath)) return relPath;
    if (std::filesystem::exists("../" + relPath)) return "../" + relPath;
    if (std::filesystem::exists("../../" + relPath)) return "../../" + relPath;
    return relPath;
}

int main(int argc, char* argv[]) {
    std::cout << "======================================================================\n";
    std::cout << "       DEMO KIEM THU STAGE 2: KEYPOINT DETECTION (FAST - V0)          \n";
    std::cout << "======================================================================\n";

    std::string testImageRel = "data/processed/small/standard/site_03_pair_01_left_1280x720.jpg";
    if (argc > 1) {
        testImageRel = argv[1];
    }
    std::string testImagePath = resolvePath(testImageRel);

    // Bước 1: Nạp ảnh màu và tiền xử lý qua Stage 1 (Grayscale + Gaussian Blur)
    std::cout << "[1] Doc va tien xu ly anh dau vao qua Stage 1...\n";
    Stage1Input s1Input(testImagePath, "stage2_demo_img");
    if (s1Input.getImage().empty()) {
        std::cerr << "[ERROR] Khong the doc anh tai: " << testImagePath << "\n";
        return 1;
    }

    V0PreprocessingController stage1Controller;
    Stage1Output s1Output = stage1Controller.V0_grayscaleThenBlur(s1Input);
    std::cout << "    - Kich thuoc anh: " << s1Output.getGrayImage().getWidth() 
              << " x " << s1Output.getGrayImage().getHeight() << "\n";

    // Bước 2: Nạp kết quả Stage 1 vào Stage2Input
    std::cout << "\n[2] Nap du lieu vao Stage2Input...\n";
    Stage2Input s2Input(s1Output);
    std::cout << "    - " << s2Input.printInfo() << "\n";

    // Bước 3: Khoi tao V0FASTController va chay thuat toan
    std::cout << "\n[3] Khoi tao V0FASTController va thuc thi V0_keypoint_detection_FAST...\n";
    FASTConfig config;
    config.threshold = 20;
    config.consecutive_pixels = 9; // FAST-9
    config.use_nms = true;
    config.nms_radius = 3;
    config.max_keypoints = 1000;

    V0FASTController fastController(config);
    fastController.resetTiming();

    Stage2Output s2Output = fastController.V0_keypoint_detection_FAST(s2Input);

    // Bước 4: In ket qua va phan tich thoi gian chi tiet
    std::cout << "\n[4] KET QUA PHAT HIEN KEYPOINT:\n";
    std::cout << "    - So luong keypoints phat hien: " << s2Output.getKeypointCount() << " diem\n";
    std::cout << "    - " << s2Output.printInfo() << "\n";

    std::cout << "\n[5] BANG PHAN TICH THOI GIAN THUC THI (TIMING BREAKDOWN):\n";
    std::cout << "----------------------------------------------------------------------\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  * Buoc 1: Loc ung vien nhanh (4 diem cuc):      " 
              << fastController.getCandidateFilterTime() << " ms\n";
    std::cout << "  * Buoc 2: Kiem tra duong tron 16 diem:          " 
              << fastController.getCircleTestTime() << " ms\n";
    std::cout << "  * Buoc 3: Tinh diem phan hoi (FAST score):      " 
              << fastController.getScoreCalculationTime() << " ms\n";
    std::cout << "  * Buoc 4: Khu cuc dai dia phuong (NMS):         " 
              << fastController.getNmsTime() << " ms\n";
    std::cout << "  * Buoc 5: Loc Top-K keypoint (" << config.max_keypoints << "):               " 
              << fastController.getTopKSelectionTime() << " ms\n";
    std::cout << "  --------------------------------------------------------------------\n";
    std::cout << "  => TONG THOI GIAN THUAT TOAN FAST:              " 
              << fastController.getAlgorithmTime() << " ms\n";
    std::cout << "  => TONG THOI GIAN TOAN BO STAGE 2:              " 
              << fastController.getStageTotalTime() << " ms\n";
    std::cout << "======================================================================\n";

    // Bước 5: Luu ket qua visualization va text
    std::string outDir = resolvePath("output/stage2/demo");
    std::filesystem::create_directories(outDir);

    std::string visPath = outDir + "/fast_keypoints_vis.jpg";
    std::string txtPath = outDir + "/fast_keypoints.csv";

    bool s1 = s2Output.saveVisualization(visPath);
    bool s2 = s2Output.saveKeypointsToText(txtPath);

    std::cout << "[6] LUU FILE KET QUA:\n";
    std::cout << "    - Anh visualization (ve keypoint do): " << (s1 ? "[OK] " : "[FAIL] ") << visPath << "\n";
    std::cout << "    - File toa do keypoints (CSV):         " << (s2 ? "[OK] " : "[FAIL] ") << txtPath << "\n";
    std::cout << "======================================================================\n";

    return 0;
}

