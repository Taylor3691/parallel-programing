#include "V0-preprocessing.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// Helper tim kiem file thich ung khi chay o thu muc goc hoac tu notebooks/
static std::string resolvePath(const std::string& relPath) {
    if (std::filesystem::exists(relPath)) return relPath;
    if (std::filesystem::exists("../" + relPath)) return "../" + relPath;
    if (std::filesystem::exists("../../" + relPath)) return "../../" + relPath;
    return relPath;
}

// Helper quet tat ca cac file anh trong mot thu muc (de quy)
static std::vector<std::string> findImagesInDirectory(const std::string& dirPath) {
    std::vector<std::string> images;
    if (!std::filesystem::exists(dirPath)) return images;

    for (const auto& entry : std::filesystem::recursive_directory_iterator(dirPath)) {
        if (entry.is_regular_file()) {
            std::string ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
                images.push_back(entry.path().string());
            }
        }
    }
    std::sort(images.begin(), images.end());
    return images;
}

// =========================================================================
// PHAN 1: DEMO TREN 1 ANH (SINGLE IMAGE DEMO)
// =========================================================================
void runSingleImageDemo(const std::string& rawImagePath, const std::string& outputDir) {
    std::cout << "\n======================================================================\n";
    std::cout << "             PHAN 1: DEMO TIEN XU LY TREN 1 ANH (STAGE 1 - V0)        \n";
    std::cout << "======================================================================\n";

    std::string imagePath = resolvePath(rawImagePath);
    if (!std::filesystem::exists(imagePath)) {
        std::cerr << "[ERROR] Khong tim thay file anh tai: " << rawImagePath 
                  << " (da thu resolve thanh: " << imagePath << ")\n";
        return;
    }

    std::cout << "[1] Doc anh dau vao: " << imagePath << "\n";
    Stage1Input input(imagePath, "single_demo_image");

    if (input.getImage().empty()) {
        std::cerr << "[ERROR] Doc anh that bai hoac anh rong!\n";
        return;
    }

    int width = input.getImage().getWidth();
    int height = input.getImage().getHeight();
    int channels = input.getImage().getChannels();
    std::cout << "    - Kich thuoc: " << width << " x " << height << "\n";
    std::cout << "    - So kenh mau: " << channels << "\n";
    std::cout << "    - Tong so pixel: " << (width * height) << "\n";
    std::cout << "----------------------------------------------------------------------\n";

    V0PreprocessingController controller;

    // --- 1. Test ham V0_grayscale ---
    std::cout << "[2] Chay ham V0_grayscale...\n";
    controller.resetTiming();
    Stage1Output grayOnlyOutput = controller.V0_grayscale(input);
    double t_gray_only = controller.getGrayscaleTime();
    std::cout << "    + Hoan thanh! Kich thuoc anh xam: " 
              << grayOnlyOutput.getGrayImage().getWidth() << "x"
              << grayOnlyOutput.getGrayImage().getHeight() << "\n";
    std::cout << "    + Thoi gian chuyen doi xam: " << std::fixed << std::setprecision(3) 
              << t_gray_only << " ms\n";

    // --- 2. Test ham V0_blur tren anh xam ---
    std::cout << "\n[3] Chay ham V0_blur tren anh xam vua tao...\n";
    controller.resetTiming();
    Stage1Output blurOnlyOutput = controller.V0_blur(grayOnlyOutput);
    double t_blur_only = controller.getBlurTime();
    std::cout << "    + Hoan thanh! Kich thuoc anh lam mo: " 
              << blurOnlyOutput.getGrayImage().getWidth() << "x"
              << blurOnlyOutput.getGrayImage().getHeight() << "\n";
    std::cout << "    + Thoi gian lam mo anh xam (Gaussian 5x5): " << std::fixed << std::setprecision(3) 
              << t_blur_only << " ms\n";

    // --- 3. Test ham ket hop V0_grayscaleThenBlur (Quy trinh chuan) ---
    std::cout << "\n[4] Chay ham quy trinh chuan V0_grayscaleThenBlur (Gray -> Blur)...\n";
    controller.resetTiming();
    Stage1Output pipelineOut1 = controller.V0_grayscaleThenBlur(input);
    double t_pipe1_gray = controller.getGrayscaleTime();
    double t_pipe1_blur = controller.getBlurTime();
    double t_pipe1_total = controller.getTotalTime();
    std::cout << "    + Thoi gian Grayscale: " << t_pipe1_gray << " ms\n";
    std::cout << "    + Thoi gian Blur:      " << t_pipe1_blur << " ms\n";
    std::cout << "    + Tong thoi gian chay: " << t_pipe1_total << " ms\n";

    // --- 4. Test ham ket hop V0_blurThenGrayscale (Quy trinh nguoc de doi chieu) ---
    std::cout << "\n[5] Chay ham quy trinh doi chieu V0_blurThenGrayscale (Blur 3 kenh mau -> Gray)...\n";
    controller.resetTiming();
    Stage1Output pipelineOut2 = controller.V0_blurThenGrayscale(input);
    double t_pipe2_blur = controller.getBlurTime();
    double t_pipe2_gray = controller.getGrayscaleTime();
    double t_pipe2_total = controller.getTotalTime();
    std::cout << "    + Thoi gian Blur 3 kenh mau: " << t_pipe2_blur << " ms\n";
    std::cout << "    + Thoi gian Grayscale:       " << t_pipe2_gray << " ms\n";
    std::cout << "    + Tong thoi gian chay:       " << t_pipe2_total << " ms\n";

    std::cout << "----------------------------------------------------------------------\n";
    std::cout << "[NHAN XET TOC DO]:\n";
    std::cout << "  - Quy trinh V0_grayscaleThenBlur nhanh hon V0_blurThenGrayscale "
              << std::fixed << std::setprecision(2) << (t_pipe2_total / (t_pipe1_total > 0.0 ? t_pipe1_total : 1.0))
              << " lan!\n";
    std::cout << "  - Giai thich: Loc Gaussian tren 1 kenh xam chi can tinh 1 lan convolution,\n"
              << "    trong khi loc tren anh mau phai tinh convolution tren ca 3 kenh R, G, B.\n";

    // --- 5. Luu anh ket qua ---
    std::string outDirResolved = resolvePath(outputDir);
    std::filesystem::create_directories(outDirResolved);

    std::string graySavePath = outDirResolved + "/single_demo_gray.jpg";
    std::string blurSavePath = outDirResolved + "/single_demo_blur.jpg";

    bool s1 = grayOnlyOutput.save(graySavePath);
    bool s2 = pipelineOut1.save(blurSavePath);

    std::cout << "\n[6] Luu anh ket qua:\n";
    std::cout << "    + Anh xam: " << (s1 ? "[OK] " : "[FAIL] ") << graySavePath << "\n";
    std::cout << "    + Anh lam mo: " << (s2 ? "[OK] " : "[FAIL] ") << blurSavePath << "\n";
    std::cout << "======================================================================\n";
}

// =========================================================================
// PHAN 2: DEMO TREN TOAN BO ANH (ALL IMAGES DEMO)
// =========================================================================
void runAllImagesDemo(const std::string& rawDatasetDir, const std::string& outputDir) {
    std::cout << "\n======================================================================\n";
    std::cout << "             PHAN 2: DEMO TIEN XU LY TOAN BO ANH (BATCH TEST)         \n";
    std::cout << "======================================================================\n";

    std::string datasetDir = resolvePath(rawDatasetDir);
    std::vector<std::string> imagePaths = findImagesInDirectory(datasetDir);

    if (imagePaths.empty()) {
        std::cerr << "[ERROR] Khong tim thay anh nao trong thu muc: " << rawDatasetDir 
                  << " (da resolve thanh: " << datasetDir << ")\n";
        return;
    }

    std::cout << "Tim thay tong cong: " << imagePaths.size() << " anh trong thu muc: " 
              << datasetDir << "\n\n";

    std::string outDirResolved = resolvePath(outputDir);
    std::filesystem::create_directories(outDirResolved);

    // Controller quan ly va tu dong cong don thoi gian
    V0PreprocessingController controller;
    controller.resetTiming();

    // In tieu de bang
    std::cout << std::left 
              << std::setw(5)  << "STT"
              << std::setw(42) << "Ten File"
              << std::setw(14) << "Kich thuoc"
              << std::right
              << std::setw(14) << "Grayscale (ms)"
              << std::setw(14) << "Blur (ms)"
              << std::setw(14) << "Tong (ms)"
              << "\n";
    std::cout << std::string(103, '-') << "\n";

    std::size_t successCount = 0;

    for (std::size_t i = 0; i < imagePaths.size(); ++i) {
        const std::string& imgPath = imagePaths[i];
        std::string filename = std::filesystem::path(imgPath).filename().string();

        double prevGray = controller.getGrayscaleTime();
        double prevBlur = controller.getBlurTime();

        // Load anh
        Stage1Input input(imgPath, filename);
        if (input.getImage().empty()) {
            std::cout << std::left 
                      << std::setw(5)  << (i + 1)
                      << std::setw(42) << filename
                      << " [ERROR: Khong doc duoc anh]\n";
            continue;
        }

        int w = input.getImage().getWidth();
        int h = input.getImage().getHeight();
        std::string dimStr = std::to_string(w) + "x" + std::to_string(h);

        // Chay quy trinh chuan: Grayscale -> Blur
        Stage1Output output = controller.V0_grayscaleThenBlur(input);

        // Tinh thoi gian rieng cua anh nay
        double imgGrayTime = controller.getGrayscaleTime() - prevGray;
        double imgBlurTime = controller.getBlurTime() - prevBlur;
        double imgTotalTime = imgGrayTime + imgBlurTime;

        // Luu mot so anh tieu bieu ra thu muc output
        if (i < 3 || i == imagePaths.size() - 1) {
            std::string saveName = outDirResolved + "/" + filename + "_preprocessed.jpg";
            output.save(saveName);
        }

        // In dong ket qua
        std::cout << std::left 
                  << std::setw(5)  << (i + 1)
                  << std::setw(42) << (filename.length() > 40 ? filename.substr(0, 37) + "..." : filename)
                  << std::setw(14) << dimStr
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(14) << imgGrayTime
                  << std::setw(14) << imgBlurTime
                  << std::setw(14) << imgTotalTime
                  << "\n";

        successCount++;
    }

    std::cout << std::string(103, '=') << "\n";

    // Tong ket tu controller (kiem chung tinh nang cong don)
    double totalGray = controller.getGrayscaleTime();
    double totalBlur = controller.getBlurTime();
    double totalPipeline = controller.getTotalTime();
    double avgPerImage = successCount > 0 ? (totalPipeline / successCount) : 0.0;
    double fps = avgPerImage > 0.0 ? (1000.0 / avgPerImage) : 0.0;

    std::cout << "                 BANG TONG KET THOI GIAN XU LY TOAN BO ANH             \n";
    std::cout << std::string(103, '=') << "\n";
    std::cout << "  * So anh xu ly thanh cong:       " << successCount << " / " << imagePaths.size() << " anh\n";
    std::cout << "  * Tong thoi gian Grayscale:      " << std::fixed << std::setprecision(2) 
              << totalGray << " ms (" << (totalGray / 1000.0) << " giay)\n";
    std::cout << "  * Tong thoi gian Gaussian Blur:  " << std::fixed << std::setprecision(2) 
              << totalBlur << " ms (" << (totalBlur / 1000.0) << " giay)\n";
    std::cout << "  * Tong thoi gian Stage 1:        " << std::fixed << std::setprecision(2) 
              << totalPipeline << " ms (" << (totalPipeline / 1000.0) << " giay)\n";
    std::cout << "  * Thoi gian trung binh moi anh:  " << std::fixed << std::setprecision(2) 
              << avgPerImage << " ms/anh\n";
    std::cout << "  * Toc do xu ly trung binh (FPS): " << std::fixed << std::setprecision(1) 
              << fps << " FPS\n";
    std::cout << "======================================================================\n";
}

// =========================================================================
// MAIN ENTRY POINT
// =========================================================================
int main(int argc, char* argv[]) {
    std::string defaultSingleImage = "data/processed/small/standard/site_03_pair_01_left_1280x720.jpg";
    std::string defaultBatchFolder = "data/processed/small";
    std::string singleOutputDir = "output/stage1/demo_single";
    std::string batchOutputDir = "output/stage1/demo_all";

    bool runSingle = true;
    bool runBatch = true;
    std::string customSingleImg = "";
    std::string customBatchDir = "";

    // Xu ly tham so dong lenh
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--single" && i + 1 < argc) {
            runSingle = true;
            runBatch = false;
            customSingleImg = argv[++i];
        } else if (arg == "--batch" && i + 1 < argc) {
            runSingle = false;
            runBatch = true;
            customBatchDir = argv[++i];
        } else if (arg == "--all") {
            runSingle = false;
            runBatch = true;
            customBatchDir = "data/processed";
        }
    }

    if (runSingle) {
        std::string targetImg = customSingleImg.empty() ? defaultSingleImage : customSingleImg;
        runSingleImageDemo(targetImg, singleOutputDir);
    }

    if (runBatch) {
        std::string targetDir = customBatchDir.empty() ? defaultBatchFolder : customBatchDir;
        runAllImagesDemo(targetDir, batchOutputDir);
    }

    return 0;
}

