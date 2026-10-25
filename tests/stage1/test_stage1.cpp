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
#include <random>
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

static std::string resolveDemoStage1Binary() {
    for (const auto& candidate : {
        std::string("./build/demo_stage1"),
        std::string("./demo_stage1"),
        std::string("../build/demo_stage1"),
        std::string("./build/demo_stage1.exe"),
        std::string("./demo_stage1.exe")
    }) {
        if (fs::exists(candidate)) return candidate;
    }
    return "./build/demo_stage1";
}

// Helper: compute reference Reflect101 index
static int refReflect101(int p, int len) {
    if (len <= 1) return 0;
    while (p < 0 || p >= len) {
        if (p < 0) p = -p;
        else if (p >= len) p = 2 * len - 2 - p;
    }
    return p;
}

// Helper: compute reference 5x5 Gaussian kernel (sigma = 1.0)
static std::vector<double> refGaussianKernel5x5(double sigma = 1.0) {
    const int ksize = 5;
    const int radius = 2;
    std::vector<double> weights(ksize * ksize);
    double sum = 0.0;
    for (int y = -radius; y <= radius; ++y) {
        for (int x = -radius; x <= radius; ++x) {
            double w = std::exp(-(x * x + y * y) / (2.0 * sigma * sigma));
            weights[(y + radius) * ksize + (x + radius)] = w;
            sum += w;
        }
    }
    for (double& w : weights) w /= sum;
    return weights;
}

// -----------------------------------------------------------------------------
// TC-Stage1-01: Kiểm tra chuyển đổi ảnh xám độc lập (V0_grayscale) theo ITU-R BT.601
// -----------------------------------------------------------------------------
bool test_v0_grayscale_bt601() {
    ColorImage rgb(6, 1);
    // (0,0): Black (0,0,0) -> 0
    // (1,0): White (255,255,255) -> 255
    // (2,0): Pure Red (255,0,0) -> round(76.245) = 76
    // (3,0): Pure Green (0,255,0) -> round(149.685) = 150
    // (4,0): Pure Blue (0,0,255) -> round(29.07) = 29
    // (5,0): Mixed (90,130,170) -> round(26.91 + 76.31 + 19.38 = 122.6) = 123
    rgb.setPixel(0, 0, 0, 0, 0);
    rgb.setPixel(1, 0, 255, 255, 255);
    rgb.setPixel(2, 0, 255, 0, 0);
    rgb.setPixel(3, 0, 0, 255, 0);
    rgb.setPixel(4, 0, 0, 0, 255);
    rgb.setPixel(5, 0, 90, 130, 170);

    Stage1Input input(rgb, "tc_stage1_01_rgb");
    V0PreprocessingController controller;
    Stage1Output output = controller.V0_grayscale(input);

    const GrayImage& gray = output.getGrayImage();
    TEST_ASSERT(gray.getWidth() == 6 && gray.getHeight() == 1, "Gray dimensions must match 6x1");
    TEST_ASSERT(gray.getChannels() == 1, "Gray channels must be 1");
    TEST_ASSERT(output.getImageId() == "tc_stage1_01_rgb", "imageId must be preserved");

    const std::vector<uint8_t> expected = {0, 255, 76, 150, 29, 123};
    for (int x = 0; x < 6; ++x) {
        TEST_ASSERT(gray.getPixel(x, 0) == expected[x],
                    "Mismatch at x=" + std::to_string(x) + ": got " +
                    std::to_string(gray.getPixel(x, 0)) + ", expected " + std::to_string(expected[x]));
    }

    // Verify input immutability
    uint8_t r = 0, g = 0, b = 0;
    input.getImage().getPixel(5, 0, r, g, b);
    TEST_ASSERT(r == 90 && g == 130 && b == 170, "Input ColorImage must remain unmodified");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage1-02: Kiểm tra làm mờ Gaussian độc lập trên ảnh xám (V0_blur)
// -----------------------------------------------------------------------------
bool test_v0_blur_gaussian_5x5() {
    V0PreprocessingController controller;

    // 1. Impulse response test (9x9 image with center pixel = 255)
    GrayImage impulse(9, 9, 0);
    impulse.setPixel(4, 4, 255);
    Stage1Output inImpulse(impulse, "impulse_9x9");
    Stage1Output outImpulse = controller.V0_blur(inImpulse);
    const GrayImage& blurredImpulse = outImpulse.getGrayImage();

    TEST_ASSERT(blurredImpulse.getWidth() == 9 && blurredImpulse.getHeight() == 9, "Blurred dimensions must be 9x9");
    std::vector<double> kernel = refGaussianKernel5x5(1.0);
    for (int ky = -2; ky <= 2; ++ky) {
        for (int kx = -2; kx <= 2; ++kx) {
            uint8_t expectedVal = static_cast<uint8_t>(std::clamp(std::round(255.0 * kernel[(ky + 2) * 5 + (kx + 2)]), 0.0, 255.0));
            uint8_t actualVal = blurredImpulse.getPixel(4 + kx, 4 + ky);
            TEST_ASSERT(actualVal == expectedVal, "Impulse kernel weight mismatch at offset (" + std::to_string(kx) + "," + std::to_string(ky) + ")");
        }
    }
    // Symmetry check around center (4,4)
    TEST_ASSERT(blurredImpulse.getPixel(3, 4) == blurredImpulse.getPixel(5, 4), "Horizontal symmetry failed");
    TEST_ASSERT(blurredImpulse.getPixel(4, 3) == blurredImpulse.getPixel(4, 5), "Vertical symmetry failed");
    TEST_ASSERT(blurredImpulse.getPixel(3, 3) == blurredImpulse.getPixel(5, 5), "Diagonal symmetry failed");
    // Outside 5x5 support (e.g., (0,0)) must remain 0
    TEST_ASSERT(blurredImpulse.getPixel(0, 0) == 0 && blurredImpulse.getPixel(8, 8) == 0, "Pixels outside 5x5 support must be 0");

    // 2. Noise smoothing check (variance reduction on synthetic noisy image)
    std::mt19937 rng(23122007);
    GrayImage noisy(32, 32, 0);
    double sumIn = 0.0, sumSqIn = 0.0;
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            uint8_t v = static_cast<uint8_t>((rng() % 2 == 0) ? 40 : 210);
            noisy.setPixel(x, y, v);
            sumIn += v;
            sumSqIn += static_cast<double>(v) * v;
        }
    }
    double varIn = (sumSqIn / (32.0 * 32.0)) - std::pow(sumIn / (32.0 * 32.0), 2);

    Stage1Output outNoisy = controller.V0_blur(Stage1Output(noisy, "noisy_32x32"));
    const GrayImage& smoothed = outNoisy.getGrayImage();
    double sumOut = 0.0, sumSqOut = 0.0;
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            double v = smoothed.getPixel(x, y);
            sumOut += v;
            sumSqOut += v * v;
        }
    }
    double varOut = (sumSqOut / (32.0 * 32.0)) - std::pow(sumOut / (32.0 * 32.0), 2);
    TEST_ASSERT(varOut < varIn * 0.25, "Gaussian blur must significantly reduce high-frequency variance");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage1-03: Kiểm tra quy trình chuẩn Grayscale -> Blur (V0_grayscaleThenBlur)
// -----------------------------------------------------------------------------
bool test_v0_grayscale_then_blur() {
    std::string imgPath = resolvePath("data/processed/small/standard/site_03_pair_01_left_1280x720.jpg");
    Stage1Input input(imgPath, "site_03_left");
    TEST_ASSERT(!input.getImage().empty(), "Failed to load standard test image: " + imgPath);

    V0PreprocessingController controller;
    Stage1Output stepGray = controller.V0_grayscale(input);
    Stage1Output stepBlur = controller.V0_blur(stepGray);

    Stage1Output combined = controller.V0_grayscaleThenBlur(input);

    TEST_ASSERT(combined.getImageId() == "site_03_left", "imageId must be preserved");
    TEST_ASSERT(combined.getGrayImage().getWidth() == 1280 && combined.getGrayImage().getHeight() == 720,
                "Output size must be 1280x720");

    // Must match 100% pixel-for-pixel with sequential V0_grayscale + V0_blur
    const GrayImage& g1 = stepBlur.getGrayImage();
    const GrayImage& g2 = combined.getGrayImage();
    for (int y = 0; y < g1.getHeight(); ++y) {
        for (int x = 0; x < g1.getWidth(); ++x) {
            TEST_ASSERT(g1.at(x, y) == g2.at(x, y), "Mismatch between step-by-step and V0_grayscaleThenBlur");
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage1-04: Kiểm tra quy trình đối chứng Blur màu -> Grayscale & So sánh hiệu năng
// -----------------------------------------------------------------------------
bool test_v0_blur_then_grayscale_and_speedup() {
    std::string imgPath = resolvePath("data/processed/small/standard/site_03_pair_01_left_1280x720.jpg");
    Stage1Input input(imgPath, "site_03_speedup");
    TEST_ASSERT(!input.getImage().empty(), "Failed to load test image");

    V0PreprocessingController controller;

    controller.resetTiming();
    Stage1Output outStandard = controller.V0_grayscaleThenBlur(input);
    double timeStandard = controller.getTotalTime();

    controller.resetTiming();
    Stage1Output outReverse = controller.V0_blurThenGrayscale(input);
    double timeReverse = controller.getTotalTime();

    const GrayImage& gStd = outStandard.getGrayImage();
    const GrayImage& gRev = outReverse.getGrayImage();
    TEST_ASSERT(gStd.getWidth() == gRev.getWidth() && gStd.getHeight() == gRev.getHeight(),
                "Dimensions of standard and reverse pipelines must match");

    int maxAbsDiff = 0;
    for (int y = 0; y < gStd.getHeight(); ++y) {
        for (int x = 0; x < gStd.getWidth(); ++x) {
            int diff = std::abs(static_cast<int>(gStd.at(x, y)) - static_cast<int>(gRev.at(x, y)));
            if (diff > maxAbsDiff) maxAbsDiff = diff;
        }
    }
    // Due to linearity of Gaussian convolution and luminance, difference is only from integer rounding (<= 2)
    TEST_ASSERT(maxAbsDiff <= 2, "Pixel difference between Gray->Blur and Blur->Gray exceeded rounding tolerance: " + std::to_string(maxAbsDiff));

    double speedup = timeReverse / (timeStandard > 0.0 ? timeStandard : 1e-9);
    TEST_ASSERT(timeStandard < timeReverse && speedup >= 1.5,
                "Expected V0_grayscaleThenBlur significantly faster than V0_blurThenGrayscale, got speedup=" + std::to_string(speedup));
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage1-05: Kiểm tra tính toàn vẹn Data Container (Stage1Input, Stage1Output)
// -----------------------------------------------------------------------------
bool test_stage1_data_containers() {
    ColorImage color(16, 12, 50, 100, 150);
    Stage1Input inOrig(color, "input_container_id");

    TEST_ASSERT(inOrig.getType() == "Stage1Input", "Stage1Input::getType() mismatch");
    TEST_ASSERT(inOrig.printInfo().find("input_container_id") != std::string::npos, "Stage1Input::printInfo() missing id");
    TEST_ASSERT(inOrig.printInfo().find("16x12") != std::string::npos, "Stage1Input::printInfo() missing dimensions");

    // Deep clone check for Stage1Input
    std::unique_ptr<Object> inCloneObj(inOrig.clone());
    auto* inClone = dynamic_cast<Stage1Input*>(inCloneObj.get());
    TEST_ASSERT(inClone != nullptr, "Stage1Input::clone() must return Stage1Input*");
    TEST_ASSERT(inClone->getImageId() == "input_container_id", "Cloned imageId mismatch");

    ColorImage modifiedColor(16, 12, 0, 0, 0);
    inClone->setImage(modifiedColor);
    inClone->setImageId("modified_id");
    uint8_t r = 0, g = 0, b = 0;
    inOrig.getImage().getPixel(0, 0, r, g, b);
    TEST_ASSERT(r == 50 && g == 100 && b == 150, "Modifying cloned Stage1Input must not affect original");
    TEST_ASSERT(inOrig.getImageId() == "input_container_id", "Original Stage1Input id must remain unchanged");

    inClone->clear();
    TEST_ASSERT(inClone->getImage().empty() && inClone->getImageId().empty(), "Stage1Input::clear() must empty data");

    // Stage1Output container checks
    GrayImage gray(16, 12, 180);
    Stage1Output outOrig(gray, "output_container_id");
    TEST_ASSERT(outOrig.getType() == "Stage1Output", "Stage1Output::getType() mismatch");
    TEST_ASSERT(outOrig.printInfo().find("output_container_id") != std::string::npos, "Stage1Output::printInfo() missing id");

    std::unique_ptr<Object> outCloneObj(outOrig.clone());
    auto* outClone = dynamic_cast<Stage1Output*>(outCloneObj.get());
    TEST_ASSERT(outClone != nullptr, "Stage1Output::clone() must return Stage1Output*");

    GrayImage modifiedGray(16, 12, 10);
    outClone->setGrayImage(modifiedGray);
    TEST_ASSERT(outOrig.getGrayImage().getPixel(0, 0) == 180, "Modifying cloned Stage1Output must not affect original");

    outClone->clear();
    TEST_ASSERT(outClone->getGrayImage().empty() && outClone->getImageId().empty(), "Stage1Output::clear() must empty data");

    // Save check
    std::string outDir = resolvePath("output/stage1/test_suite");
    fs::create_directories(outDir);
    std::string inSavePath = outDir + "/tc05_input.png";
    std::string outSavePath = outDir + "/tc05_output.png";
    TEST_ASSERT(inOrig.save(inSavePath) && fs::exists(inSavePath) && fs::file_size(inSavePath) > 0, "Stage1Input::save() failed");
    TEST_ASSERT(outOrig.save(outSavePath) && fs::exists(outSavePath) && fs::file_size(outSavePath) > 0, "Stage1Output::save() failed");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage1-06: Kiểm tra thực thi đa hình qua Service Interface (execute)
// -----------------------------------------------------------------------------
bool test_stage1_service_polymorphism() {
    V0PreprocessingController controller;
    Service* service = &controller;

    TEST_ASSERT(service->getName() == "V0PreprocessingController", "Service::getName() mismatch");

    // 1. Passing nullptr must safely return nullptr
    TEST_ASSERT(service->execute(nullptr) == nullptr, "execute(nullptr) must return nullptr");

    // 2. Passing an incompatible Input subclass must safely return nullptr
    class DummyInput : public Input {
    public:
        std::string getType() const override { return "DummyInput"; }
        std::string printInfo() const override { return "DummyInput"; }
        Object* clone() const override { return new DummyInput(*this); }
        void clear() override {}
    } dummyInput;
    TEST_ASSERT(service->execute(&dummyInput) == nullptr, "execute(DummyInput*) must return nullptr");

    // 3. Valid polymorphic execution
    ColorImage img(24, 18, 90, 130, 170);
    Stage1Input input(img, "poly_stage1");
    controller.resetTiming();
    std::unique_ptr<Output> rawOut(service->execute(&input));
    TEST_ASSERT(rawOut != nullptr, "execute(Stage1Input*) must return non-null Output*");

    auto* s1Out = dynamic_cast<Stage1Output*>(rawOut.get());
    TEST_ASSERT(s1Out != nullptr, "Output* must dynamic_cast to Stage1Output*");
    TEST_ASSERT(s1Out->getImageId() == "poly_stage1", "Polymorphic output must preserve imageId");
    TEST_ASSERT(s1Out->getGrayImage().getWidth() == 24 && s1Out->getGrayImage().getHeight() == 18, "Output dimensions must be 24x18");
    TEST_ASSERT(s1Out->getGrayImage().getPixel(12, 9) == 123, "Uniform pixel value must be 123");
    TEST_ASSERT(service->getExecutionTime() > 0.0 && service->getExecutionTime() == controller.getTotalTime(),
                "Service::getExecutionTime() must match controller.getTotalTime()");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage1-07: Kiểm tra xử lý kích thước ảnh biên và đặc biệt (1x1, 1xN, Nx1, 23x17)
// -----------------------------------------------------------------------------
bool test_stage1_special_dimensions() {
    V0PreprocessingController controller;
    const std::vector<std::pair<int, int>> sizes = {
        {1, 1}, {1, 15}, {15, 1}, {2, 2}, {3, 3}, {23, 17}
    };

    for (const auto& [w, h] : sizes) {
        ColorImage img(w, h);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                img.setPixel(x, y,
                    static_cast<uint8_t>((x * 37 + y * 13) % 256),
                    static_cast<uint8_t>((x * 59 + y * 29 + 50) % 256),
                    static_cast<uint8_t>((x * 17 + y * 71 + 100) % 256));
            }
        }
        Stage1Input input(img, "dim_" + std::to_string(w) + "x" + std::to_string(h));
        Stage1Output out = controller.V0_grayscaleThenBlur(input);
        const GrayImage& gray = out.getGrayImage();
        TEST_ASSERT(!gray.empty(), "Output must not be empty for size " + std::to_string(w) + "x" + std::to_string(h));
        TEST_ASSERT(gray.getWidth() == w && gray.getHeight() == h, "Output dimensions must match input");
    }

    // For 1x1 image, Reflect101 maps all kernel taps to (0,0), so blurred pixel == grayscale pixel
    ColorImage singlePx(1, 1, 90, 130, 170);
    Stage1Output singleOut = controller.V0_grayscaleThenBlur(Stage1Input(singlePx, "1x1"));
    TEST_ASSERT(singleOut.getGrayImage().getPixel(0, 0) == 123, "1x1 blurred pixel must equal exact luminance 123");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage1-08: Kiểm tra cơ chế phản chiếu biên Reflect101 khi lọc Gaussian 5x5
// -----------------------------------------------------------------------------
bool test_stage1_reflect101_border() {
    // Construct a 5x5 gray image with varied boundary values and compare against exact Reflect101 reference
    GrayImage src(5, 5);
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 5; ++x) {
            src.setPixel(x, y, static_cast<uint8_t>((x + 1) * 20 + y * 30));
        }
    }

    V0PreprocessingController controller;
    Stage1Output blurredOut = controller.V0_blur(Stage1Output(src, "reflect101_5x5"));
    const GrayImage& dst = blurredOut.getGrayImage();

    std::vector<double> kernel = refGaussianKernel5x5(1.0);
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 5; ++x) {
            double sum = 0.0;
            for (int ky = -2; ky <= 2; ++ky) {
                int py = refReflect101(y + ky, 5);
                for (int kx = -2; kx <= 2; ++kx) {
                    int px = refReflect101(x + kx, 5);
                    sum += src.getPixel(px, py) * kernel[(ky + 2) * 5 + (kx + 2)];
                }
            }
            uint8_t expected = static_cast<uint8_t>(std::clamp(std::round(sum), 0.0, 255.0));
            TEST_ASSERT(dst.getPixel(x, y) == expected,
                        "Reflect101 border mismatch at (" + std::to_string(x) + "," + std::to_string(y) + ")");
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage1-09: Kiểm tra xử lý ảnh đầu vào rỗng (Empty Image) và ảnh phẳng đồng nhất
// -----------------------------------------------------------------------------
bool test_stage1_empty_and_uniform_images() {
    V0PreprocessingController controller;

    // 1. Empty image check
    ColorImage emptyColor;
    Stage1Input emptyInput(emptyColor, "empty_img");
    Stage1Output emptyGray = controller.V0_grayscale(emptyInput);
    TEST_ASSERT(emptyGray.getGrayImage().empty(), "V0_grayscale on empty image must return empty GrayImage");

    Stage1Output emptyBlur = controller.V0_blur(emptyGray);
    TEST_ASSERT(emptyBlur.getGrayImage().empty(), "V0_blur on empty image must return empty GrayImage");

    Stage1Output emptyPipeline = controller.V0_grayscaleThenBlur(emptyInput);
    TEST_ASSERT(emptyPipeline.getGrayImage().empty(), "V0_grayscaleThenBlur on empty image must return empty GrayImage");

    // 2. Uniform images: all black (0), mid-gray (128), all white (255)
    for (uint8_t val : {static_cast<uint8_t>(0), static_cast<uint8_t>(128), static_cast<uint8_t>(255)}) {
        ColorImage uniformColor(32, 24, val, val, val);
        Stage1Input uInput(uniformColor, "uniform_" + std::to_string(val));
        Stage1Output uOutput = controller.V0_grayscaleThenBlur(uInput);
        const GrayImage& uGray = uOutput.getGrayImage();
        TEST_ASSERT(uGray.getWidth() == 32 && uGray.getHeight() == 24, "Uniform image dimensions must be 32x24");
        for (int y = 0; y < 24; ++y) {
            for (int x = 0; x < 32; ++x) {
                TEST_ASSERT(uGray.at(x, y) == val,
                            "Uniform image value changed after Gaussian blur: expected " +
                            std::to_string(val) + ", got " + std::to_string(uGray.at(x, y)));
            }
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage1-10: Kiểm tra khả năng xử lý ảnh độ phân giải lớn 4K (3840 x 2160)
// -----------------------------------------------------------------------------
bool test_stage1_4k_uhd_image() {
    std::string img4kPath = resolvePath("data/processed/large/standard/site_03_pair_01_left_3840x2160.jpg");
    Stage1Input input4k(img4kPath, "site_03_4k");
    TEST_ASSERT(!input4k.getImage().empty(), "Failed to load 4K dataset image: " + img4kPath);
    TEST_ASSERT(input4k.getImage().getWidth() == 3840 && input4k.getImage().getHeight() == 2160,
                "4K image dimensions must be 3840x2160");

    V0PreprocessingController controller;
    controller.resetTiming();
    Stage1Output out4k = controller.V0_grayscaleThenBlur(input4k);

    const GrayImage& gray4k = out4k.getGrayImage();
    TEST_ASSERT(gray4k.getWidth() == 3840 && gray4k.getHeight() == 2160, "4K output dimensions must be 3840x2160");
    TEST_ASSERT(gray4k.size() == 3840ULL * 2160ULL, "4K pixel count must be 8,294,400");
    TEST_ASSERT(std::isfinite(controller.getTotalTime()) && controller.getTotalTime() > 0.0,
                "4K execution time must be positive and finite");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage1-11: Kiểm tra các hàm đo thời gian độc lập (getGrayscaleTime, getBlurTime, getTotalTime)
// -----------------------------------------------------------------------------
bool test_stage1_timing_getters() {
    std::string imgPath = resolvePath("data/processed/small/standard/site_03_pair_01_left_1280x720.jpg");
    Stage1Input input(imgPath, "timing_test");
    TEST_ASSERT(!input.getImage().empty(), "Failed to load test image");

    V0PreprocessingController controller;
    controller.resetTiming();
    Stage1Output out = controller.V0_grayscaleThenBlur(input);
    (void)out;

    double tGray = controller.getGrayscaleTime();
    double tBlur = controller.getBlurTime();
    double tTotal = controller.getTotalTime();
    double tExec = controller.getExecutionTime();
    const PreprocessingTiming& rawTiming = controller.getTiming();

    TEST_ASSERT(std::isfinite(tGray) && tGray > 0.0, "getGrayscaleTime() must be > 0 and finite");
    TEST_ASSERT(std::isfinite(tBlur) && tBlur > 0.0, "getBlurTime() must be > 0 and finite");
    TEST_ASSERT(std::isfinite(tTotal) && tTotal > 0.0, "getTotalTime() must be > 0 and finite");
    TEST_ASSERT(std::abs(tTotal - (tGray + tBlur)) < 1e-9, "getTotalTime() must equal getGrayscaleTime() + getBlurTime()");
    TEST_ASSERT(std::abs(tExec - tTotal) < 1e-9, "getExecutionTime() must equal getTotalTime()");
    TEST_ASSERT(rawTiming.grayscale_time_ms == tGray && rawTiming.blur_time_ms == tBlur, "getTiming() struct mismatch");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage1-12: Kiểm tra tính năng resetTiming và cộng dồn thời gian lũy tiến
// -----------------------------------------------------------------------------
bool test_stage1_reset_and_cumulative_timing() {
    ColorImage img(320, 240, 80, 120, 200);
    Stage1Input input(img, "cum_test");

    V0PreprocessingController controller;
    controller.resetTiming();
    TEST_ASSERT(controller.getGrayscaleTime() == 0.0 && controller.getBlurTime() == 0.0 && controller.getTotalTime() == 0.0,
                "Initial timing after resetTiming() must be 0.0");

    // Run 1
    controller.V0_grayscaleThenBlur(input);
    double g1 = controller.getGrayscaleTime();
    double b1 = controller.getBlurTime();
    double tot1 = controller.getTotalTime();
    TEST_ASSERT(g1 > 0.0 && b1 > 0.0 && tot1 > 0.0, "Run 1 timings must be > 0");

    // Run 2 (without reset)
    controller.V0_grayscaleThenBlur(input);
    double g2 = controller.getGrayscaleTime();
    double b2 = controller.getBlurTime();
    double tot2 = controller.getTotalTime();
    TEST_ASSERT(g2 > g1 && b2 > b1 && tot2 > tot1, "Run 2 timings must strictly accumulate over Run 1");

    // Run 3 (without reset)
    controller.V0_grayscaleThenBlur(input);
    double g3 = controller.getGrayscaleTime();
    double b3 = controller.getBlurTime();
    double tot3 = controller.getTotalTime();
    TEST_ASSERT(g3 > g2 && b3 > b2 && tot3 > tot2, "Run 3 timings must strictly accumulate over Run 2");

    // Reset and verify zeroing
    controller.resetTiming();
    TEST_ASSERT(controller.getGrayscaleTime() == 0.0 && controller.getBlurTime() == 0.0 && controller.getTotalTime() == 0.0,
                "All timings must be 0.0 after resetTiming()");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage1-13: Kiểm tra CLI demo_stage1 chế độ chạy 1 ảnh (--single) & xử lý lỗi
// -----------------------------------------------------------------------------
bool test_stage1_cli_single_and_error() {
    std::string bin = resolveDemoStage1Binary();
    std::string imgPath = resolvePath("data/processed/small/standard/site_03_pair_01_left_1280x720.jpg");
    std::string logFile = resolvePath("output/stage1/test_suite") + "/cli_tc13.log";
    fs::create_directories(fs::path(logFile).parent_path());

    // 1. Valid --single execution
    std::string cmdValid = bin + " --single " + imgPath + " > " + logFile + " 2>&1";
    int rcValid = std::system(cmdValid.c_str());
    TEST_ASSERT(rcValid == 0, "demo_stage1 --single exited with non-zero code");

    std::string grayFile = resolvePath("output/stage1/demo_single/single_demo_gray.jpg");
    std::string blurFile = resolvePath("output/stage1/demo_single/single_demo_blur.jpg");
    TEST_ASSERT(fs::exists(grayFile) && fs::file_size(grayFile) > 0, "Missing single_demo_gray.jpg");
    TEST_ASSERT(fs::exists(blurFile) && fs::file_size(blurFile) > 0, "Missing single_demo_blur.jpg");

    // 2. Non-existent image path
    std::string errLogFile = resolvePath("output/stage1/test_suite") + "/cli_tc13_err.log";
    std::string cmdErr = bin + " --single data/non_existent_image.jpg > " + errLogFile + " 2>&1";
    int rcErr = std::system(cmdErr.c_str());
    TEST_ASSERT(rcErr == 0, "demo_stage1 --single on missing file should exit safely without crash");

    std::ifstream errStream(errLogFile);
    std::string errContent((std::istreambuf_iterator<char>(errStream)), std::istreambuf_iterator<char>());
    TEST_ASSERT(errContent.find("[ERROR] Khong tim thay file") != std::string::npos,
                "Expected '[ERROR] Khong tim thay file' message in CLI output");
    return true;
}

// -----------------------------------------------------------------------------
// TC-Stage1-14: Kiểm tra CLI demo_stage1 chế độ --batch <dir>
// -----------------------------------------------------------------------------
bool test_stage1_cli_batch_and_all() {
    std::string bin = resolveDemoStage1Binary();
    std::string batchDir = resolvePath("data/processed/small/standard");
    std::string logFile = resolvePath("output/stage1/test_suite") + "/cli_tc14_batch.log";
    fs::create_directories(fs::path(logFile).parent_path());

    std::string cmdBatch = bin + " --batch " + batchDir + " > " + logFile + " 2>&1";
    int rcBatch = std::system(cmdBatch.c_str());
    TEST_ASSERT(rcBatch == 0, "demo_stage1 --batch exited with non-zero code");

    std::ifstream logStream(logFile);
    std::string logContent((std::istreambuf_iterator<char>(logStream)), std::istreambuf_iterator<char>());
    TEST_ASSERT(logContent.find("BANG TONG KET THOI GIAN XU LY TOAN BO ANH") != std::string::npos,
                "Missing summary table in batch CLI output");
    TEST_ASSERT(logContent.find("FPS") != std::string::npos, "Missing FPS metric in batch CLI output");

    std::string outAllDir = resolvePath("output/stage1/demo_all");
    TEST_ASSERT(fs::exists(outAllDir) && fs::is_directory(outAllDir), "output/stage1/demo_all directory must exist");
    return true;
}

int main() {
    std::cout << "======================================================" << std::endl;
    std::cout << "    Running Stage 1 (Preprocessing V0) Test Suite     " << std::endl;
    std::cout << "======================================================" << std::endl;

    RUN_TEST("TC-Stage1-01", test_v0_grayscale_bt601);
    RUN_TEST("TC-Stage1-02", test_v0_blur_gaussian_5x5);
    RUN_TEST("TC-Stage1-03", test_v0_grayscale_then_blur);
    RUN_TEST("TC-Stage1-04", test_v0_blur_then_grayscale_and_speedup);
    RUN_TEST("TC-Stage1-05", test_stage1_data_containers);
    RUN_TEST("TC-Stage1-06", test_stage1_service_polymorphism);
    RUN_TEST("TC-Stage1-07", test_stage1_special_dimensions);
    RUN_TEST("TC-Stage1-08", test_stage1_reflect101_border);
    RUN_TEST("TC-Stage1-09", test_stage1_empty_and_uniform_images);
    RUN_TEST("TC-Stage1-10", test_stage1_4k_uhd_image);
    RUN_TEST("TC-Stage1-11", test_stage1_timing_getters);
    RUN_TEST("TC-Stage1-12", test_stage1_reset_and_cumulative_timing);
    RUN_TEST("TC-Stage1-13", test_stage1_cli_single_and_error);
    RUN_TEST("TC-Stage1-14", test_stage1_cli_batch_and_all);

    std::cout << "======================================================" << std::endl;
    std::cout << "Summary: " << g_tests_passed << "/" << g_tests_run << " tests passed." << std::endl;
    std::cout << "======================================================" << std::endl;

    return (g_tests_passed == g_tests_run) ? 0 : 1;
}

