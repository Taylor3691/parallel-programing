#include "V0-warping-blending.hpp"

#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

// -----------------------------------------------------------------------------
// Test Helpers
// -----------------------------------------------------------------------------

// Kiểm tra điều kiện test
static void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Kiểm tra ngoại lệ invalid_argument
static void rejects(const std::function<void()>& run) {
    bool caught = false;
    try {
        run();
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    require(caught, "Can tu choi input khong hop le");
}

// Tạo homography tịnh tiến
static HomographyMatrix translate(double x, double y) {
    HomographyMatrix h;
    h.data[2] = x;
    h.data[5] = y;
    return h;
}

// -----------------------------------------------------------------------------
// Test 1: Identity
// -----------------------------------------------------------------------------

static void identity() {
    ColorImage image(9, 7);
    for (int y = 0; y < image.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            image.setPixel(x, y, x*20, y*30, (x+y)*10);
        }
    }

    auto out = V0__warping_blending_process(Stage6Input(image, image, HomographyMatrix{}));
    require(out.panorama.data == image.data, "Identity phai giu nguyen moi pixel");
    require(out.panorama.width == 9 && out.panorama.height == 7, "Sai canvas identity");
    require(out.mask_a.at(0,0) == 255 && out.mask_b.at(8,6) == 255, "Mat pixel bien");
    require(out.timing.total_ms >= out.timing.canvas_ms + out.timing.warping_ms + out.timing.blending_ms,
            "Timing tong khong bao phu cac buoc");
}

// -----------------------------------------------------------------------------
// Test 2: Translation
// -----------------------------------------------------------------------------

static void translations() {
    ColorImage a(4, 3, 255, 0, 0), b(4, 3, 0, 0, 255);
    auto positive = V0__warping_blending_process(Stage6Input(a, b, translate(3,2)));
    require(positive.panorama.width == 7 && positive.panorama.height == 5, "Sai canvas dich duong");
    require(positive.mask_b.at(3,2) == 255 && positive.mask_b.at(2,2) == 0, "Sai chieu B -> A");
    require(positive.panorama.data[0][0] == 255 && positive.panorama.data[4][3*6+2] == 255,
            "Vung chi co mot anh khong duoc giu nguyen");
    require(positive.mask_a.at(6,0) == 0 && positive.mask_b.at(6,0) == 0,
            "Vung trong phai co mask bang khong");

    // Tịnh tiến âm và bù tọa độ canvas
    auto negative = V0__warping_blending_process(Stage6Input(a, b, translate(-3,-2)));
    require(negative.origin_x == -3 && negative.origin_y == -2, "Sai goc canvas am");
    require(negative.panorama.width == 7 && negative.panorama.height == 5, "Sai canvas dich am");
    require(negative.translation.data[2] == 3 && negative.translation.data[5] == 2, "Sai phep tinh tien canvas");
    require(negative.mask_a.at(3,2) == 255 && negative.mask_b.at(0,0) == 255, "Sai vi tri tren canvas");
}

// -----------------------------------------------------------------------------
// Test 3: Bilinear Interpolation
// -----------------------------------------------------------------------------

static void interpolation() {
    ColorImage a(3, 3), b(3, 3);
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x) {
            b.setPixel(x, y, 40 * x + 20 * y, 0, 0);
        }
    }

    // Bilinear: (0 + 40 + 20 + 60) / 4 = 30
    auto out = V0__warping_blending_warp(Stage6Input(a,b,translate(0.5,0.5)));
    require(out.warped_b.data[1][3] == 30, "Noi suy bilinear tai (0.5,0.5) phai bang 30");
    require(out.mask_b.at(0,0) == 0 && out.mask_b.at(1,1) == 255, "Sai mask toa do thap phan");
}

// -----------------------------------------------------------------------------
// Test 4: Rotation and Perspective
// -----------------------------------------------------------------------------

static void geometry() {
    ColorImage image(5,4,40,80,120);
    HomographyMatrix rotation;
    rotation.data = {0,-1,3, 1,0,0, 0,0,1};
    auto rotated = V0__warping_blending_warp(Stage6Input(image,image,rotation));
    require(rotated.warped_b.width == 5 && rotated.warped_b.height == 5, "Sai canvas quay 90 do");
    require(rotated.mask_b.at(3,4) == 255 && rotated.mask_b.at(4,4) == 0, "Sai mask quay");

    HomographyMatrix projective;
    projective.data = {1,0.1,2, 0.05,1,1, 0.02,0.01,1};
    auto out = V0__warping_blending_process(Stage6Input(image,image,projective));
    require(out.panorama.width >= 5 && out.panorama.height >= 4, "Canvas khong chua anh A");

    // H và c*H cho cùng phép chiếu
    for (double& value : projective.data) {
        value *= -1e-20;
    }
    auto scaled = V0__warping_blending_process(Stage6Input(image,image,projective));
    require(scaled.panorama.data == out.panorama.data, "H va c*H phai cho cung panorama");
}

// -----------------------------------------------------------------------------
// Test 5: Feather Blending
// -----------------------------------------------------------------------------

static void feather_and_black() {
    ColorImage black(7,7), white(7,7,200,200,200);
    auto out = V0__warping_blending_process(Stage6Input(black,white,HomographyMatrix{}));
    // Pixel đen hợp lệ: (0 + 200) / 2 = 100
    require(out.panorama.data[3][9] == 100, "Pixel den hop le phai tham gia blending");

    auto shifted = V0__warping_blending_process(Stage6Input(black,white,translate(3,0)));
    require(shifted.panorama.data[3][3*3] < shifted.panorama.data[3][3*6], "Feather phai doi trong so qua overlap");
    require(shifted.panorama.data[3][3*9] == 200, "Vung chi co B phai giu nguyen");

    ColorImage one(1,1,17,31,49);
    auto single = V0__warping_blending_process(Stage6Input(one,one,HomographyMatrix{}));
    require(single.panorama.data == one.data, "Anh 1x1 phai chay dung");
}

// -----------------------------------------------------------------------------
// Test 6: Invalid Inputs
// -----------------------------------------------------------------------------

static void invalid_inputs() {
    ColorImage image(4,4);
    Stage6Input input(image,image,HomographyMatrix{});
    rejects([&] { V0__warping_blending_process(Stage6Input{}); });
    rejects([&] { V0__warping_blending_process(input, WarpingBlendingConfig{0}); });
    rejects([&] { V0__warping_blending_process(input, WarpingBlendingConfig{15}); });

    // Bộ đệm ảnh và homography không hợp lệ
    auto bad = input;
    bad.image_a.data[0].pop_back();
    rejects([&] { V0__warping_blending_process(bad); });
    bad = input;
    bad.homography.data[0] = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { V0__warping_blending_process(bad); });
    bad.homography.data[0] = std::numeric_limits<double>::infinity();
    rejects([&] { V0__warping_blending_process(bad); });
    bad = input;
    bad.homography.data.fill(0);
    rejects([&] { V0__warping_blending_process(bad); });
    bad = input;
    bad.homography.data[4] = 0;
    rejects([&] { V0__warping_blending_process(bad); });
    bad = input;
    bad.homography.data = {1,0,0, 0,1,0, 1,0,-1};
    rejects([&] { V0__warping_blending_process(bad); });
    bad = input;
    bad.homography = translate(1e12,0);
    rejects([&] { V0__warping_blending_process(bad); });

    // Mask không hợp lệ và Stage 5 thiếu inlier
    GrayImage mask(4,4,255), wrong_mask(3,4,255);
    rejects([&] { V0__warping_blending_feather(image,image,mask,wrong_mask); });
    mask.at(0,0) = 1;
    rejects([&] { V0__warping_blending_feather(image,image,mask,mask); });
    rejects([&] { Stage6Input failed(image,image,Stage5Output{}); });
}

// -----------------------------------------------------------------------------
// Test 7: Service and Output
// -----------------------------------------------------------------------------

static void contracts_and_exports() {
    ColorImage image(5,5,20,30,40);
    Stage5Output stage5;
    stage5.inlier_count = 4;
    Stage6Input input(image,image,stage5);
    V0WarpingBlendingController controller;
    const Service* service = &controller;
    std::unique_ptr<Output> raw(service->execute(&input));
    auto* out = dynamic_cast<Stage6Output*>(raw.get());
    require(out && out->panorama.data == image.data, "Sai ket qua Service");
    require(!out->printInfo().empty() && !input.printInfo().empty(), "Thieu thong tin doi tuong");
    require(controller.getExecutionTime() == out->timing.total_ms, "Sai timing lan gan nhat");
    controller.V0_warping_blending(input);
    require(controller.getTotalTime() >= out->timing.total_ms, "Timing phai duoc cong don");

    // Kiểm tra clone và clear
    std::unique_ptr<Object> copy(out->clone());
    auto* cloned = dynamic_cast<Stage6Output*>(copy.get());
    require(cloned && cloned->panorama.data == image.data, "Clone output sai");
    cloned->clear();
    require(cloned->panorama.empty() && cloned->mask_a.empty(), "Clear output sai");
    std::unique_ptr<Object> input_copy(input.clone());
    input_copy->clear();
    require(dynamic_cast<Stage6Input*>(input_copy.get())->image_a.empty(), "Clear input sai");
    rejects([&] { std::unique_ptr<Output> unused(service->execute(nullptr)); });
    Stage5Input wrong;
    rejects([&] { std::unique_ptr<Output> unused(service->execute(&wrong)); });

    // Kiểm tra xuất PNG và JSON
    const auto dir = std::filesystem::temp_directory_path() / "stage6-test-export";
    std::filesystem::create_directories(dir);
    require(out->saveToJson((dir/"result.json").string()), "Khong luu duoc JSON");
    require(out->panorama.save((dir/"panorama.png").string()), "Khong luu duoc PNG");
    ColorImage loaded((dir/"panorama.png").string());
    require(loaded.data == image.data, "PNG roundtrip sai");
    require(!out->saveToJson((dir/"missing"/"result.json").string()), "Phai bao loi duong dan khong ton tai");
    std::filesystem::remove_all(dir);

    controller.resetTiming();
    require(controller.getTotalTime() == 0 && controller.getExecutionTime() == 0, "Reset timing sai");
}

// -----------------------------------------------------------------------------
// Main Test Runner
// -----------------------------------------------------------------------------

int main() {
    int passed = 0;
    const std::pair<const char*, std::function<void()>> tests[] = {
        {"identity", identity}, {"translations", translations}, {"bilinear", interpolation},
        {"rotation_projective_scale", geometry}, {"feather_black_single_pixel", feather_and_black},
        {"invalid_inputs", invalid_inputs}, {"contracts_exports_timing", contracts_and_exports}
    };
    for (const auto& test : tests) {
        try {
            test.second();
            ++passed;
            std::cout << "[PASS] " << test.first << '\n';
        } catch (const std::exception& error) {
            std::cerr << "[FAIL] " << test.first << ": " << error.what() << '\n';
        }
    }
    std::cout << passed << "/7 nhom kiem thu dat\n";
    return passed == 7 ? 0 : 1;
}
