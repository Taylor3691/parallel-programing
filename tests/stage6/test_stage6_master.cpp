#include "../test_support.hpp"
#include "V0-warping-blending.hpp"

#include <limits>

using namespace testing;

static ColorImage pattern(int width = 7, int height = 5) {
    ColorImage image(width, height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            image.setPixel(x, y, uint8_t(10 * x), uint8_t(20 * y), uint8_t(3 * x + y));
        }
    }
    return image;
}

static void save(const Stage6Output& output, const std::filesystem::path& directory) {
    require(output.warped_a.save((directory / "warped_a.png").string()), "Không lưu warped_a");
    require(output.warped_b.save((directory / "warped_b.png").string()), "Không lưu warped_b");
    require(output.mask_a.save((directory / "mask_a.png").string()), "Không lưu mask_a");
    require(output.mask_b.save((directory / "mask_b.png").string()), "Không lưu mask_b");
    if (!output.panorama.empty()) {
        require(output.panorama.save((directory / "panorama.png").string()), "Không lưu panorama");
    }
    require(output.saveToJson((directory / "stage6.json").string()), "Không lưu JSON");
}

// Test 1: Canvas dùng tâm pixel, floor/ceil và gốc âm
static void canvas(const std::filesystem::path& directory) {
    const auto image = pattern(4, 3);
    auto result = V0__warping_blending_warp(Stage6Input(image, image, translation(-2.25, -1.5)));
    require(result.origin_x == -3 && result.origin_y == -2, "Sai gốc canvas floor");
    require(result.warped_a.width == 7 && result.warped_a.height == 5, "Sai kích thước canvas");
    near(result.translation.data[2], 3);
    near(result.translation.data[5], 2);
    require(result.panorama.empty(), "Warp riêng chưa được sinh panorama");
    save(result, directory);
    std::cout << "H=(-2.25,-1.5), origin=(-3,-2), canvas=7x5, T=(3,2)\n";
}

// Test 2: Nội suy tại nửa pixel và hàng/cột cuối
static void bilinear(const std::filesystem::path& directory) {
    const auto image = pattern(3, 3);
    auto result = V0__warping_blending_warp(Stage6Input(image, image, translation(0.5, 0.5)));
    require(result.mask_b.at(1, 1) == 255, "Pixel giữa phải hợp lệ");
    // (1,1) đích tương ứng (0.5,0.5) nguồn: trung bình bốn góc.
    require(result.warped_b.data[1][3] == 5 && result.warped_b.data[1][4] == 10 &&
            result.warped_b.data[1][5] == 2, "Nội suy hai chiều sai");
    require(result.mask_b.at(0, 0) == 0 && result.mask_b.at(3, 3) == 0, "Ngoài nguồn phải có mask 0");

    const auto identity = V0__warping_blending_warp(Stage6Input(image, image, HomographyMatrix{}));
    require(identity.warped_b.data == image.data, "Nội suy sai ở pixel biên");
    for (const auto dimensions : {std::pair<int, int>{1, 1}, {1, 4}, {4, 1}}) {
        ColorImage narrow(dimensions.first, dimensions.second, 17, 33, 51);
        auto output = V0__warping_blending_warp(Stage6Input(narrow, narrow, HomographyMatrix{}));
        require(output.warped_b.data == narrow.data, "Nội suy ảnh một hàng/cột sai");
    }
    save(result, directory);
    std::cout << "Bilinear (0.5,0.5) -> RGB(5,10,2); biên và ảnh 1xN/Nx1 đạt\n";
}

// Test 3: Mask theo tọa độ, không theo màu đen
static void masks(const std::filesystem::path& directory) {
    ColorImage a(4, 3), b(4, 3, 200, 100, 50);
    auto output = V0__warping_blending_process(Stage6Input(a, b, translation(2, 1)));
    for (int y = 0; y < output.panorama.height; ++y) {
        for (int x = 0; x < output.panorama.width; ++x) {
            const bool valid_a = x < 4 && y < 3;
            const bool valid_b = x >= 2 && x <= 5 && y >= 1 && y <= 3;
            require(output.mask_a.at(x, y) == (valid_a ? 255 : 0), "Mask A sai");
            require(output.mask_b.at(x, y) == (valid_b ? 255 : 0), "Mask B sai");
            if (!valid_a && !valid_b) {
                for (int c = 0; c < 3; ++c) {
                    require(output.panorama.data[y][3 * x + c] == 0, "Vùng rỗng không đen");
                }
            }
        }
    }
    save(output, directory);
    std::cout << "Toàn bộ mask khớp hình chữ nhật chiếu; pixel đen A vẫn hợp lệ\n";
}

// Oracle vét cạn khoảng cách tới tất cả pixel mask=0 và ngoài canvas.
static int distance(const GrayImage& mask, int x, int y) {
    if (mask.at(x, y) == 0) {
        return 0;
    }
    int result = std::min({x + 1, y + 1, mask.width - x, mask.height - y});
    for (int row = 0; row < mask.height; ++row) {
        for (int col = 0; col < mask.width; ++col) {
            if (mask.at(col, row) == 0) {
                result = std::min(result, std::abs(col - x) + std::abs(row - y));
            }
        }
    }
    return result;
}

// Test 4: Feather được đối chiếu với oracle độc lập trên từng pixel
static void feather(const std::filesystem::path& directory) {
    auto a = pattern(9, 7);
    ColorImage b(9, 7, 210, 170, 120);
    GrayImage ma(9, 7), mb(9, 7);

    for (int y = 0; y < 7; ++y) {
        for (int x = 0; x < 9; ++x) {
            ma.at(x, y) = x < 7 ? 255 : 0;
            mb.at(x, y) = x > 1 ? 255 : 0;
        }
    }
    // Lỗ trong mask kiểm tra khoảng cách tới vùng rỗng bên trong.
    ma.at(4, 3) = 0;
    mb.at(4, 3) = 0;
    auto result = V0__warping_blending_feather(a, b, ma, mb);

    for (int y = 0; y < 7; ++y) {
        for (int x = 0; x < 9; ++x) {
            const int wa = distance(ma, x, y), wb = distance(mb, x, y);
            for (int c = 0; c < 3; ++c) {
                const int expected = wa + wb == 0 ? 0 : int(std::lround(
                    double(wa * a.data[y][3 * x + c] + wb * b.data[y][3 * x + c]) / (wa + wb)));
                require(result.data[y][3 * x + c] == expected, "Feather khác oracle Manhattan");
            }
        }
    }

    ColorImage black(3, 3), white(3, 3, 200, 200, 200);
    GrayImage full(3, 3, 255);
    const auto overlap = V0__warping_blending_feather(black, white, full, full);
    require(overlap.data[1][3] == 100, "Màu đen hợp lệ không tham gia blending");
    auto invalid = full;
    invalid.at(0, 0) = 1;
    rejects([&] { V0__warping_blending_feather(black, white, invalid, full); });
    rejects([&] { V0__warping_blending_feather(black, white, GrayImage(2, 3), full); });
    require(result.save((directory / "feather.png").string()), "Không lưu feather");
    std::cout << "63 pixel x 3 kênh khớp oracle; A-only/B-only/hole/black đạt\n";
}

// Test 5: Hai input giống nhau và H đơn vị
static void identity() {
    for (const auto size : {std::pair<int, int>{1, 1}, {7, 5}, {32, 24}}) {
        const auto image = pattern(size.first, size.second);
        const auto result = V0__warping_blending_process(Stage6Input(image, image, HomographyMatrix{}));
        require(result.panorama.width == image.width && result.panorama.height == image.height, "Canvas identity sai");
        require(result.panorama.data == image.data, "Identity không khớp 100% pixel");
        require(result.warped_a.data == image.data && result.warped_b.data == image.data, "Warp identity sai");
    }
    std::cout << "1x1, 7x5, 32x24: panorama trùng toàn bộ RGB input\n";
}

// Test 6: Controller và quy trình warp -> feather cho cùng output
static void integration(const std::filesystem::path& directory) {
    const auto image = pattern();
    Stage6Input input(image, image, translation(3, 1));
    const auto warp = V0__warping_blending_warp(input);
    const auto expected = V0__warping_blending_feather(warp.warped_a, warp.warped_b, warp.mask_a, warp.mask_b);
    V0WarpingBlendingController controller;
    const auto result = controller.V0_warping_blending(input);
    require(result.panorama.data == expected.data, "Pipeline khác ghép từng bước");
    require(result.mask_a.data == warp.mask_a.data && result.mask_b.data == warp.mask_b.data, "Mất mask trung gian");
    save(result, directory);

    // Không overlap: vùng gap phải đen, hai vùng nguồn giữ nguyên màu.
    auto separated = V0__warping_blending_process(Stage6Input(image, image, translation(10, 0)));
    for (int x = 7; x < 10; ++x) {
        require(separated.mask_a.at(x, 2) == 0 && separated.mask_b.at(x, 2) == 0, "Gap mask sai");
        for (int c = 0; c < 3; ++c) {
            require(separated.panorama.data[2][3 * x + c] == 0, "Gap không đen");
        }
    }
    std::cout << "Controller khớp warp+feather; hai ảnh tách rời xử lý đúng\n";
}

// Test 7: Kết quả Stage 5 thực sự được dùng làm H cho Stage 6
static void handoff() {
    V0HomographyController estimator(config(100));
    auto stage5 = estimator.V0_estimate_homography(cloud(translation(3, 0)));
    const auto image = pattern();
    Stage6Input input(image, image, stage5);
    require(input.homography.data == stage5.homography.data, "H bị đổi khi handoff");
    auto result = V0__warping_blending_process(input);
    const auto direct = V0__warping_blending_process(Stage6Input(image, image, stage5.homography));
    require(result.panorama.data == direct.panorama.data, "Kết quả handoff khác dùng H trực tiếp");

    stage5.inlier_count = 3;
    rejects([&] { Stage6Input invalid(image, image, stage5); });
    std::cout << "RANSAC -> Stage5Output -> Stage6Input -> panorama; <4 inliers bị từ chối\n";
}

// Test 8: Service, clone và clear
static void containers() {
    const auto image = pattern();
    Stage6Input input(image, image, HomographyMatrix{});
    V0WarpingBlendingController controller;
    const Service* service = &controller;
    std::unique_ptr<Output> raw(service->execute(&input));
    auto* result = dynamic_cast<Stage6Output*>(raw.get());
    require(result && result->getType() == "Stage6Output", "Sai kiểu output");
    require(service->getName() == "V0WarpingBlendingController", "Sai tên controller");
    require(result->panorama.data == image.data, "Service trả sai ảnh");

    std::unique_ptr<Object> clone_in(input.clone()), clone_out(result->clone());
    auto* copied = dynamic_cast<Stage6Output*>(clone_out.get());
    require(copied && copied->panorama.data == result->panorama.data, "Clone output sai");
    copied->panorama.data[0][0] = 123;
    require(result->panorama.data[0][0] != 123, "Clone ảnh chưa độc lập");
    clone_in->clear();
    clone_out->clear();
    require(dynamic_cast<Stage6Input*>(clone_in.get())->image_a.empty() && copied->mask_a.empty() &&
            copied->panorama.empty(), "Clear chưa đủ");
    require(!input.printInfo().empty() && !result->printInfo().empty(), "Thiếu printInfo");
    rejects([&] { std::unique_ptr<Output> unused(service->execute(nullptr)); });
    Stage5Input wrong;
    rejects([&] { std::unique_ptr<Output> unused(service->execute(&wrong)); });
    rejects([&] { V0__warping_blending_process(Stage6Input{}); });
    auto malformed = input;
    malformed.image_b.data[0].pop_back();
    rejects([&] { V0__warping_blending_process(malformed); });
    std::cout << "Service, clone độc lập, clear, input null/sai kiểu/buffer lỗi đạt\n";
}

// Test 9: Giới hạn chính xác và mặc định 32 MP, không cấp phát ảnh khổng lồ
static void limits() {
    const auto image = pattern(4, 4);
    Stage6Input input(image, image, HomographyMatrix{});
    require(WarpingBlendingConfig{}.max_canvas_pixels == 32000000, "Mặc định khác 32 MP");
    require(V0__warping_blending_warp(input, WarpingBlendingConfig{16}).warped_a.width == 4,
            "Giới hạn bằng số pixel phải được chấp nhận");
    rejects([&] { V0__warping_blending_warp(input, WarpingBlendingConfig{15}); });
    rejects([&] { V0__warping_blending_warp(input, WarpingBlendingConfig{0}); });
    rejects([&] { V0WarpingBlendingController invalid(WarpingBlendingConfig{0}); });
    input.homography = translation(8000000, 0);
    rejects([&] { V0__warping_blending_warp(input); });
    std::cout << "16 pixel: limit=16 đạt, limit=15 từ chối; canvas >32 MP từ chối\n";
}

// Test 10: Tịnh tiến, co giãn, quay và bất biến H ~ cH
static void geometry() {
    ColorImage image(5, 4, 70, 110, 150);
    bool translations_correct = true;
    for (const auto shift : {std::pair<int, int>{2, 1}, {-2, -1}, {10, 0}}) {
        auto result = V0__warping_blending_warp(Stage6Input(image, image, translation(shift.first, shift.second)));
        std::cout << "T=(" << shift.first << ',' << shift.second << "): canvas="
                  << result.warped_a.width << 'x' << result.warped_a.height
                  << ", kỳ vọng=" << 5 + std::abs(shift.first) << 'x' << 4 + std::abs(shift.second) << '\n';
        translations_correct = translations_correct && result.warped_a.width == 5 + std::abs(shift.first) &&
                               result.warped_a.height == 4 + std::abs(shift.second);
    }

    HomographyMatrix scale;
    scale.data[0] = scale.data[4] = 2;
    auto scaled = V0__warping_blending_warp(Stage6Input(image, image, scale));
    require(scaled.warped_b.width == 9 && scaled.warped_b.height == 7, "Canvas scale sai");
    for (const auto& row : scaled.mask_b.data) {
        require(std::all_of(row.begin(), row.end(), [](uint8_t value) { return value == 255; }), "Scale tạo lỗ");
    }

    const double angle = 0.12;
    HomographyMatrix rotate;
    rotate.data = {std::cos(angle), -std::sin(angle), 0,
                   std::sin(angle), std::cos(angle), 0, 0, 0, 1};
    auto result = V0__warping_blending_warp(Stage6Input(image, image, rotate));
    require(result.origin_x == -1 && result.origin_y == 0 &&
            result.warped_b.width == 6 && result.warped_b.height == 5, "Canvas quay góc nhỏ sai");

    for (int y = 0; y < result.mask_b.height; ++y) {
        for (int x = 0; x < result.mask_b.width; ++x) {
            const double ax = x + result.origin_x;
            const double sx = std::cos(angle) * ax + std::sin(angle) * y;
            const double sy = -std::sin(angle) * ax + std::cos(angle) * y;
            const bool valid = sx >= -1e-7 && sx <= 4 + 1e-7 && sy >= -1e-7 && sy <= 3 + 1e-7;
            require(result.mask_b.at(x, y) == (valid ? 255 : 0), "Mask quay khác oracle lượng giác");
        }
    }

    for (double& value : rotate.data) {
        value *= -1e-20;
    }
    const auto equivalent = V0__warping_blending_warp(Stage6Input(image, image, rotate));
    require(result.warped_b.data == equivalent.warped_b.data && result.mask_b.data == equivalent.mask_b.data,
            "H và cH không tương đương");
    std::cout << "Scale=2, quay 0.12 rad và cH đạt; canvas tịnh tiến đã ghi ở trên\n";
    require(translations_correct, "Canvas tịnh tiến có hàng/cột thừa do làm tròn");
}

// Test 11: Suy biến, NaN/Inf và đường chân trời
static void singular() {
    const auto image = pattern(4, 4);
    std::vector<HomographyMatrix> invalid;
    HomographyMatrix zero;
    zero.data.fill(0);
    invalid.push_back(zero);
    HomographyMatrix singular;
    singular.data[4] = 0;
    invalid.push_back(singular);
    HomographyMatrix horizon;
    horizon.data = {1, 0, 0, 0, 1, 0, 1, 0, -1.5};
    invalid.push_back(horizon);
    horizon.data[8] = 0;
    invalid.push_back(horizon);
    for (double value : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        HomographyMatrix h;
        h.data[0] = value;
        invalid.push_back(h);
    }
    for (const auto& h : invalid) {
        rejects([&] { V0__warping_blending_process(Stage6Input(image, image, h)); });
    }
    std::cout << "6 ma trận lỗi đều bị từ chối bằng invalid_argument có thông báo\n";
}

// Test 12: Timing từng bước và tổng
static void timing(const std::filesystem::path& directory) {
    ColorImage image(128, 96, 20, 30, 40);
    V0WarpingBlendingController controller;
    auto result = controller.V0_warping_blending(Stage6Input(image, image, translation(40, 10)));
    const auto& t = result.timing;
    for (double value : {t.canvas_ms, t.warping_ms, t.blending_ms, t.total_ms}) {
        require(std::isfinite(value) && value >= 0, "Timing âm/không hữu hạn");
    }
    require(t.total_ms > 0 && t.total_ms + 1e-6 >= t.canvas_ms + t.warping_ms + t.blending_ms,
            "Tổng timing nhỏ hơn thành phần");
    near(controller.getTiming().canvas_ms, t.canvas_ms, 1e-12);
    near(controller.getTiming().warping_ms, t.warping_ms, 1e-12);
    near(controller.getTiming().blending_ms, t.blending_ms, 1e-12);
    near(controller.getTotalTime(), t.total_ms, 1e-12);
    near(controller.getExecutionTime(), t.total_ms, 1e-12);
    require(result.saveToJson((directory / "timing.json").string()), "Không lưu timing");
    // Tỉ trọng là số liệu quan sát, không dùng làm assert phụ thuộc tải máy.
    std::cout << "canvas=" << t.canvas_ms << ", warping=" << t.warping_ms
              << ", blending=" << t.blending_ms << ", total=" << t.total_ms << " ms\n";
}

// Test 13: Cộng dồn chính xác từng trường và reset
static void accumulation() {
    const auto image = pattern();
    Stage6Input input(image, image, HomographyMatrix{});
    V0WarpingBlendingController controller;
    const auto first = controller.V0_warping_blending(input);
    const auto second = controller.V0_warping_blending(input);
    const auto total = controller.getTiming();
    near(total.canvas_ms, first.timing.canvas_ms + second.timing.canvas_ms, 1e-9);
    near(total.warping_ms, first.timing.warping_ms + second.timing.warping_ms, 1e-9);
    near(total.blending_ms, first.timing.blending_ms + second.timing.blending_ms, 1e-9);
    near(total.total_ms, first.timing.total_ms + second.timing.total_ms, 1e-9);
    near(controller.getExecutionTime(), second.timing.total_ms, 1e-9);
    controller.resetTiming();
    const auto reset = controller.getTiming();
    require(reset.canvas_ms == 0 && reset.warping_ms == 0 && reset.blending_ms == 0 &&
            reset.total_ms == 0 && controller.getExecutionTime() == 0, "Reset chưa đủ");
    const auto after = controller.V0_warping_blending(input);
    near(controller.getTotalTime(), after.timing.total_ms, 1e-9);
    std::cout << "Từng thành phần cộng đúng 2 lần chạy; reset=0; chạy lại đạt\n";
}

int main(int argc, char** argv) {
    return testing::run(argc, argv, 13, [](int id, const std::filesystem::path& output) {
        switch (id) {
            case 1: canvas(output); break;
            case 2: bilinear(output); break;
            case 3: masks(output); break;
            case 4: feather(output); break;
            case 5: identity(); break;
            case 6: integration(output); break;
            case 7: handoff(); break;
            case 8: containers(); break;
            case 9: limits(); break;
            case 10: geometry(); break;
            case 11: singular(); break;
            case 12: timing(output); break;
            case 13: accumulation(); break;
        }
    });
}
