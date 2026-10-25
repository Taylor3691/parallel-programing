#include "../test_support.hpp"

#include <fstream>
#include <limits>
#include <numeric>
#include <set>

using namespace testing;

// Test 1: Phép chiếu và nghịch đảo
static void matrix() {
    HomographyMatrix h;
    h.data = {1.2, -0.1, 12, 0.2, 0.9, -7, 0.0003, -0.0002, 1};
    auto input = cloud(h);
    checkProjection(h, input);

    auto product = h * h.inverse();
    product.normalize();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            near(product.at(r, c), r == c ? 1 : 0, 1e-10);
        }
    }
    checkProjection(HomographyMatrix{}, cloud(HomographyMatrix{}));
    std::cout << "40 điểm phối cảnh; H * H^-1 = I trong 1e-10\n";
}

// Test 2: Kiểm tra dữ liệu đầu vào
static void validation() {
    auto input = cloud();
    require(V0__homography_validate_input(input), "Input hợp lệ bị từ chối");

    for (int count = 0; count < 4; ++count) {
        auto short_input = input;
        short_input.correspondences.resize(count);
        require(!V0__homography_validate_input(short_input), "Chấp nhận ít hơn 4 điểm");
    }

    for (float value : {std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity()}) {
        for (int field = 0; field < 4; ++field) {
            auto invalid = input;
            auto& point = invalid.correspondences[2];
            float* coordinates[] = {&point.pt_a.x, &point.pt_a.y, &point.pt_b.x, &point.pt_b.y};
            *coordinates[field] = value;
            require(!V0__homography_validate_input(invalid), "Chấp nhận tọa độ NaN/Inf");
        }
    }
    std::cout << "0..3 điểm và 12 tổ hợp NaN/Inf đều bị từ chối\n";
}

// Test 3: Lấy mẫu phân biệt và tái lập seed
static void sampling() {
    for (int total : {4, 5, 40, 101}) {
        uint32_t first = 42, second = 42;
        bool changed = false;
        std::array<int, 4> previous{};

        for (int i = 0; i < 200; ++i) {
            auto sample = V0__homography_sample_4_points(total, first);
            require(sample == V0__homography_sample_4_points(total, second), "Seed không tái lập");
            require(std::set<int>(sample.begin(), sample.end()).size() == 4, "Trùng chỉ số");
            for (int index : sample) {
                require(index >= 0 && index < total, "Chỉ số ngoài phạm vi");
            }
            changed = changed || (i > 0 && sample != previous);
            previous = sample;
        }
        // Với n=4, LCG modulo 4 có thể lặp cùng thứ tự; chỉ yêu cầu đủ 4 chỉ số.
        if (total > 4) {
            require(changed, "Trạng thái RNG không tiến triển");
        }
    }
    std::cout << "800 mẫu hợp lệ; cùng seed cho cùng chuỗi\n";
}

// Test 4: Mẫu thẳng hàng trên cả hai ảnh
static void collinear() {
    require(V0__homography_check_collinear({0, 0}, {1, 1}, {2, 2}), "Bỏ sót thẳng hàng");
    require(V0__homography_check_collinear({1, 1}, {1, 1}, {2, 3}), "Bỏ sót điểm trùng");
    require(!V0__homography_check_collinear({0, 0}, {2, 0}, {0, 2}), "Loại nhầm tam giác");

    auto input = cloud();
    const std::array<int, 4> indices{0, 1, 2, 3};
    require(!V0__homography_check_subset_collinear(input.correspondences, indices), "Mẫu gốc suy biến");
    for (bool side_a : {true, false}) {
        for (int excluded = 0; excluded < 4; ++excluded) {
            auto pairs = input.correspondences;
            int position = 0;
            for (int i = 0; i < 4; ++i) {
                if (i != excluded) {
                    auto& point = side_a ? pairs[i].pt_a : pairs[i].pt_b;
                    point = Point2D(float(position), float(position));
                    ++position;
                }
            }
            require(V0__homography_check_subset_collinear(pairs, indices), "Bỏ sót một bộ ba suy biến");
        }
    }
    std::cout << "Đã kiểm tra cả 4 bộ ba trên A và B\n";
}

// Test 5: DLT trên các biến đổi biết trước và điểm ngoài mẫu
static void dlt() {
    HomographyMatrix scale, rotate, perspective;
    scale.data = {1.5, 0, 0, 0, 0.75, 0, 0, 0, 1};
    const double angle = 0.2;
    rotate.data = {std::cos(angle), -std::sin(angle), 0,
                   std::sin(angle), std::cos(angle), 0, 0, 0, 1};
    perspective.data = {1.1, 0.1, 8, -0.05, 0.9, 12, 0.0005, -0.0002, 1};

    for (const auto& truth : {HomographyMatrix{}, translation(25, -15), scale, rotate, perspective}) {
        auto input = cloud(truth);
        const Point2D corners[] = {{0, 0}, {200, 0}, {200, 160}, {0, 160}};
        for (int i = 0; i < 4; ++i) {
            input.correspondences[i] = PointCorrespondence(projected(truth, corners[i]), corners[i]);
        }
        HomographyMatrix estimated;
        require(V0__homography_solve_4pt_dlt(input.correspondences, {0, 1, 2, 3}, estimated), "DLT thất bại");
        checkProjection(estimated, input);
    }

    std::array<Point2D, 4> coincident{};
    HomographyMatrix t, inverse;
    require(!V0__homography_compute_normalization_matrix(coincident, t, inverse), "Chuẩn hóa điểm trùng phải thất bại");
    std::cout << "5 biến đổi x 40 điểm, sai số <= 1e-4 px\n";
}

// Test 6: Sai số Euclid và biên ngưỡng inclusive
static void errors() {
    std::vector<PointCorrespondence> pairs = {
        {{0, 0}, {0, 0}}, {{3, 4}, {0, 0}}, {{6, 8}, {0, 0}}
    };
    near(V0__homography_compute_error(HomographyMatrix{}, pairs[1]), 5);
    std::vector<int> inliers{99};
    double average = -1;
    require(V0__homography_count_inliers(HomographyMatrix{}, pairs, 5, inliers, average) == 2,
            "Điểm đúng ngưỡng 5 px phải là inlier");
    require(inliers == std::vector<int>({0, 1}), "Danh sách inlier sai hoặc chưa được clear");
    near(average, 2.5);
    V0__homography_count_inliers(HomographyMatrix{}, pairs, 4.99, inliers, average);
    require(inliers == std::vector<int>({0}), "Lọc ngưỡng sai");
    std::cout << "Sai số [0,5,10]; ngưỡng 5 -> indices [0,1], mean=2.5\n";
}

// Test 7: Kết quả phải được tinh chỉnh trên toàn bộ inliers có nhiễu
static void refinement(const std::filesystem::path& output) {
    auto input = cloud();
    auto settings = config(1);
    uint32_t state = settings.seed;
    const auto sample = V0__homography_sample_4_points(int(input.size()), state);
    const Point2D corners[] = {{0, 0}, {200, 0}, {200, 200}, {0, 200}};
    for (int i = 0; i < 4; ++i) {
        input.correspondences[sample[i]] = PointCorrespondence(
            projected(translation(12, -7), corners[i]), corners[i]);
    }
    for (std::size_t i = 0; i < input.size(); ++i) {
        input.correspondences[i].pt_a.x += float(0.15 * std::sin(double(i)));
        input.correspondences[i].pt_a.y += float(0.15 * std::cos(double(i)));
    }

    require(!V0__homography_check_subset_collinear(input.correspondences, sample), "Fixture có mẫu suy biến");
    HomographyMatrix minimal;
    require(V0__homography_solve_4pt_dlt(input.correspondences, sample, minimal), "Fixture DLT thất bại");
    auto result = V0__homography_RANSAC(input, settings);
    result.saveToJson((output / "result.json").string());

    double difference = 0;
    for (int i = 0; i < 9; ++i) {
        difference = std::max(difference, std::abs(result.homography.data[i] - minimal.data[i]));
    }
    std::cout << "Inliers=" << result.inlier_count << "/40; max|H_output-H_4pt|=" << difference << '\n';
    require(result.inlier_count == 40, "Fixture phải có đủ 40 inliers trước refit");
    double before = 0, after = 0;
    for (const auto& pair : input.correspondences) {
        before += V0__homography_compute_error(minimal, pair);
        const double error = V0__homography_compute_error(result.homography, pair);
        require(error <= settings.inlier_threshold, "H sau refit làm mất inlier của fixture");
        after += error;
    }
    std::cout << "Mean reprojection trước=" << before / 40 << ", sau=" << after / 40 << " px\n";
    require(after <= before + 1e-4, "Tinh chỉnh làm tăng tổng sai số trên fixture");
    require(difference > 1e-10,
            "H output trùng hoàn toàn mô hình 4 điểm; chưa tinh chỉnh trên 40 inliers có nhiễu");
}

// Test 8: RANSAC tích hợp và thống kê output
static void ransac() {
    for (const auto& truth : {HomographyMatrix{}, translation(18, -9)}) {
        auto input = cloud(truth);
        auto result = V0__homography_RANSAC(input, config(100));
        checkProjection(result.homography, input);
        require(result.inlier_count == 40 && result.total_matches == 40, "Sai số lượng điểm");
        near(result.inlier_ratio, 1);
        require(result.inlier_indices.size() == 40 && result.avg_inlier_error < 1e-4, "Thống kê sai");
        require(result.iterations_used == 100, "Sai số vòng lặp");
    }
    std::cout << "Identity và translation: 40/40 inliers, ratio=1\n";
}

// Test 9: Handoff Stage 4, thứ tự match và index không hợp lệ
static void handoff() {
    auto pairs = cloud(translation(12, -7), 12);
    Stage4Input input;
    input.image_id_a = "left";
    input.image_id_b = "right";
    Stage4Output matches;

    for (const auto& pair : pairs.correspondences) {
        DescribedKeypoint a, b;
        a.keypoint.x = int(std::lround(pair.pt_a.x));
        a.keypoint.y = int(std::lround(pair.pt_a.y));
        b.keypoint.x = a.keypoint.x - 12;
        b.keypoint.y = a.keypoint.y + 7;
        input.descriptors_a.push_back(a);
        input.descriptors_b.push_back(b);
    }
    for (int i = 11; i >= 0; --i) {
        matches.matches.push_back(Match{std::size_t(i), std::size_t(i), 0, 0});
    }
    matches.matches.push_back(Match{999, 0, 0, 0});
    Stage5Input converted(input, matches);
    require(converted.size() == 12 && converted.image_id_a == "left" && converted.image_id_b == "right",
            "Sai dữ liệu handoff");
    near(converted.correspondences[0].pt_a.x, input.descriptors_a[11].keypoint.x);

    V0HomographyController controller(config(100));
    const auto result = controller.V0_estimate_homography(input, matches);
    require(result.inlier_count == 12, "Handoff không khôi phục đủ inlier");
    checkProjection(result.homography, converted);
    std::cout << "12 matches đảo thứ tự; bỏ index 999; H ánh xạ B -> A\n";
}

// Test 10: Data container và Service
static void containers() {
    auto input = cloud();
    V0HomographyController controller(config(100));
    const Service* service = &controller;
    std::unique_ptr<Output> raw(service->execute(&input));
    auto* output = dynamic_cast<Stage5Output*>(raw.get());
    require(output && output->getType() == "Stage5Output", "Sai kiểu output");
    require(service->getName() == "V0HomographyController", "Sai tên service");
    checkProjection(output->homography, input);

    std::unique_ptr<Object> copy(input.clone()), result_copy(output->clone());
    auto* cloned = dynamic_cast<Stage5Input*>(copy.get());
    require(cloned && cloned->size() == input.size(), "Clone input sai");
    cloned->correspondences[0].pt_a.x += 10;
    require(cloned->correspondences[0].pt_a.x != input.correspondences[0].pt_a.x, "Clone chưa độc lập");
    require(!input.printInfo().empty() && !output->printInfo().empty(), "Thiếu printInfo");
    copy->clear();
    result_copy->clear();
    require(cloned->empty() && dynamic_cast<Stage5Output*>(result_copy.get())->inlier_count == 0, "Clear sai");
    require(output->inlier_count == 40, "Clear clone làm thay đổi bản gốc");
    rejects([&] { std::unique_ptr<Output> unused(service->execute(nullptr)); });
    Stage4Input wrong;
    rejects([&] { std::unique_ptr<Output> unused(service->execute(&wrong)); });
    std::cout << "Service, clone độc lập, clear, null và sai kiểu: đạt\n";
}

// Test 11: Tham số, seed và validation cấu hình override
static void parameters() {
    auto input = cloud();
    for (int iterations : {100, 1000, 2000}) {
        for (double threshold : {1.0, 3.0, 5.0}) {
            auto settings = config(iterations, threshold);
            auto first = V0__homography_RANSAC(input, settings);
            auto second = V0__homography_RANSAC(input, settings);
            require(first.iterations_used == iterations && first.inlier_count == 40, "Tham số không được áp dụng");
            require(first.homography.data == second.homography.data && first.inlier_indices == second.inlier_indices,
                    "Cùng seed không tái lập");
        }
    }

    std::vector<PointCorrespondence> offsets;
    for (float offset : {0.5f, 2.0f, 4.0f, 6.0f}) {
        offsets.emplace_back(Point2D(offset, 0), Point2D(0, 0));
    }
    for (int i = 0; i < 3; ++i) {
        std::vector<int> indices;
        double average;
        require(V0__homography_count_inliers(HomographyMatrix{}, offsets, 1.0 + 2 * i, indices, average) == i + 1,
                "Ngưỡng 1/3/5 không thay đổi tập inlier đúng kỳ vọng");
    }

    std::cout << "9 cấu hình hợp lệ và seed tái lập đạt; kiểm tra config lỗi:\n";
    const auto zero_seed = V0__homography_RANSAC(input, config(100, 3, 0));
    const auto fallback_seed = V0__homography_RANSAC(input, config(100, 3, 42));
    require(zero_seed.homography.data == fallback_seed.homography.data &&
            zero_seed.inlier_indices == fallback_seed.inlier_indices, "Seed 0 không dùng fallback 42 như hợp đồng");
    V0HomographyController controller;
    int accepted = 0;
    const auto expect_rejected = [&](const std::string& label, const std::function<void()>& action) {
        try {
            action();
            ++accepted;
            std::cout << "[FAIL] Chấp nhận " << label << '\n';
        } catch (const std::invalid_argument&) {
            std::cout << "Từ chối đúng: " << label << '\n';
        }
    };
    expect_rejected("override max_iterations=0", [&] { controller.V0_estimate_homography(input, config(0)); });
    expect_rejected("override threshold=-1", [&] { controller.V0_estimate_homography(input, config(10, -1)); });
    expect_rejected("constructor max_iterations=0", [&] { V0HomographyController invalid(config(0)); });
    for (double value : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        expect_rejected("constructor threshold=" + std::to_string(value), [&] {
            V0HomographyController invalid(config(10, value));
        });
    }
    require(accepted == 0, "Controller chấp nhận " + std::to_string(accepted) + " cấu hình lỗi");
}

// Test 12: 50% outlier với ground truth và nhiều seed
static void outliers(const std::filesystem::path& directory) {
    auto input = cloud(translation(12, -7), 100);
    for (int i = 50; i < 100; ++i) {
        input.correspondences[i].pt_a = Point2D(float(500 + i * 7), float(-200 - i * i));
    }

    for (uint32_t seed : {42u, 7u, 2026u}) {
        auto result = V0__homography_RANSAC(input, config(2000, 1, seed));
        require(result.inlier_count == 50, "Không khôi phục đúng 50 inliers");
        for (int i = 0; i < 50; ++i) {
            require(result.inlier_indices[i] == i, "Phân loại nhầm outlier");
        }
        checkProjection(result.homography, cloud(), 1e-4);
        std::cout << "seed=" << seed << ": 50/100 inliers, H đúng trong 1e-4 px\n";
        if (seed == 42) {
            require(result.saveToJson((directory / "result.json").string()), "Không lưu được H");
            std::ofstream points(directory / "points.csv");
            points << "a_x,a_y,b_x,b_y,projected_x,projected_y,is_inlier\n";
            for (int i = 0; i < 100; ++i) {
                const auto& pair = input.correspondences[i];
                const auto prediction = result.homography.project(pair.pt_b);
                points << pair.pt_a.x << ',' << pair.pt_a.y << ',' << pair.pt_b.x << ',' << pair.pt_b.y
                       << ',' << prediction.x << ',' << prediction.y << ',' << (i < 50 ? 1 : 0) << '\n';
            }
            require(bool(points), "Không lưu được điểm để trực quan hóa");
        }
    }
}

// Test 13: Thiếu điểm và dữ liệu suy biến
static void degenerate() {
    V0HomographyController controller(config(100));
    for (int count = 0; count < 4; ++count) {
        auto input = cloud();
        input.correspondences.resize(count);
        const auto output = V0__homography_RANSAC(input, config(100));
        require(output.inlier_count == 0 && output.homography.data == HomographyMatrix{}.data, "Fallback sai");
        rejects([&] { controller.V0_estimate_homography(input); });
    }

    for (bool duplicate : {false, true}) {
        Stage5Input input;
        for (int i = 0; i < 10; ++i) {
            const float value = duplicate ? 1 : float(i);
            input.correspondences.emplace_back(Point2D(value, value), Point2D(value, value));
        }
        auto output = controller.V0_estimate_homography(input);
        require(output.inlier_count == 0 && output.homography.data == HomographyMatrix{}.data, "Suy biến tạo model giả");
    }
    std::cout << "Low-level trả I/0 inliers; controller bắt thiếu điểm; suy biến trả 0 inliers\n";
}

// Test 14: Timing thành phần và getters
static void timing(const std::filesystem::path& directory) {
    V0HomographyController controller;
    const auto result = controller.V0_estimate_homography(cloud());
    const auto& t = result.timing;
    for (double value : {t.sampling_ms, t.dlt_solve_ms, t.evaluation_ms, t.total_ms}) {
        require(std::isfinite(value) && value >= 0, "Timing âm hoặc không hữu hạn");
    }
    require(t.total_ms > 0 && t.total_ms + 1e-6 >= t.sampling_ms + t.dlt_solve_ms + t.evaluation_ms,
            "Tổng timing nhỏ hơn các thành phần");
    near(controller.getSamplingTime(), t.sampling_ms, 1e-12);
    near(controller.getDltSolveTime(), t.dlt_solve_ms, 1e-12);
    near(controller.getEvaluationTime(), t.evaluation_ms, 1e-12);
    near(controller.getTotalTime(), t.total_ms, 1e-12);
    near(controller.getExecutionTime(), t.total_ms, 1e-12);
    require(result.saveToJson((directory / "timing.json").string()), "Không lưu được timing");
    std::cout << "sampling=" << t.sampling_ms << ", dlt=" << t.dlt_solve_ms
              << ", evaluation=" << t.evaluation_ms << ", total=" << t.total_ms << " ms\n";
}

// Test 15: Cộng dồn và reset timing
static void accumulation() {
    V0HomographyController controller(config(100));
    auto input = cloud();
    auto first = controller.V0_estimate_homography(input);
    auto second = controller.V0_estimate_homography(input);
    const auto& total = controller.getTiming();
    near(total.sampling_ms, first.timing.sampling_ms + second.timing.sampling_ms, 1e-9);
    near(total.dlt_solve_ms, first.timing.dlt_solve_ms + second.timing.dlt_solve_ms, 1e-9);
    near(total.evaluation_ms, first.timing.evaluation_ms + second.timing.evaluation_ms, 1e-9);
    near(total.total_ms, first.timing.total_ms + second.timing.total_ms, 1e-9);
    near(controller.getExecutionTime(), second.timing.total_ms, 1e-9);
    controller.resetTiming();
    const auto reset = controller.getTiming();
    require(reset.sampling_ms == 0 && reset.dlt_solve_ms == 0 && reset.evaluation_ms == 0 &&
            reset.total_ms == 0 && controller.getExecutionTime() == 0, "Reset chưa đủ");
    auto after = controller.V0_estimate_homography(input);
    near(controller.getTotalTime(), after.timing.total_ms, 1e-9);
    std::cout << "Từng thành phần cộng đúng 2 lần chạy; reset=0; chạy lại đạt\n";
}

// Test 16: Xuất JSON/CSV; runner Python kiểm tra schema và chạy suite cũ
static void exports(const std::filesystem::path& directory) {
    auto result = V0__homography_RANSAC(cloud(), config(100));
    require(result.saveToJson((directory / "result.json").string()), "Không xuất được JSON");
    require(result.saveToCsv((directory / "result.csv").string()), "Không xuất được CSV");
    require(!result.saveToJson((directory / "missing/result.json").string()), "Đường dẫn sai phải thất bại");
    std::cout << "Đã xuất ma trận, inliers và timing để kiểm tra roundtrip\n";
}

int main(int argc, char** argv) {
    return testing::run(argc, argv, 16, [](int id, const std::filesystem::path& output) {
        switch (id) {
            case 1: matrix(); break;
            case 2: validation(); break;
            case 3: sampling(); break;
            case 4: collinear(); break;
            case 5: dlt(); break;
            case 6: errors(); break;
            case 7: refinement(output); break;
            case 8: ransac(); break;
            case 9: handoff(); break;
            case 10: containers(); break;
            case 11: parameters(); break;
            case 12: outliers(output); break;
            case 13: degenerate(); break;
            case 14: timing(output); break;
            case 15: accumulation(); break;
            case 16: exports(output); break;
        }
    });
}
