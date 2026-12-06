/**
 * @file V0-BRIEF-algorithm.cpp
 * @brief Sinh mẫu cặp điểm BRIEF-256, kiểm tra biên và tính toán descriptor nhị phân.
 * @authors Lê Đức Thành (23120165), Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-BRIEF.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>

namespace {

    struct DeterministicRNG {
        uint32_t state;
        explicit DeterministicRNG(uint32_t seed) : state(seed == 0 ? 0x42524945u : seed) {}

        uint32_t next() {
            // Bộ sinh số giả ngẫu nhiên tuyến tính LCG (tham số Knuth / Numerical Recipes)
            state = state * 1664525u + 1013904223u;
            return state;
        }

        // Phân phối Irwin-Hall n=4: tổng 4 biến đều quy về tâm 0 trong [-radius, radius]
        // Xấp xỉ mượt phân phối Gaussian G II và đảm bảo tái lập giữa các nền tảng.
        int sampleOffset(int radius) {
            if (radius <= 0) return 0;
            uint32_t span = static_cast<uint32_t>(2 * radius + 1);
            uint32_t r1 = next() % span;
            uint32_t r2 = next() % span;
            uint32_t r3 = next() % span;
            uint32_t r4 = next() % span;
            int sum = static_cast<int>(r1 + r2 + r3 + r4);
            int val = (sum + 2) / 4 - radius;
            return std::clamp(val, -radius, radius);
        }
    };

} // namespace

BriefPattern V0__description_generate_pattern(const BriefConfig& config) {
    BriefPattern pattern;
    pattern.tests.reserve(static_cast<size_t>(config.descriptor_bits));

    DeterministicRNG rng(config.pattern_seed);

    for (int i = 0; i < config.descriptor_bits; ++i) {
        BriefPoint p1{ rng.sampleOffset(config.patch_radius), rng.sampleOffset(config.patch_radius) };
        BriefPoint p2{ rng.sampleOffset(config.patch_radius), rng.sampleOffset(config.patch_radius) };

        // Đảm bảo hai điểm kiểm tra không trùng tọa độ
        while (p1.x == p2.x && p1.y == p2.y) {
            p2.x = rng.sampleOffset(config.patch_radius);
            p2.y = rng.sampleOffset(config.patch_radius);
        }

        pattern.tests.push_back(BriefTestPair{ p1, p2 });
    }

    return pattern;
}

BriefSamplePair V0__description_transform_test_pair(
    const Keypoint& keypoint,
    const BriefTestPair& test,
    const BriefConfig& config
) {
    int kx = static_cast<int>(std::round(keypoint.x));
    int ky = static_cast<int>(std::round(keypoint.y));

    if (config.use_keypoint_angle && std::abs(keypoint.angle) > 1e-6f) {
        float rad = keypoint.angle;
        float c = std::cos(rad);
        float s = std::sin(rad);

        int p1_x = kx + static_cast<int>(std::round(c * test.first.x - s * test.first.y));
        int p1_y = ky + static_cast<int>(std::round(s * test.first.x + c * test.first.y));

        int p2_x = kx + static_cast<int>(std::round(c * test.second.x - s * test.second.y));
        int p2_y = ky + static_cast<int>(std::round(s * test.second.x + c * test.second.y));

        return BriefSamplePair{ { p1_x, p1_y }, { p2_x, p2_y } };
    }

    return BriefSamplePair{
        { kx + test.first.x, ky + test.first.y },
        { kx + test.second.x, ky + test.second.y }
    };
}

bool V0__is_description_inside_image(
    const GrayImage& image,
    const BriefSample& sample
) {
    return sample.x >= 0 && sample.x < image.width &&
           sample.y >= 0 && sample.y < image.height;
}

bool V0__is_description_inside_patch(
    const GrayImage& image,
    const Keypoint& keypoint,
    const BriefPattern& pattern,
    const BriefConfig& config
) {
    if (!std::isfinite(keypoint.x) || !std::isfinite(keypoint.y)) {
        return false;
    }

    if (config.border_mode == BriefBorderMode::Reject) {
        for (const auto& test : pattern.tests) {
            BriefSamplePair samples = V0__description_transform_test_pair(keypoint, test, config);
            if (!V0__is_description_inside_image(image, samples.first) ||
                !V0__is_description_inside_image(image, samples.second)) {
                return false;
            }
        }
    }
    return true;
}

std::uint8_t V0__description_sample_pixel(
    const GrayImage& image,
    const BriefSample& sample
) {
    return image.at(sample.x, sample.y);
}

bool V0__description_compare_samples(
    const GrayImage& image,
    const BriefSamplePair& samples
) {
    uint8_t p = V0__description_sample_pixel(image, samples.first);
    uint8_t q = V0__description_sample_pixel(image, samples.second);
    return p < q;
}

void V0__description_set_descriptor_bit(
    BriefDescriptor& descriptor,
    std::size_t bit_index,
    bool value
) {
    descriptor.setBit(bit_index, value);
}

BriefDescriptor V0__description_compute_descriptor(
    const GrayImage& image,
    const Keypoint& keypoint,
    const BriefPattern& pattern,
    const BriefConfig& config
) {
    BriefDescriptor desc{};
    for (std::size_t i = 0; i < pattern.tests.size(); ++i) {
        BriefSamplePair samples = V0__description_transform_test_pair(keypoint, pattern.tests[i], config);
        if (V0__description_compare_samples(image, samples)) {
            V0__description_set_descriptor_bit(desc, i, true);
        }
    }
    return desc;
}

Stage3Output V0__description_BRIEF(
    const Stage3Input& input,
    const BriefConfig& config
) {
    Stage3Output output;
    if (input.image.empty() || input.keypoints.empty()) {
        return output;
    }

    auto algo_start = std::chrono::high_resolution_clock::now();
    double border_ms_acc = 0.0;
    double desc_ms_acc = 0.0;
    // Sinh mẫu cặp điểm kiểm tra
    BriefPattern pattern;
    auto p_start = std::chrono::high_resolution_clock::now();
    pattern = V0__description_generate_pattern(config);
    auto p_end = std::chrono::high_resolution_clock::now();
    output.timing.pattern_ms = std::chrono::duration<double, std::milli>(p_end - p_start).count();

    // Duyệt từng keypoint kèm biến đổi tọa độ
    output.descriptors.reserve(input.keypoints.size());
    for (const auto& kp : input.keypoints) {
        if (!std::isfinite(kp.x) || !std::isfinite(kp.y)) {
            output.skipped_border_keypoints++;
            continue;
        }

        // Biến đổi các cặp điểm và kiểm tra biên ảnh
        std::vector<BriefSamplePair> transformed_samples;
        transformed_samples.reserve(pattern.tests.size());
        bool valid_border = true;

        auto b_start = std::chrono::high_resolution_clock::now();
        for (const auto& test : pattern.tests) {
            BriefSamplePair samples = V0__description_transform_test_pair(kp, test, config);
            if (config.border_mode == BriefBorderMode::Reject) {
                if (!V0__is_description_inside_image(input.image, samples.first) ||
                    !V0__is_description_inside_image(input.image, samples.second)) {
                    valid_border = false;
                    break;
                }
            }
            transformed_samples.push_back(samples);
        }
        auto b_end = std::chrono::high_resolution_clock::now();
        border_ms_acc += std::chrono::duration<double, std::milli>(b_end - b_start).count();
        if (!valid_border) {
            output.skipped_border_keypoints++;
            continue;
        }

        // Lấy mẫu cường độ pixel và đóng gói bit từ các cặp đã biến đổi
        BriefDescriptor d{};
        auto d_start = std::chrono::high_resolution_clock::now();
        for (std::size_t i = 0; i < transformed_samples.size(); ++i) {
            if (V0__description_compare_samples(input.image, transformed_samples[i])) {
                V0__description_set_descriptor_bit(d, i, true);
            }
        }
        auto d_end = std::chrono::high_resolution_clock::now();
        desc_ms_acc += std::chrono::duration<double, std::milli>(d_end - d_start).count();
        output.descriptors.push_back(DescribedKeypoint{ kp, d });
    }
    output.timing.border_check_ms = border_ms_acc;
    output.timing.descriptor_ms = desc_ms_acc;

    auto algo_end = std::chrono::high_resolution_clock::now();
    double algo_ms = std::chrono::duration<double, std::milli>(algo_end - algo_start).count();
    output.timing.brief_algorithm_time_ms = algo_ms;
    output.timing.stage_total_time_ms = algo_ms;
    output.timing.total_ms = algo_ms;

    return output;
}

Stage3Output V0__description_BRIEF(
    const Stage2Output& stage2Output,
    const BriefConfig& config
) {
    Stage3Input s3Input(stage2Output);
    return V0__description_BRIEF(s3Input, config);
}
