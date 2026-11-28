/**
 * @file V0-bruteforce.cpp
 * @brief Brute-force nearest-neighbor descriptor matching and Lowe's ratio test filtering.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-mactching.hpp"

#include <algorithm>
#include <chrono>
#include <vector>

void V0__matching_update_best_candidates(
    std::size_t candidate_index,
    int distance,
    std::size_t& best_index,
    int& best_distance,
    std::size_t& second_best_index,
    int& second_best_distance
) {
    if (distance < best_distance) {
        second_best_distance = best_distance;
        second_best_index = best_index;
        best_distance = distance;
        best_index = candidate_index;
    } else if (distance < second_best_distance) {
        second_best_distance = distance;
        second_best_index = candidate_index;
    }
}

bool V0__matching_pass_distance_threshold(
    int best_distance,
    const MatchingConfig& config
) {
    return best_distance <= config.max_hamming_distance;
}

bool V0__matching_pass_ratio_test(
    int best_distance,
    int second_best_distance,
    const MatchingConfig& config
) {
    if (second_best_distance <= 0) {
        return (best_distance == 0);
    }
    float ratio = static_cast<float>(best_distance) / static_cast<float>(second_best_distance);
    return ratio <= config.ratio_threshold;
}

Match V0__matching_create_match(
    std::size_t index_a,
    std::size_t index_b,
    int best_distance,
    int second_best_distance
) {
    Match match;
    match.index_a = index_a;
    match.index_b = index_b;
    match.distance = best_distance;
    if (second_best_distance > 0) {
        match.ratio = static_cast<float>(best_distance) / static_cast<float>(second_best_distance);
    } else {
        match.ratio = (best_distance == 0) ? 0.0f : 1.0f;
    }
    return match;
}

bool V0__matching_validate_match(
    const Match& match,
    const Stage4Input& input
) {
    if (match.index_a >= input.descriptors_a.size()) {
        return false;
    }
    if (match.index_b >= input.descriptors_b.size()) {
        return false;
    }
    if (match.distance < 0 || match.distance > 256) {
        return false;
    }
    return true;
}

Stage4Output V0__matching_brute_force(
    const Stage4Input& input,
    const MatchingConfig& config
) {
    auto total_start = std::chrono::high_resolution_clock::now();

    Stage4Output output;
    output.query_count = input.descriptors_a.size();
    output.candidate_count = input.descriptors_b.size();

    // Bước 1: Kiểm tra tính hợp lệ của input
    auto val_start = std::chrono::high_resolution_clock::now();
    if (input.empty()) {
        auto val_end = std::chrono::high_resolution_clock::now();
        output.timing.validation_ms = std::chrono::duration<double, std::milli>(val_end - val_start).count();
        output.timing.total_ms = output.timing.validation_ms;
        return output;
    }
    auto val_end = std::chrono::high_resolution_clock::now();
    output.timing.validation_ms = std::chrono::duration<double, std::milli>(val_end - val_start).count();

    const auto& desc_a = input.descriptors_a;
    const auto& desc_b = input.descriptors_b;

    double hamming_ms_acc = 0.0;
    double search_ms_acc = 0.0;
    double filtering_ms_acc = 0.0;

    std::vector<Match> candidate_matches;
    candidate_matches.reserve(desc_a.size());

    // Buffer khoảng cách tái sử dụng cho từng hàng query, tránh cấp phát lại
    std::vector<int> distances(desc_b.size());

    // Bước 2: Duyệt từng descriptor trong ảnh A và tìm kiếm ứng viên tốt nhất trong ảnh B
    for (std::size_t i = 0; i < desc_a.size(); ++i) {
        // 2.1. Tính toán khoảng cách Hamming tới toàn bộ ứng viên trong ảnh B
        // Đo thời gian theo từng hàng vector (batch), loại bỏ 100% overhead gọi Timer trong vòng lặp nhỏ
        auto h_start = std::chrono::high_resolution_clock::now();
        for (std::size_t j = 0; j < desc_b.size(); ++j) {
            distances[j] = V0__matching_hamming_distance(desc_a[i].descriptor, desc_b[j].descriptor);
        }
        auto h_end = std::chrono::high_resolution_clock::now();
        hamming_ms_acc += std::chrono::duration<double, std::milli>(h_end - h_start).count();

        // 2.2. Tìm kiếm láng giềng gần nhất (best) và gần thứ hai (second-best)
        auto s_start = std::chrono::high_resolution_clock::now();
        std::size_t best_index = 0;
        int best_distance = 999999;
        std::size_t second_best_index = 0;
        int second_best_distance = 999999;

        for (std::size_t j = 0; j < desc_b.size(); ++j) {
            V0__matching_update_best_candidates(
                j, distances[j], best_index, best_distance, second_best_index, second_best_distance
            );
        }
        auto s_end = std::chrono::high_resolution_clock::now();
        search_ms_acc += std::chrono::duration<double, std::milli>(s_end - s_start).count();

        // Bước 3: Lọc kết quả theo các tiêu chí (Threshold, Ratio Test, Cross Check)
        auto f_start = std::chrono::high_resolution_clock::now();
        bool pass = true;

        // 3.1. Kiểm tra ngưỡng khoảng cách tuyệt đối
        if (!V0__matching_pass_distance_threshold(best_distance, config)) {
            pass = false;
        }

        // 3.2. Kiểm tra Lowe's Ratio Test
        if (pass && desc_b.size() > 1) {
            if (!V0__matching_pass_ratio_test(best_distance, second_best_distance, config)) {
                pass = false;
            }
        }

        // 3.3. Kiểm tra tương hỗ (Cross-check / Mutual Nearest Neighbor) nếu được bật
        if (pass && config.cross_check) {
            std::size_t reverse_best_index = 0;
            int reverse_best_dist = 999999;
            for (std::size_t k = 0; k < desc_a.size(); ++k) {
                int rev_d = V0__matching_hamming_distance(desc_b[best_index].descriptor, desc_a[k].descriptor);
                if (rev_d < reverse_best_dist) {
                    reverse_best_dist = rev_d;
                    reverse_best_index = k;
                }
            }
            if (reverse_best_index != i) {
                pass = false;
            }
        }

        if (pass) {
            Match m = V0__matching_create_match(i, best_index, best_distance, second_best_distance);
            if (V0__matching_validate_match(m, input)) {
                candidate_matches.push_back(m);
            } else {
                output.rejected_count++;
            }
        } else {
            output.rejected_count++;
        }
        auto f_end = std::chrono::high_resolution_clock::now();
        filtering_ms_acc += std::chrono::duration<double, std::milli>(f_end - f_start).count();
    }

    // Bước 4: Sắp xếp theo khoảng cách nếu cấu hình yêu cầu
    if (config.sort_by_distance && !candidate_matches.empty()) {
        auto sort_start = std::chrono::high_resolution_clock::now();
        std::sort(candidate_matches.begin(), candidate_matches.end(), [](const Match& a, const Match& b) {
            return a.distance < b.distance;
        });
        auto sort_end = std::chrono::high_resolution_clock::now();
        filtering_ms_acc += std::chrono::duration<double, std::milli>(sort_end - sort_start).count();
    }

    output.matches = std::move(candidate_matches);
    output.timing.hamming_ms = hamming_ms_acc;
    output.timing.search_ms = search_ms_acc;
    output.timing.filtering_ms = filtering_ms_acc;

    auto total_end = std::chrono::high_resolution_clock::now();
    output.timing.total_ms = std::chrono::duration<double, std::milli>(total_end - total_start).count();

    return output;
}
