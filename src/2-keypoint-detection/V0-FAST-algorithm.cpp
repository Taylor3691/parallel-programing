/**
 * @file V0-FAST-algorithm.cpp
 * @brief FAST-9 corner detection algorithms (candidate filter, Bresenham test, score, NMS, Top-K).
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-FAST.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

// =========================================================================
// Hằng số & Bảng tọa độ đường tròn Bresenham bán kính 3 (16 pixel)
// =========================================================================
static const int V0_FAST_CIRCLE_OFFSETS[16][2] = {
    { 0, -3}, // Pixel 1  (Đỉnh trên)
    { 1, -3}, // Pixel 2
    { 2, -2}, // Pixel 3
    { 3, -1}, // Pixel 4
    { 3,  0}, // Pixel 5  (Cực phải)
    { 3,  1}, // Pixel 6
    { 2,  2}, // Pixel 7
    { 1,  3}, // Pixel 8
    { 0,  3}, // Pixel 9  (Đáy dưới)
    {-1,  3}, // Pixel 10
    {-2,  2}, // Pixel 11
    {-3,  1}, // Pixel 12
    {-3,  0}, // Pixel 13 (Cực trái)
    {-3, -1}, // Pixel 14
    {-2, -2}, // Pixel 15
    {-1, -3}  // Pixel 16
};

// =========================================================================
// Các hàm Helper nội bộ (static) cho thuật toán FAST
// =========================================================================

/**
 * @brief Helper kiểm tra xem có tồn tại cung tròn liên tục N điểm sáng hơn hoặc tối hơn ngưỡng.
 */
static inline bool V0_FAST_check_continuous_arc(const int diffs[16], int threshold, int consecutivePixels) {
    // Nhân đôi mảng 16 phần tử thành 32 phần tử để dễ dàng duyệt vòng tròn
    int extendedDiffs[32];
    for (int i = 0; i < 16; ++i) {
        extendedDiffs[i] = diffs[i];
        extendedDiffs[i + 16] = diffs[i];
    }

    // Kiểm tra chuỗi pixel sáng hơn (diff > threshold)
    int countBright = 0;
    for (int i = 0; i < 16 + consecutivePixels - 1; ++i) {
        if (extendedDiffs[i] > threshold) {
            countBright++;
            if (countBright >= consecutivePixels) return true;
        } else {
            countBright = 0;
        }
    }

    // Kiểm tra chuỗi pixel tối hơn (diff < -threshold)
    int countDark = 0;
    for (int i = 0; i < 16 + consecutivePixels - 1; ++i) {
        if (extendedDiffs[i] < -threshold) {
            countDark++;
            if (countDark >= consecutivePixels) return true;
        } else {
            countDark = 0;
        }
    }

    return false;
}

/**
 * @brief Helper tính điểm phản hồi (FAST score) cho một pixel góc đã xác nhận.
 * Điểm score là giá trị chênh lệch lớn nhất của cung tròn liên tiếp vượt ngưỡng.
 */
static inline float V0_FAST_calculate_corner_score(const int diffs[16], int threshold, int consecutivePixels) {
    int extendedDiffs[32];
    for (int i = 0; i < 16; ++i) {
        extendedDiffs[i] = diffs[i];
        extendedDiffs[i + 16] = diffs[i];
    }

    float maxScore = 0.0f;

    // Tính điểm cho các cung sáng hơn
    for (int start = 0; start < 16; ++start) {
        bool valid = true;
        float currentScore = 0.0f;
        for (int k = 0; k < consecutivePixels; ++k) {
            int d = extendedDiffs[start + k];
            if (d <= threshold) {
                valid = false;
                break;
            }
            currentScore += static_cast<float>(d - threshold);
        }
        if (valid && currentScore > maxScore) {
            maxScore = currentScore;
        }
    }

    // Tính điểm cho các cung tối hơn
    for (int start = 0; start < 16; ++start) {
        bool valid = true;
        float currentScore = 0.0f;
        for (int k = 0; k < consecutivePixels; ++k) {
            int d = extendedDiffs[start + k];
            if (d >= -threshold) {
                valid = false;
                break;
            }
            currentScore += static_cast<float>(-d - threshold);
        }
        if (valid && currentScore > maxScore) {
            maxScore = currentScore;
        }
    }

    return maxScore;
}


// =========================================================================
// Triển khai 5 hàm con của V0FASTController (tương ứng 5 bước FAST)
// =========================================================================

// Bước 1: Kiểm tra nhanh 4 điểm cực (1, 5, 9, 13)
std::vector<std::pair<int, int>> V0FASTController::V0_keypoint_detection_FAST_filter_candidates(
    const GrayImage& image,
    int threshold
) const {
    std::vector<std::pair<int, int>> candidates;
    int w = image.getWidth();
    int h = image.getHeight();
    if (w < 7 || h < 7) return candidates;

    candidates.reserve(static_cast<std::size_t>(w * h / 20));

    // Vòng tròn có bán kính 3 nên biên an toàn là [3, w - 4] và [3, h - 4]
    for (int y = 3; y < h - 3; ++y) {
        for (int x = 3; x < w - 3; ++x) {
            int centerVal = image.at(x, y);

            // Đọc 4 điểm cực: 1 (y-3), 9 (y+3), 5 (x+3), 13 (x-3)
            int p1  = image.at(x, y - 3);
            int p9  = image.at(x, y + 3);
            int p5  = image.at(x + 3, y);
            int p13 = image.at(x - 3, y);

            int d1  = p1  - centerVal;
            int d9  = p9  - centerVal;
            int d5  = p5  - centerVal;
            int d13 = p13 - centerVal;

            int countBright = (d1 > threshold) + (d9 > threshold) + (d5 > threshold) + (d13 > threshold);
            int countDark   = (d1 < -threshold) + (d9 < -threshold) + (d5 < -threshold) + (d13 < -threshold);

            // Điều kiện cần: có ít nhất 3 trong 4 điểm cực sáng hơn hoặc tối hơn ngưỡng
            if (countBright >= 3 || countDark >= 3) {
                candidates.emplace_back(x, y);
            }
        }
    }

    return candidates;
}

// Bước 2: Kiểm tra toàn bộ đường tròn 16 điểm Bresenham
std::vector<std::pair<int, int>> V0FASTController::V0_keypoint_detection_FAST_test_circle(
    const GrayImage& image,
    const std::vector<std::pair<int, int>>& candidates,
    int threshold,
    int consecutivePixels
) const {
    std::vector<std::pair<int, int>> confirmedCorners;
    confirmedCorners.reserve(candidates.size());

    int diffs[16];

    for (const auto& pt : candidates) {
        int x = pt.first;
        int y = pt.second;
        int centerVal = image.at(x, y);

        // Đọc đầy đủ 16 pixel trên đường tròn
        for (int i = 0; i < 16; ++i) {
            int cx = x + V0_FAST_CIRCLE_OFFSETS[i][0];
            int cy = y + V0_FAST_CIRCLE_OFFSETS[i][1];
            diffs[i] = image.at(cx, cy) - centerVal;
        }

        // Kiểm tra cung liên tục >= consecutivePixels
        if (V0_FAST_check_continuous_arc(diffs, threshold, consecutivePixels)) {
            confirmedCorners.emplace_back(x, y);
        }
    }

    return confirmedCorners;
}

// Bước 3: Tính điểm số / độ phản hồi (FAST response score)
std::vector<Keypoint> V0FASTController::V0_keypoint_detection_FAST_compute_scores(
    const GrayImage& image,
    const std::vector<std::pair<int, int>>& corners,
    int threshold
) const {
    std::vector<Keypoint> keypointsWithScores;
    keypointsWithScores.reserve(corners.size());

    int diffs[16];
    int consecutive = m_config.consecutive_pixels > 0 ? m_config.consecutive_pixels : 9;

    for (const auto& pt : corners) {
        int x = pt.first;
        int y = pt.second;
        int centerVal = image.at(x, y);

        for (int i = 0; i < 16; ++i) {
            int cx = x + V0_FAST_CIRCLE_OFFSETS[i][0];
            int cy = y + V0_FAST_CIRCLE_OFFSETS[i][1];
            diffs[i] = image.at(cx, cy) - centerVal;
        }

        float score = V0_FAST_calculate_corner_score(diffs, threshold, consecutive);
        keypointsWithScores.emplace_back(
            static_cast<float>(x),
            static_cast<float>(y),
            score,
            7.0f,  // Size (đường kính lân cận)
            -1.0f, // Angle
            0      // Octave
        );
    }

    return keypointsWithScores;
}

// Bước 4: Khử cực đại địa phương (Non-Maximum Suppression)
std::vector<Keypoint> V0FASTController::V0_keypoint_detection_FAST_non_max_suppression(
    const GrayImage& image,
    const std::vector<Keypoint>& cornersWithScores,
    int nmsRadius
) const {
    if (cornersWithScores.empty()) return {};

    int w = image.getWidth();
    int h = image.getHeight();
    if (w <= 0 || h <= 0) return {};

    int r = nmsRadius > 0 ? nmsRadius : 1;

    // Tạo bản đồ phản hồi score 2 chiều
    std::vector<std::vector<float>> scoreMap(h, std::vector<float>(w, 0.0f));
    for (const auto& kp : cornersWithScores) {
        int kx = static_cast<int>(kp.x);
        int ky = static_cast<int>(kp.y);
        if (kx >= 0 && kx < w && ky >= 0 && ky < h) {
            scoreMap[ky][kx] = kp.response;
        }
    }

    std::vector<Keypoint> nmsKeypoints;
    nmsKeypoints.reserve(cornersWithScores.size() / 2);

    for (const auto& kp : cornersWithScores) {
        int kx = static_cast<int>(kp.x);
        int ky = static_cast<int>(kp.y);
        float currentScore = scoreMap[ky][kx];

        bool isLocalMax = true;

        for (int dy = -r; dy <= r && isLocalMax; ++dy) {
            int ny = ky + dy;
            if (ny < 0 || ny >= h) continue;

            for (int dx = -r; dx <= r; ++dx) {
                int nx = kx + dx;
                if (nx < 0 || nx >= w) continue;
                if (dx == 0 && dy == 0) continue;

                float neighborScore = scoreMap[ny][nx];
                if (neighborScore > currentScore) {
                    isLocalMax = false;
                    break;
                }
                // Tie-breaking nếu điểm số bằng nhau để tránh trùng lặp
                if (neighborScore == currentScore && neighborScore > 0.0f) {
                    if (ny < ky || (ny == ky && nx < kx)) {
                        isLocalMax = false;
                        break;
                    }
                }
            }
        }

        if (isLocalMax) {
            nmsKeypoints.push_back(kp);
        }
    }

    return nmsKeypoints;
}

// Bước 5: Sắp xếp theo response và chọn lọc Top-K keypoints
std::vector<Keypoint> V0FASTController::V0_keypoint_detection_FAST_select_top_k(
    const std::vector<Keypoint>& keypoints,
    int maxKeypoints
) const {
    if (maxKeypoints <= 0 || static_cast<int>(keypoints.size()) <= maxKeypoints) {
        return keypoints;
    }

    std::vector<Keypoint> sortedKeypoints = keypoints;
    std::partial_sort(
        sortedKeypoints.begin(),
        sortedKeypoints.begin() + maxKeypoints,
        sortedKeypoints.end(),
        [](const Keypoint& a, const Keypoint& b) {
            return a.response > b.response; // Điểm phản hồi cao hơn đứng trước
        }
    );

    sortedKeypoints.resize(static_cast<std::size_t>(maxKeypoints));
    return sortedKeypoints;
}

