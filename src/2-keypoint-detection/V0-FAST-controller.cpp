/**
 * @file V0-FAST-controller.cpp
 * @brief Service controller orchestrating Stage 2 FAST keypoint detection.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-FAST.hpp"

#include <chrono>

// ==========================================
// Constructors & Destructor
// ==========================================

V0FASTController::V0FASTController() = default;

V0FASTController::V0FASTController(const FASTConfig& config)
    : m_config(config) {
}

V0FASTController::~V0FASTController() = default;


// ==========================================
// Quản lý cấu hình (Config)
// ==========================================

const FASTConfig& V0FASTController::getConfig() const {
    return m_config;
}

void V0FASTController::setConfig(const FASTConfig& config) {
    m_config = config;
}

void V0FASTController::setThreshold(int threshold) {
    m_config.threshold = threshold;
}

void V0FASTController::setConsecutivePixels(int consecutivePixels) {
    m_config.consecutive_pixels = consecutivePixels;
}

void V0FASTController::setUseNMS(bool useNms) {
    m_config.use_nms = useNms;
}

void V0FASTController::setMaxKeypoints(int maxKeypoints) {
    m_config.max_keypoints = maxKeypoints;
}


// ==========================================
// Quản lý & truy vấn thời gian thực thi (Timing)
// ==========================================

const FASTTiming& V0FASTController::getTiming() const {
    return m_timing;
}

void V0FASTController::setTiming(const FASTTiming& timing) {
    m_timing = timing;
}

double V0FASTController::getStageTotalTime() const {
    return m_timing.stage_total_time_ms;
}

double V0FASTController::getAlgorithmTime() const {
    return m_timing.fast_algorithm_time_ms;
}

double V0FASTController::getCandidateFilterTime() const {
    return m_timing.candidate_filter_time_ms;
}

double V0FASTController::getCircleTestTime() const {
    return m_timing.circle_test_time_ms;
}

double V0FASTController::getScoreCalculationTime() const {
    return m_timing.score_calculation_time_ms;
}

double V0FASTController::getNmsTime() const {
    return m_timing.nms_time_ms;
}

double V0FASTController::getTopKSelectionTime() const {
    return m_timing.topk_selection_time_ms;
}

void V0FASTController::resetTiming() {
    m_timing = FASTTiming{};
}


// ==========================================
// Các hàm khuôn mẫu kế thừa từ Service
// ==========================================

std::string V0FASTController::getName() const {
    return "V0FASTController";
}

double V0FASTController::getExecutionTime() const {
    return getStageTotalTime();
}

Output* V0FASTController::execute(const Input* input) const {
    if (!input) return nullptr;
    const auto* stage2Input = dynamic_cast<const Stage2Input*>(input);
    if (!stage2Input) return nullptr;

    auto* nonConstThis = const_cast<V0FASTController*>(this);
    Stage2Output result = nonConstThis->V0_keypoint_detection_FAST(*stage2Input);
    return new Stage2Output(result);
}


// ==========================================
// Hàm điều phối chạy thuật toán chính của Stage 2 (V0 FAST)
// ==========================================

Stage2Output V0FASTController::V0_keypoint_detection_FAST(const Stage2Input& input) {
    return V0_keypoint_detection_FAST(input, m_config);
}

Stage2Output V0FASTController::V0_keypoint_detection_FAST(const Stage2Input& input, const FASTConfig& config) {
    auto stageStart = std::chrono::high_resolution_clock::now();

    if (input.empty()) {
        auto stageEnd = std::chrono::high_resolution_clock::now();
        double stage_ms = std::chrono::duration<double, std::milli>(stageEnd - stageStart).count();
        m_timing.stage_total_time_ms += stage_ms;
        return Stage2Output({}, input.getImage(), input.getImageId());
    }

    const GrayImage& gray = input.getImage();
    auto algoStart = std::chrono::high_resolution_clock::now();

    // Bước 1: Kiểm tra nhanh 4 điểm cực (1, 5, 9, 13) để lọc ứng viên
    auto t1_start = std::chrono::high_resolution_clock::now();
    auto candidates = V0_keypoint_detection_FAST_filter_candidates(gray, config.threshold);
    auto t1_end = std::chrono::high_resolution_clock::now();
    double t1_ms = std::chrono::duration<double, std::milli>(t1_end - t1_start).count();
    m_timing.candidate_filter_time_ms += t1_ms;

    // Bước 2: Kiểm tra toàn bộ vòng tròn 16 pixel Bresenham
    auto t2_start = std::chrono::high_resolution_clock::now();
    auto corners = V0_keypoint_detection_FAST_test_circle(
        gray, candidates, config.threshold, config.consecutive_pixels
    );
    auto t2_end = std::chrono::high_resolution_clock::now();
    double t2_ms = std::chrono::duration<double, std::milli>(t2_end - t2_start).count();
    m_timing.circle_test_time_ms += t2_ms;

    // Bước 3: Tính điểm phản hồi (FAST response score)
    auto t3_start = std::chrono::high_resolution_clock::now();
    auto keypoints = V0_keypoint_detection_FAST_compute_scores(gray, corners, config.threshold);
    auto t3_end = std::chrono::high_resolution_clock::now();
    double t3_ms = std::chrono::duration<double, std::milli>(t3_end - t3_start).count();
    m_timing.score_calculation_time_ms += t3_ms;

    // Bước 4: Khử cực đại địa phương (NMS) nếu được cấu hình bật
    if (config.use_nms) {
        auto t4_start = std::chrono::high_resolution_clock::now();
        keypoints = V0_keypoint_detection_FAST_non_max_suppression(gray, keypoints, config.nms_radius);
        auto t4_end = std::chrono::high_resolution_clock::now();
        double t4_ms = std::chrono::duration<double, std::milli>(t4_end - t4_start).count();
        m_timing.nms_time_ms += t4_ms;
    }

    // Bước 5: Giới hạn số lượng Top-K keypoints có response cao nhất
    if (config.max_keypoints > 0 && static_cast<int>(keypoints.size()) > config.max_keypoints) {
        auto t5_start = std::chrono::high_resolution_clock::now();
        keypoints = V0_keypoint_detection_FAST_select_top_k(keypoints, config.max_keypoints);
        auto t5_end = std::chrono::high_resolution_clock::now();
        double t5_ms = std::chrono::duration<double, std::milli>(t5_end - t5_start).count();
        m_timing.topk_selection_time_ms += t5_ms;
    }

    auto algoEnd = std::chrono::high_resolution_clock::now();
    double algo_ms = std::chrono::duration<double, std::milli>(algoEnd - algoStart).count();
    m_timing.fast_algorithm_time_ms += algo_ms;

    // Đóng gói dữ liệu kết quả Output
    Stage2Output output(keypoints, gray, input.getImageId());

    auto stageEnd = std::chrono::high_resolution_clock::now();
    double stage_ms = std::chrono::duration<double, std::milli>(stageEnd - stageStart).count();
    m_timing.stage_total_time_ms += stage_ms;

    return output;
}

