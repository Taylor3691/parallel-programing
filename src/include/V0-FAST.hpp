/**
 * @file V0-FAST.hpp
 * @brief Khai báo giao diện Stage 2 (V0 CPU): phát hiện góc FAST-9, FASTConfig và Keypoint.
 * @authors Hoàng Ngọc (23120146), Lê Đức Thành (23120165)
 * @date 2026-10-26
 * @history
 *   - 2026-10-24 | Hoàng Ngọc (23120146): Định nghĩa `FASTConfig`, `Keypoint`, `Stage2Input`, `Stage2Output` và `V0FASTController`.
 *   - 2026-10-26 | Lê Đức Thành (23120165): Chuẩn hóa metadata tác giả và mô tả đầu file.
 */

#pragma once

#include "V0-preprocessing.hpp"
#include "service.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// =========================================================================
// 1. CẤU TRÚC ĐIỂM ĐẶC TRƯNG (KEYPOINT) VÀ CẤU HÌNH THUẬT TOÁN (CONFIG)
// =========================================================================

/**
 * @struct Keypoint
 * @brief Đại diện cho một điểm đặc trưng được phát hiện trên ảnh.
 */
struct Keypoint {
    float x = 0.0f;         ///< Tọa độ X (cột) trên ảnh
    float y = 0.0f;         ///< Tọa độ Y (hàng) trên ảnh
    float response = 0.0f;  ///< Độ mạnh / điểm số góc (FAST score)
    float size = 7.0f;      ///< Kích thước lân cận (mặc định 7 pixel đường kính)
    float angle = -1.0f;    ///< Hướng của keypoint (-1 nếu chưa tính hướng)
    int octave = 0;         ///< Tầng kim tự tháp ảnh (scale space)
    float scale = 1.0f;     ///< Hệ số tỉ lệ (tương thích Stage 3)
    std::string image_id;   ///< Định danh ảnh (tương thích Stage 3)

    Keypoint();
    Keypoint(float x, float y, float response = 0.0f, float size = 7.0f, float angle = -1.0f, int octave = 0);
    Keypoint(float x, float y, float response, float scale, float angle, const std::string& imageId);
};

/**
 * @struct FASTConfig
 * @brief Cấu hình tham số điều khiển thuật toán FAST.
 */
struct FASTConfig {
    int threshold = 20;             ///< Ngưỡng chênh lệch cường độ sáng (|I_p - I_c| > threshold)
    int consecutive_pixels = 9;     ///< Số pixel liên tiếp tối thiểu trên đường tròn 16 điểm (FAST-9 là 9, FAST-12 là 12)
    bool use_nms = true;            ///< Cờ bật/tắt khử cực đại địa phương (Non-Maximum Suppression)
    int nms_radius = 3;             ///< Bán kính cửa sổ khử cực đại địa phương (mặc định 3x3)
    int max_keypoints = 5000;       ///< Số lượng keypoints tối đa giữ lại (-1 nếu không giới hạn)
};

/**
 * @struct FASTTiming
 * @brief Chứa các thành phần thời gian chi tiết của thuật toán FAST và toàn bộ Stage 2 (cộng dồn ms).
 */
struct FASTTiming {
    // -------------------------------------------------------------
    // Thời gian từng bước cụ thể của thuật toán FAST (cộng dồn)
    // -------------------------------------------------------------
    double candidate_filter_time_ms = 0.0;  ///< Bước 1: Kiểm tra nhanh 4 điểm cực (1, 5, 9, 13) để lọc ứng viên
    double circle_test_time_ms = 0.0;        ///< Bước 2: Kiểm tra toàn bộ vòng tròn 16 pixel Bresenham
    double score_calculation_time_ms = 0.0;  ///< Bước 3: Tính điểm số / độ phản hồi góc (FAST response score)
    double nms_time_ms = 0.0;                ///< Bước 4: Khử cực đại địa phương (Non-Maximum Suppression)
    double topk_selection_time_ms = 0.0;     ///< Bước 5: Sắp xếp và chọn lọc Top-K keypoints tốt nhất

    // -------------------------------------------------------------
    // Thời gian tổng của riêng thuật toán FAST (cộng dồn)
    // -------------------------------------------------------------
    double fast_algorithm_time_ms = 0.0;     ///< Tổng thời gian thực thi thuật toán FAST (tổng các bước 1 -> 5)

    // -------------------------------------------------------------
    // Thời gian xử lý toàn bộ Stage 2 (cộng dồn)
    // -------------------------------------------------------------
    double stage_total_time_ms = 0.0;        ///< Tổng thời gian xử lý toàn bộ Stage 2 (chuẩn bị dữ liệu + FAST + đóng gói output)
};


// =========================================================================
// 2. CLASS INPUT STAGE 2 (Stage2Input)
// =========================================================================

/**
 * @class Stage2Input
 * @brief Đóng gói dữ liệu đầu vào cho Stage 2 (ảnh grayscale/blurred kế thừa từ Stage 1).
 */
class Stage2Input : public Input {
public:
    // Constructors & Destructor
    Stage2Input();
    explicit Stage2Input(const Stage1Output& stage1Output);
    explicit Stage2Input(const GrayImage& grayImage, const std::string& imageId = "");
    explicit Stage2Input(const std::string& imagePath, const std::string& imageId = "");
    ~Stage2Input() override;

    // Getters & Setters
    const GrayImage& getImage() const;
    void setImage(const GrayImage& image);
    const std::string& getImageId() const;
    void setImageId(const std::string& imageId);

    int getWidth() const;
    int getHeight() const;
    bool empty() const;

public:
    // Các hàm khuôn mẫu (Override từ Object/Input)
    std::string getType() const override;
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

    // Lưu ảnh input ra file
    bool save(const std::string& filePath) const;

private:
    GrayImage m_image;
    std::string m_imageId;
};


// =========================================================================
// 3. CLASS OUTPUT STAGE 2 (Stage2Output)
// =========================================================================

/**
 * @class Stage2Output
 * @brief Đóng gói kết quả đầu ra của Stage 2 (danh sách keypoints và ảnh nguồn).
 */
class Stage2Output : public Output {
public:
    // Constructors & Destructor
    Stage2Output();
    explicit Stage2Output(const std::vector<Keypoint>& keypoints, const std::string& imageId = "");
    Stage2Output(const std::vector<Keypoint>& keypoints, const GrayImage& sourceImage, const std::string& imageId = "");
    ~Stage2Output() override;

    // Getters & Setters
    const std::vector<Keypoint>& getKeypoints() const;
    void setKeypoints(const std::vector<Keypoint>& keypoints);
    std::size_t getKeypointCount() const;

    const std::string& getImageId() const;
    void setImageId(const std::string& imageId);

    const GrayImage& getSourceImage() const;
    void setSourceImage(const GrayImage& image);

public:
    // Các hàm khuôn mẫu (Override từ Object/Output)
    std::string getType() const override;
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

    // Các hàm xuất / lưu dữ liệu ra đĩa
    bool save(const std::string& filePath) const;
    bool saveKeypointsToText(const std::string& filePath) const;
    bool saveVisualization(const std::string& filePath) const;

private:
    std::vector<Keypoint> m_keypoints;
    GrayImage m_sourceImage;
    std::string m_imageId;
};


// =========================================================================
// 4. CLASS CONTROLLER STAGE 2 (V0FASTController)
// =========================================================================

/**
 * @class V0FASTController
 * @brief Điều khiển và thực thi thuật toán FAST (V0 tuần tự trên CPU), kế thừa từ Service.
 */
class V0FASTController : public Service {
public:
    // ==========================================
    // Constructors & Destructor
    // ==========================================
    V0FASTController();
    explicit V0FASTController(const FASTConfig& config);
    ~V0FASTController() override;

    // ==========================================
    // Quản lý cấu hình
    // ==========================================
    const FASTConfig& getConfig() const;
    void setConfig(const FASTConfig& config);
    void setThreshold(int threshold);
    void setConsecutivePixels(int consecutivePixels);
    void setUseNMS(bool useNms);
    void setMaxKeypoints(int maxKeypoints);

    // ==========================================
    // Quản lý & truy vấn thời gian thực thi (Timing)
    // ==========================================
    const FASTTiming& getTiming() const;
    void setTiming(const FASTTiming& timing);

    double getStageTotalTime() const;         ///< Thời gian xử lý toàn bộ Stage 2
    double getAlgorithmTime() const;          ///< Thời gian chạy toàn bộ thuật toán FAST
    double getCandidateFilterTime() const;    ///< Thời gian bước 1: Lọc ứng viên nhanh
    double getCircleTestTime() const;         ///< Thời gian bước 2: Kiểm tra đường tròn 16 pixel
    double getScoreCalculationTime() const;   ///< Thời gian bước 3: Tính điểm số FAST score
    double getNmsTime() const;                ///< Thời gian bước 4: Khử cực đại địa phương NMS
    double getTopKSelectionTime() const;      ///< Thời gian bước 5: Chọn lọc Top-K keypoints
    void resetTiming();

public:
    // ==========================================
    // Các hàm khuôn mẫu kế thừa từ Service
    // ==========================================
    Output* execute(const Input* input) const override;
    std::string getName() const override;
    double getExecutionTime() const override;

    // ==========================================
    // Hàm chạy thuật toán chính của Stage 2 (V0 FAST)
    // ==========================================
    Stage2Output V0_keypoint_detection_FAST(const Stage2Input& input);
    Stage2Output V0_keypoint_detection_FAST(const Stage2Input& input, const FASTConfig& config);

    // ==========================================
    // Các hàm con chia nhỏ từng bước trong thuật toán FAST
    // ==========================================

    /**
     * @brief Bước 1: Kiểm tra nhanh 4 điểm cực (pixel 1, 5, 9, 13 trên vòng tròn bán kính 3).
     * @return Danh sách tọa độ (x, y) các pixel vượt qua kiểm tra ban đầu.
     */
    std::vector<std::pair<int, int>> V0_keypoint_detection_FAST_filter_candidates(
        const GrayImage& image,
        int threshold
    ) const;

    /**
     * @brief Bước 2: Kiểm tra toàn bộ đường tròn 16 điểm Bresenham bán kính 3.
     * @return Danh sách tọa độ (x, y) các pixel được xác nhận là corner (có >= N điểm liên tiếp).
     */
    std::vector<std::pair<int, int>> V0_keypoint_detection_FAST_test_circle(
        const GrayImage& image,
        const std::vector<std::pair<int, int>>& candidates,
        int threshold,
        int consecutivePixels
    ) const;

    /**
     * @brief Bước 3: Tính điểm số / độ phản hồi (FAST response score) cho các corner.
     * @return Danh sách Keypoint kèm điểm response.
     */
    std::vector<Keypoint> V0_keypoint_detection_FAST_compute_scores(
        const GrayImage& image,
        const std::vector<std::pair<int, int>>& corners,
        int threshold
    ) const;

    /**
     * @brief Bước 4: Khử cực đại địa phương (Non-Maximum Suppression) trên lưới lân cận.
     * @return Danh sách Keypoint đã được lọc bỏ các điểm lân cận yếu hơn.
     */
    std::vector<Keypoint> V0_keypoint_detection_FAST_non_max_suppression(
        const GrayImage& image,
        const std::vector<Keypoint>& cornersWithScores,
        int nmsRadius
    ) const;

    /**
     * @brief Bước 5: Sắp xếp theo response và giữ lại tối đa K điểm tốt nhất.
     * @return Danh sách Top-K Keypoint.
     */
    std::vector<Keypoint> V0_keypoint_detection_FAST_select_top_k(
        const std::vector<Keypoint>& keypoints,
        int maxKeypoints
    ) const;

private:
    FASTConfig m_config;                  ///< Cấu hình tham số FAST
    mutable FASTTiming m_timing;          ///< Bộ nhớ đo và cộng dồn thời gian
};
