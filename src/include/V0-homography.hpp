#pragma once

#include "data.hpp"
#include "service.hpp"
#include "V0-mactching.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

/**
 * @brief 2D Point coordinate in pixel space.
 */
struct Point2D {
    float x = 0.0f;
    float y = 0.0f;

    Point2D() = default;
    Point2D(float xCoord, float yCoord) : x(xCoord), y(yCoord) {}
    Point2D(const Keypoint& kp) : x(kp.x), y(kp.y) {}
};

/**
 * @brief A matched pair of 2D coordinates between image A and image B.
 * Mapping convention: p_A ~ H * p_B (Image B maps into Image A frame).
 */
struct PointCorrespondence {
    Point2D pt_a; // Target point in Image A
    Point2D pt_b; // Source point in Image B

    PointCorrespondence() = default;
    PointCorrespondence(const Point2D& a, const Point2D& b) : pt_a(a), pt_b(b) {}
};

/**
 * @brief Configuration parameters for Stage 5 RANSAC Homography Estimation.
 */
struct HomographyConfig {
    int max_iterations = 1000;       // Maximum RANSAC trials
    double inlier_threshold = 3.0;   // Inlier reprojection error threshold in pixels
    uint32_t seed = 42;              // Deterministic seed for sample generation
};

// =========================================================================
// Homography Configuration I/O (load / save)
// =========================================================================

/**
 * @brief Load Homography stage configuration from an INI file.
 */
HomographyConfig load_homography_config(const std::string& path);

/**
 * @brief Save Homography stage configuration to an INI file.
 */
bool save_homography_config(const std::string& path, const HomographyConfig& config);

/**
 * @brief 3x3 Projective Homography Matrix representation (double precision).
 * Memory layout is row-major:
 * [ h00, h01, h02 ]   data[0], data[1], data[2]
 * [ h10, h11, h12 ]   data[3], data[4], data[5]
 * [ h20, h21, h22 ]   data[6], data[7], data[8]
 */
struct HomographyMatrix {
    std::array<double, 9> data = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };

    double at(int r, int c) const { return data[r * 3 + c]; }
    double& at(int r, int c) { return data[r * 3 + c]; }

    /**
     * @brief Project a 2D point pt = [x, y]^T via H: p' = H * [x, y, 1]^T.
     */
    Point2D project(const Point2D& pt) const {
        double wx = data[0] * pt.x + data[1] * pt.y + data[2];
        double wy = data[3] * pt.x + data[4] * pt.y + data[5];
        double w  = data[6] * pt.x + data[7] * pt.y + data[8];
        if (std::abs(w) < 1e-12) return Point2D{0.0f, 0.0f};
        return Point2D{static_cast<float>(wx / w), static_cast<float>(wy / w)};
    }

    /**
     * @brief Normalize matrix so that data[8] (h22) is equal to 1.0 (if non-zero).
     */
    void normalize() {
        if (std::abs(data[8]) > 1e-12) {
            double s = 1.0 / data[8];
            for (auto& v : data) v *= s;
        }
    }

    /**
     * @brief Compute the analytic 3x3 inverse matrix H^-1.
     */
    HomographyMatrix inverse() const {
        HomographyMatrix inv;
        double det = data[0] * (data[4] * data[8] - data[5] * data[7]) -
                     data[1] * (data[3] * data[8] - data[5] * data[6]) +
                     data[2] * (data[3] * data[7] - data[4] * data[6]);

        if (std::abs(det) < 1e-14) {
            return inv; // Return identity if singular
        }

        double invdet = 1.0 / det;
        inv.data[0] = (data[4] * data[8] - data[5] * data[7]) * invdet;
        inv.data[1] = (data[2] * data[7] - data[1] * data[8]) * invdet;
        inv.data[2] = (data[1] * data[5] - data[2] * data[4]) * invdet;

        inv.data[3] = (data[5] * data[6] - data[3] * data[8]) * invdet;
        inv.data[4] = (data[0] * data[8] - data[2] * data[6]) * invdet;
        inv.data[5] = (data[2] * data[3] - data[0] * data[5]) * invdet;

        inv.data[6] = (data[3] * data[7] - data[4] * data[6]) * invdet;
        inv.data[7] = (data[1] * data[6] - data[0] * data[7]) * invdet;
        inv.data[8] = (data[0] * data[4] - data[1] * data[3]) * invdet;

        inv.normalize();
        return inv;
    }
};

/**
 * @brief Input payload for Stage 5 Homography Estimation.
 * Chứa danh sách các cặp tọa độ tương ứng (PointCorrespondence).
 * Tương thích linh hoạt với cả dữ liệu thủ công lẫn kết quả matching từ Stage 4.
 */
class Stage5Input : public Input {
public:
    std::vector<PointCorrespondence> correspondences;
    std::string image_id_a;
    std::string image_id_b;
    int width_a = 0;
    int height_a = 0;
    int width_b = 0;
    int height_b = 0;

public:
    Stage5Input();
    Stage5Input(
        const std::vector<PointCorrespondence>& corrs,
        const std::string& id_a = "",
        const std::string& id_b = "",
        int w_a = 0, int h_a = 0,
        int w_b = 0, int h_b = 0
    );

    // Constructor tích hợp nhận trực tiếp Stage4Input và Stage4Output từ Stage 4
    Stage5Input(const Stage4Input& stage4Input, const Stage4Output& stage4Output);

    // Constructor tích hợp từ danh sách Match và DescribedKeypoint của Stage 4
    Stage5Input(
        const std::vector<Match>& matches,
        const std::vector<DescribedKeypoint>& desc_a,
        const std::vector<DescribedKeypoint>& desc_b,
        const std::string& id_a = "",
        const std::string& id_b = ""
    );

    ~Stage5Input() override = default;

    std::string getType() const override { return "Stage5Input"; }
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

    bool empty() const { return correspondences.empty(); }
    std::size_t size() const { return correspondences.size(); }
};

/**
 * @brief Detailed timing breakdown of Stage 5 processing steps (in milliseconds).
 */
struct Stage5Timing {
    double sampling_ms = 0.0;
    double dlt_solve_ms = 0.0;
    double evaluation_ms = 0.0;
    double total_ms = 0.0;
};

/**
 * @brief Output container for Stage 5 Homography Estimation.
 */
class Stage5Output : public Output {
public:
    HomographyMatrix homography;
    std::vector<int> inlier_indices;
    int total_matches = 0;
    int inlier_count = 0;
    double inlier_ratio = 0.0;
    double avg_inlier_error = 0.0;
    int iterations_used = 0;
    Stage5Timing timing;

public:
    Stage5Output() = default;
    ~Stage5Output() override = default;

    std::string getType() const override { return "Stage5Output"; }
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

    bool saveToJson(const std::string& filepath) const;
    bool saveToCsv(const std::string& filepath) const;
};

// =========================================================================
// RANSAC Algorithm Step Functions
// =========================================================================

/**
 * @brief Step 1: Validate input correspondences.
 */
bool V0__homography_validate_input(const Stage5Input& input);

/**
 * @brief Step 2: Deterministically sample 4 distinct indices in [0, total_points - 1].
 */
std::array<int, 4> V0__homography_sample_4_points(int total_points, uint32_t& rng_state);

/**
 * @brief Step 3: Check whether three 2D points are collinear (area of triangle < eps).
 */
bool V0__homography_check_collinear(const Point2D& p1, const Point2D& p2, const Point2D& p3, double eps = 1e-4);

/**
 * @brief Step 3: Check whether any 3 of the 4 sampled correspondences are collinear in either image.
 */
bool V0__homography_check_subset_collinear(
    const std::vector<PointCorrespondence>& correspondences,
    const std::array<int, 4>& indices
);

/**
 * @brief Step 4: Solve 4-point DLT linear system (8x8 with h22 = 1) via Gaussian elimination with partial pivoting.
 */
bool V0__homography_solve_4pt_dlt(
    const std::vector<PointCorrespondence>& correspondences,
    const std::array<int, 4>& indices,
    HomographyMatrix& out_H
);

/**
 * @brief Step 5: Compute Euclidean reprojection transfer error || pt_a - H * pt_b ||_2.
 */
double V0__homography_compute_error(const HomographyMatrix& H, const PointCorrespondence& corr);

/**
 * @brief Step 6: Count inliers agreeing with H within threshold and calculate average inlier error.
 */
int V0__homography_count_inliers(
    const HomographyMatrix& H,
    const std::vector<PointCorrespondence>& correspondences,
    double threshold,
    std::vector<int>& out_inliers,
    double& out_avg_error
);

/**
 * @brief Step 7: Top-level RANSAC orchestrator loop for homography estimation.
 */
Stage5Output V0__homography_RANSAC(
    const Stage5Input& input,
    const HomographyConfig& config
);

/**
 * @brief Overload tương thích nhận trực tiếp Stage4Input và Stage4Output từ Stage 4.
 */
Stage5Output V0__homography_RANSAC(
    const Stage4Input& stage4Input,
    const Stage4Output& stage4Output,
    const HomographyConfig& config
);

// =========================================================================
// Stage 5 Service Controller
// =========================================================================

/**
 * @brief Pipeline service wrapper for Stage 5 Homography Estimation.
 */
class V0HomographyController : public Service {
public:
    explicit V0HomographyController(HomographyConfig config = {});
    ~V0HomographyController() override = default;

    Output* execute(const Input* input) const override;
    std::string getName() const override;
    double getExecutionTime() const override;

    // Các hàm thực thi Stage 5 nhận Stage5Input
    Stage5Output V0_estimate_homography(const Stage5Input& input);
    Stage5Output V0_estimate_homography(const Stage5Input& input, const HomographyConfig& config);

    // Các hàm thực thi Stage 5 nhận trực tiếp kết quả Stage 4
    Stage5Output V0_estimate_homography(const Stage4Input& stage4Input, const Stage4Output& stage4Output);
    Stage5Output V0_estimate_homography(const Stage4Input& stage4Input, const Stage4Output& stage4Output, const HomographyConfig& config);

    const HomographyConfig& getConfig() const { return config_; }
    void setConfig(const HomographyConfig& config) { config_ = config; }

    // Quản lý đo đạc thời gian chi tiết
    const Stage5Timing& getTiming() const;
    double getTotalTime() const;
    double getSamplingTime() const;
    double getDltSolveTime() const;
    double getEvaluationTime() const;
    void resetTiming();

private:
    HomographyConfig config_;
    mutable Stage5Timing timing_;
    mutable double execution_time_ms_ = 0.0;

    void validateConfig() const;
    void validateInput(const Stage5Input& input) const;
};
