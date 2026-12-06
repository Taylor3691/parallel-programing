/**
 * @file V0-mactching.hpp
 * @brief Khai báo giao diện Stage 4 (V0 CPU): so khớp đặc trưng Brute-Force Hamming, MatchingConfig và Match.
 * @authors Hoàng Ngọc (23120146), Lê Đức Thành (23120165)
 * @date 2026-10-26
 * @history
 *   - 2026-10-17 | Hoàng Ngọc (23120146): Khởi tạo class/struct Stage 4 Brute-Force Hamming Matching.
 *   - 2026-10-24 | Hoàng Ngọc (23120146): Hoàn thiện giao diện controller và đo thời gian Stage 4.
 *   - 2026-10-26 | Lê Đức Thành (23120165): Chuẩn hóa metadata tác giả và mô tả đầu file.
 */

#pragma once

#include "service.hpp"
#include "data.hpp"
#include "V0-BRIEF.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

/**
 * @struct MatchingConfig
 * @brief Cấu hình tham số điều khiển thuật toán Feature Matching (Brute-Force Hamming).
 */
struct MatchingConfig {
    int max_hamming_distance = 256;    ///< Ngưỡng khoảng cách Hamming tối đa (loại bỏ match nếu distance > max_dist)
    float ratio_threshold = 0.75f;     ///< Ngưỡng tỉ lệ khoảng cách theo Lowe ratio test (best / second_best <= ratio_threshold)
    bool cross_check = false;          ///< Cờ bật kiểm tra tương hỗ (Mutual Nearest Neighbor / Cross-check)
    bool sort_by_distance = true;      ///< Cờ sắp xếp danh sách kết quả theo khoảng cách Hamming tăng dần
};

/**
 * @struct Match
 * @brief Biểu diễn một cặp keypoint tương ứng giữa hai ảnh A và B.
 */
struct Match {
    std::size_t index_a = 0;           ///< Chỉ số descriptor trong tập ảnh A (Query)
    std::size_t index_b = 0;           ///< Chỉ số descriptor trong tập ảnh B (Train/Candidate)
    int distance = 0;                  ///< Khoảng cách Hamming (số bit khác nhau trong đoạn [0, 256])
    float ratio = 0.0f;                ///< Tỉ lệ khoảng cách Lowe ratio (best_dist / second_best_dist)
};

/**
 * @struct Stage4Timing
 * @brief Thời gian thực thi chi tiết của các bước trong Stage 4 Matching (đơn vị: milliseconds).
 */
struct Stage4Timing {
    double validation_ms = 0.0;        ///< Thời gian kiểm tra và xác thực dữ liệu đầu vào
    double hamming_ms = 0.0;           ///< Thời gian tính toán khoảng cách Hamming giữa các cặp descriptor
    double search_ms = 0.0;            ///< Thời gian tìm kiếm láng giềng gần nhất (Nearest Neighbor Search)
    double filtering_ms = 0.0;         ///< Thời gian lọc ứng viên (ngưỡng khoảng cách, ratio test, cross-check)
    double total_ms = 0.0;             ///< Tổng thời gian xử lý toàn bộ Stage 4
};

/**
 * @class Stage4Input
 * @brief Đóng gói dữ liệu đầu vào cho Stage 4 (tập DescribedKeypoint từ hai ảnh A và B).
 */
class Stage4Input : public Input {
public:
    std::vector<DescribedKeypoint> descriptors_a;  ///< Danh sách descriptor trích xuất từ ảnh A
    std::vector<DescribedKeypoint> descriptors_b;  ///< Danh sách descriptor trích xuất từ ảnh B
    std::string image_id_a;                        ///< Định danh ảnh A
    std::string image_id_b;                        ///< Định danh ảnh B

public:
    Stage4Input();
    Stage4Input(
        const std::vector<DescribedKeypoint>& desc_a,
        const std::vector<DescribedKeypoint>& desc_b,
        const std::string& id_a = "",
        const std::string& id_b = ""
    );
    Stage4Input(
        const Stage3Output& output_a,
        const Stage3Output& output_b,
        const std::string& id_a = "",
        const std::string& id_b = ""
    );
    ~Stage4Input() override = default;

    std::string getType() const override;
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

    bool empty() const;
    std::size_t sizeA() const { return descriptors_a.size(); }
    std::size_t sizeB() const { return descriptors_b.size(); }
};

/**
 * @class Stage4Output
 * @brief Đóng gói kết quả đầu ra của Stage 4 Matching.
 */
class Stage4Output : public Output {
public:
    std::vector<Match> matches;        ///< Danh sách các cặp match hợp lệ
    Stage4Timing timing;               ///< Thông tin thời gian chi tiết
    std::size_t query_count = 0;       ///< Tổng số descriptor truy vấn (từ ảnh A)
    std::size_t candidate_count = 0;   ///< Tổng số descriptor ứng viên (từ ảnh B)
    std::size_t rejected_count = 0;    ///< Số lượng ứng viên bị loại bỏ bởi các bộ lọc

public:
    Stage4Output();
    ~Stage4Output() override = default;

    std::string getType() const override;
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

    std::size_t getMatchCount() const { return matches.size(); }
    bool saveToCsv(const std::string& filepath) const;
    bool saveToJson(const std::string& filepath) const;
};

// =========================================================================
// Matching Algorithm Helper Functions
// =========================================================================

/**
 * @brief Tính khoảng cách Hamming (số lượng bit khác nhau) giữa hai BRIEF descriptor 256-bit.
 *
 * @param descriptor_a Descriptor của điểm ảnh thứ nhất (256-bit)
 * @param descriptor_b Descriptor của điểm ảnh thứ hai (256-bit)
 * @return int Khoảng cách Hamming nằm trong đoạn [0, 256]
 */
int V0__matching_hamming_distance(
    const BriefDescriptor& descriptor_a,
    const BriefDescriptor& descriptor_b
);

/**
 * @brief Cập nhật hai ứng viên có khoảng cách Hamming nhỏ nhất (láng giềng tốt nhất và tốt thứ hai).
 *
 * @param candidate_index Chỉ số của descriptor ứng viên đang xét trong tập B
 * @param distance Khoảng cách Hamming từ query descriptor tới ứng viên này
 * @param best_index Tham chiếu chỉ số ứng viên tốt nhất (khoảng cách nhỏ nhất)
 * @param best_distance Tham chiếu khoảng cách của ứng viên tốt nhất
 * @param second_best_index Tham chiếu chỉ số ứng viên tốt thứ hai
 * @param second_best_distance Tham chiếu khoảng cách của ứng viên tốt thứ hai
 */
void V0__matching_update_best_candidates(
    std::size_t candidate_index,
    int distance,
    std::size_t& best_index,
    int& best_distance,
    std::size_t& second_best_index,
    int& second_best_distance
);

/**
 * @brief Kiểm tra xem khoảng cách tốt nhất có thỏa mãn ngưỡng khoảng cách Hamming tuyệt đối hay không.
 *
 * @param best_distance Khoảng cách Hamming nhỏ nhất tìm được
 * @param config Cấu hình matching chứa max_hamming_distance
 * @return true nếu best_distance <= config.max_hamming_distance
 */
bool V0__matching_pass_distance_threshold(
    int best_distance,
    const MatchingConfig& config
);

/**
 * @brief Kiểm tra ứng viên thông qua kiểm định tỉ lệ khoảng cách (Lowe's Ratio Test).
 * Thỏa mãn nếu: best_distance <= ratio_threshold * second_best_distance.
 *
 * @param best_distance Khoảng cách của ứng viên tốt nhất
 * @param second_best_distance Khoảng cách của ứng viên tốt thứ hai
 * @param config Cấu hình matching chứa ratio_threshold
 * @return true nếu vượt qua kiểm định tỉ lệ khoảng cách
 */
bool V0__matching_pass_ratio_test(
    int best_distance,
    int second_best_distance,
    const MatchingConfig& config
);

/**
 * @brief Tạo đối tượng Match hoàn chỉnh từ chỉ số và khoảng cách hai ứng viên tốt nhất.
 *
 * @param index_a Chỉ số descriptor trong ảnh A (Query)
 * @param index_b Chỉ số descriptor trong ảnh B (Train)
 * @param best_distance Khoảng cách Hamming nhỏ nhất
 * @param second_best_distance Khoảng cách Hamming tốt thứ hai (dùng để tính ratio)
 * @return Match Đối tượng Match được khởi tạo đầy đủ thông tin
 */
Match V0__matching_create_match(
    std::size_t index_a,
    std::size_t index_b,
    int best_distance,
    int second_best_distance
);

/**
 * @brief Xác thực tính hợp lệ của một kết quả match đối với dữ liệu đầu vào.
 *
 * @param match Cặp match cần kiểm tra
 * @param input Dữ liệu Stage4Input đầu vào
 * @return true nếu các chỉ số và khoảng cách nằm trong phạm vi hợp lệ
 */
bool V0__matching_validate_match(
    const Match& match,
    const Stage4Input& input
);

/**
 * @brief Thực thi thuật toán Brute-Force Matching toàn diện giữa hai tập descriptor.
 * Hỗ trợ lọc theo khoảng cách, Lowe ratio test, Cross-check tương hỗ và sắp xếp khoảng cách.
 *
 * @param input Dữ liệu đầu vào chứa hai tập descriptor của ảnh A và B
 * @param config Cấu hình tham số matching
 * @return Stage4Output Kết quả chứa danh sách các match hợp lệ và thống kê thời gian
 */
Stage4Output V0__matching_brute_force(
    const Stage4Input& input,
    const MatchingConfig& config
);

// =========================================================================
// Stage 4 Service Controller
// =========================================================================

/**
 * @class V0BruteMatchingController
 * @brief Controller điều phối thực thi Stage 4 Feature Matching theo chuẩn Service.
 */
class V0BruteMatchingController : public Service {
public:
    explicit V0BruteMatchingController(MatchingConfig config = {});
    ~V0BruteMatchingController() override = default;

    Output* execute(const Input* input) const override;
    std::string getName() const override;
    double getExecutionTime() const override;

    // Các hàm thực thi Stage 4 có kiểu tường minh (typed)
    Stage4Output V0_match(const Stage4Input& input);
    Stage4Output V0_match(const Stage4Input& input, const MatchingConfig& config);

    // Getters & Setters cấu hình
    const MatchingConfig& getConfig() const { return config_; }
    void setConfig(const MatchingConfig& config) { config_ = config; }

    // Quản lý đo đạc thời gian chi tiết
    const Stage4Timing& getTiming() const;
    double getTotalTime() const;
    double getValidationTime() const;
    double getHammingTime() const;
    double getSearchTime() const;
    double getFilteringTime() const;
    void resetTiming();

private:
    MatchingConfig config_;
    mutable Stage4Timing timing_;
    mutable double execution_time_ms_ = 0.0;

    void validateConfig() const;
    void validateInput(const Stage4Input& input) const;
    void appendMatch(Stage4Output& output, const Match& match) const;
};
