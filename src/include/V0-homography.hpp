/**
 * @file V0-homography.hpp
 * @brief Khai báo giao diện Stage 5 (V0 CPU): ước lượng Homography bằng RANSAC + Normalized 4-Point DLT.
 * @authors Lê Đức Thành (23120165), Hoàng Ngọc (23120146)
 * @date 2026-10-26
 * @history
 *   - 2026-10-23 | Lê Đức Thành (23120165): Khởi tạo giao diện Stage 5 RANSAC Homography V0.
 *   - 2026-10-24 | Hoàng Ngọc (23120146): Tích hợp nhận `Stage4Output` và gộp config vào pipeline.
 *   - 2026-10-24 | Lê Đức Thành (23120165): Bổ sung Hartley normalized DLT cho ổn định số học 4K.
 *   - 2026-10-25 | Lê Đức Thành (23120165): Bổ sung kiểm tra hợp lệ cấu hình `V0HomographyController`.
 *   - 2026-10-26 | Lê Đức Thành (23120165): Chuẩn hóa metadata tác giả và mô tả đầu file.
 */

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

// =========================================================================
// 1. CẤU TRÚC DỮ LIỆU TỌA ĐỘ VÀ CẶP ĐIỂM TƯƠNG ỨNG (COORDINATES & CORRESPONDENCES)
// =========================================================================

/**
 * @struct Point2D
 * @brief Đại diện cho tọa độ điểm 2D trên mặt phẳng ảnh trong không gian pixel.
 */
struct Point2D {
    float x = 0.0f;  ///< Tọa độ X (cột) trên mặt phẳng ảnh
    float y = 0.0f;  ///< Tọa độ Y (hàng) trên mặt phẳng ảnh

    Point2D() = default;
    Point2D(float xCoord, float yCoord) : x(xCoord), y(yCoord) {}
    Point2D(const Keypoint& kp) : x(static_cast<float>(kp.x)), y(static_cast<float>(kp.y)) {}
};

/**
 * @struct PointCorrespondence
 * @brief Cặp điểm tọa độ tương ứng được so khớp giữa ảnh A (Target) và ảnh B (Source).
 * Quy ước ánh xạ biến đổi hình học: p_A ~ H * p_B (chiếu ảnh B về hệ tọa độ của ảnh A).
 */
struct PointCorrespondence {
    Point2D pt_a;  ///< Điểm tọa độ mục tiêu trên ảnh A (Target)
    Point2D pt_b;  ///< Điểm tọa độ nguồn trên ảnh B (Source)

    PointCorrespondence() = default;
    PointCorrespondence(const Point2D& a, const Point2D& b) : pt_a(a), pt_b(b) {}
};

// =========================================================================
// 2. CẤU HÌNH VÀ THỜI GIAN THỰC THI STAGE 5 (CONFIG & TIMING)
// =========================================================================

/**
 * @struct HomographyConfig
 * @brief Cấu hình các tham số điều khiển thuật toán RANSAC ước lượng ma trận Homography.
 */
struct HomographyConfig {
    int max_iterations = 1000;       ///< Số vòng lặp RANSAC tối đa để tìm mẫu tốt nhất
    double inlier_threshold = 3.0;   ///< Ngưỡng sai số reprojection tối đa tính bằng pixel để coi là inlier (||p_A - H * p_B|| <= threshold)
    uint32_t seed = 42;              ///< Seed ngẫu nhiên tất định phục vụ tạo mẫu 4 điểm (Linear Congruential Generator)
};

/**
 * @brief Đọc cấu hình Stage 5 Homography từ file định dạng INI.
 * Nếu không mở được file hoặc xảy ra lỗi parse, hàm sẽ fallback về giá trị mặc định.
 *
 * @param path Đường dẫn đến file cấu hình .ini
 * @return HomographyConfig Cấu trúc cấu hình chứa các tham số đã đọc
 */
HomographyConfig load_homography_config(const std::string& path);

/**
 * @brief Lưu cấu hình Stage 5 Homography ra file định dạng INI.
 *
 * @param path Đường dẫn file đích cần lưu
 * @param config Cấu hình cần lưu
 * @return true nếu ghi file thành công, false nếu thất bại
 */
bool save_homography_config(const std::string& path, const HomographyConfig& config);

/**
 * @struct Stage5Timing
 * @brief Lưu trữ thời gian thực thi chi tiết của từng bước trong Stage 5 (đơn vị: milliseconds).
 */
struct Stage5Timing {
    double sampling_ms = 0.0;     ///< Thời gian lấy mẫu ngẫu nhiên 4 điểm và kiểm tra thẳng hàng (Bước 2, 3)
    double dlt_solve_ms = 0.0;    ///< Thời gian giải hệ phương trình tuyến tính 8x8 DLT tìm ma trận H (Bước 4)
    double evaluation_ms = 0.0;   ///< Thời gian tính sai số reprojection và đếm số lượng inlier (Bước 5, 6)
    double total_ms = 0.0;        ///< Tổng thời gian thực thi toàn bộ thuật toán RANSAC và Stage 5
};

// =========================================================================
// 3. MA TRẬN BIẾN ĐỔI PHÉP CHIẾU (HOMOGRAPHY MATRIX 3x3)
// =========================================================================

/**
 * @struct HomographyMatrix
 * @brief Biểu diễn ma trận biến đổi phối cảnh 3x3 (Projective Homography) độ chính xác double.
 * Lưu trữ theo thứ tự hàng (Row-Major):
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

    /**
     * @brief Truy cập phần tử ma trận tại hàng r và cột c (chỉ đọc).
     * @param r Chỉ số hàng [0, 2]
     * @param c Chỉ số cột [0, 2]
     * @return Giá trị double tại vị trí (r, c)
     */
    double at(int r, int c) const { return data[r * 3 + c]; }

    /**
     * @brief Truy cập tham chiếu phần tử ma trận tại hàng r và cột c (cho phép ghi).
     * @param r Chỉ số hàng [0, 2]
     * @return Tham chiếu double& tại vị trí (r, c)
     */
    double& at(int r, int c) { return data[r * 3 + c]; }

    /**
     * @brief Chiếu một điểm 2D qua ma trận Homography: p' = H * [x, y, 1]^T rồi chuẩn hóa tọa độ đồng nhất.
     * @param pt Điểm nguồn 2D cần chiếu
     * @return Point2D Điểm kết quả sau khi chiếu và chia cho w
     */
    Point2D project(const Point2D& pt) const {
        double wx = data[0] * pt.x + data[1] * pt.y + data[2];
        double wy = data[3] * pt.x + data[4] * pt.y + data[5];
        double w  = data[6] * pt.x + data[7] * pt.y + data[8];
        if (std::abs(w) < 1e-12) return Point2D{0.0f, 0.0f};
        return Point2D{static_cast<float>(wx / w), static_cast<float>(wy / w)};
    }

    /**
     * @brief 3x3 matrix multiplication: C = A * B.
     */
    HomographyMatrix operator*(const HomographyMatrix& other) const {
        HomographyMatrix res;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                res.at(r, c) = at(r, 0) * other.at(0, c) +
                               at(r, 1) * other.at(1, c) +
                               at(r, 2) * other.at(2, c);
            }
        }
        return res;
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
     * @brief Tính ma trận nghịch đảo giải tích 3x3 (H^-1).
     * @return HomographyMatrix Ma trận nghịch đảo (trả về ma trận đơn vị nếu suy biến)
     */
    HomographyMatrix inverse() const {
        HomographyMatrix inv;
        double det = data[0] * (data[4] * data[8] - data[5] * data[7]) -
                     data[1] * (data[3] * data[8] - data[5] * data[6]) +
                     data[2] * (data[3] * data[7] - data[4] * data[6]);

        if (std::abs(det) < 1e-14) {
            return inv; // Trả về ma trận đơn vị nếu ma trận suy biến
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

// =========================================================================
// 4. LỚP ĐẦU VÀO VÀ ĐẦU RA STAGE 5 (INPUT / OUTPUT PAYLOAD)
// =========================================================================

/**
 * @class Stage5Input
 * @brief Đóng gói dữ liệu đầu vào cho Stage 5 Homography Estimation.
 * Chứa danh sách các cặp tọa độ tương ứng (PointCorrespondence).
 * Hỗ trợ chuyển đổi tự động từ kết quả so khớp của Stage 4 (Stage4Input, Stage4Output).
 */
class Stage5Input : public Input {
public:
    std::vector<PointCorrespondence> correspondences; ///< Danh sách các cặp điểm tương ứng
    std::string image_id_a;                           ///< Định danh ảnh A (Target)
    std::string image_id_b;                           ///< Định danh ảnh B (Source)
    int width_a = 0;                                  ///< Chiều rộng ảnh A (pixel)
    int height_a = 0;                                 ///< Chiều cao ảnh A (pixel)
    int width_b = 0;                                  ///< Chiều rộng ảnh B (pixel)
    int height_b = 0;                                 ///< Chiều cao ảnh B (pixel)

public:
    /**
     * @brief Khởi tạo đối tượng Stage5Input rỗng mặc định.
     */
    Stage5Input();

    /**
     * @brief Khởi tạo Stage5Input từ danh sách các cặp điểm PointCorrespondence có sẵn.
     * @param corrs Danh sách các cặp điểm tương ứng
     * @param id_a Định danh ảnh A
     * @param id_b Định danh ảnh B
     * @param w_a Chiều rộng ảnh A
     * @param h_a Chiều cao ảnh A
     * @param w_b Chiều rộng ảnh B
     * @param h_b Chiều cao ảnh B
     */
    Stage5Input(
        const std::vector<PointCorrespondence>& corrs,
        const std::string& id_a = "",
        const std::string& id_b = "",
        int w_a = 0, int h_a = 0,
        int w_b = 0, int h_b = 0
    );

    /**
     * @brief Constructor chuyển đổi tích hợp nhận trực tiếp Stage4Input và Stage4Output từ Stage 4.
     * Tự động trích xuất tọa độ từ descriptors_a và descriptors_b dựa theo danh sách matches.
     * @param stage4Input Dữ liệu đầu vào của Stage 4 (chứa danh sách DescribedKeypoint của ảnh A và B)
     * @param stage4Output Kết quả đầu ra của Stage 4 (chứa danh sách Match hợp lệ)
     */
    Stage5Input(const Stage4Input& stage4Input, const Stage4Output& stage4Output);

    /**
     * @brief Constructor chuyển đổi từ danh sách Match và DescribedKeypoint của Stage 4.
     * @param matches Danh sách cặp match
     * @param desc_a Danh sách DescribedKeypoint ảnh A
     * @param desc_b Danh sách DescribedKeypoint ảnh B
     * @param id_a Định danh ảnh A
     * @param id_b Định danh ảnh B
     */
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

    /**
     * @brief Kiểm tra danh sách điểm tương ứng có rỗng hay không.
     * @return true nếu rỗng, false nếu có dữ liệu
     */
    bool empty() const { return correspondences.empty(); }

    /**
     * @brief Lấy số lượng cặp điểm tương ứng hiện có.
     * @return Số lượng phần tử trong vector correspondences
     */
    std::size_t size() const { return correspondences.size(); }
};

/**
 * @class Stage5Output
 * @brief Đóng gói kết quả đầu ra của Stage 5 Homography Estimation.
 * Chứa ma trận Homography ước lượng được, danh sách chỉ số inliers, thống kê và thời gian chi tiết.
 */
class Stage5Output : public Output {
public:
    HomographyMatrix homography;       ///< Ma trận Homography 3x3 ước lượng tốt nhất
    std::vector<int> inlier_indices;   ///< Danh sách chỉ số của các cặp điểm thỏa mãn (inliers)
    int total_matches = 0;             ///< Tổng số cặp điểm đầu vào đưa vào ước lượng
    int inlier_count = 0;              ///< Số lượng cặp điểm inliers tìm được
    double inlier_ratio = 0.0;         ///< Tỉ lệ inliers (inlier_count / total_matches)
    double avg_inlier_error = 0.0;     ///< Sai số reprojection trung bình trên tập inliers (pixel)
    int iterations_used = 0;           ///< Số vòng lặp RANSAC đã thực hiện
    Stage5Timing timing;               ///< Chi tiết thời gian thực thi từng bước

public:
    Stage5Output() = default;
    ~Stage5Output() override = default;

    std::string getType() const override { return "Stage5Output"; }
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

    /**
     * @brief Xuất kết quả ma trận Homography và thống kê Stage 5 ra file JSON.
     * @param filepath Đường dẫn file JSON cần lưu
     * @return true nếu thành công, false nếu thất bại
     */
    bool saveToJson(const std::string& filepath) const;

    /**
     * @brief Xuất ma trận Homography ra file CSV.
     * @param filepath Đường dẫn file CSV cần lưu
     * @return true nếu thành công, false nếu thất bại
     */
    bool saveToCsv(const std::string& filepath) const;
};

// =========================================================================
// 5. CÁC HÀM BƯỚC CON TRONG THUẬT TOÁN RANSAC (ALGORITHM STEP FUNCTIONS)
// =========================================================================

/**
 * @brief Bước 1: Kiểm tra tính hợp lệ của dữ liệu đầu vào.
 * Đảm bảo có tối thiểu 4 cặp điểm và tọa độ không chứa giá trị NaN hoặc Inf.
 *
 * @param input Dữ liệu đầu vào Stage5Input
 * @return true nếu dữ liệu hợp lệ (>= 4 điểm, hữu hạn), false nếu không hợp lệ
 */
bool V0__homography_validate_input(const Stage5Input& input);

/**
 * @brief Bước 2: Lấy mẫu ngẫu nhiên 4 chỉ số phân biệt không trùng lặp trong đoạn [0, total_points - 1].
 * Sử dụng Linear Congruential Generator tất định để đảm bảo khả năng tái lập kết quả.
 *
 * @param total_points Tổng số lượng điểm tương ứng có sẵn
 * @param rng_state Tham chiếu trạng thái bộ sinh số ngẫu nhiên LCG
 * @return std::array<int, 4> Mảng chứa 4 chỉ số điểm phân biệt
 */
std::array<int, 4> V0__homography_sample_4_points(int total_points, uint32_t& rng_state);

/**
 * @brief Bước 3a: Kiểm tra xem 3 điểm 2D có thẳng hàng hay không thông qua tích có hướng (diện tích tam giác).
 *
 * @param p1 Điểm thứ nhất
 * @param p2 Điểm thứ hai
 * @param p3 Điểm thứ ba
 * @param eps Ngưỡng diện tích tối thiểu coi là thẳng hàng (mặc định 1e-4)
 * @return true nếu 3 điểm thẳng hàng (suy biến), false nếu không thẳng hàng
 */
bool V0__homography_check_collinear(const Point2D& p1, const Point2D& p2, const Point2D& p3, double eps = 1e-4);

/**
 * @brief Bước 3b: Kiểm tra xem có bất kỳ bộ 3 điểm nào trong 4 điểm lấy mẫu bị thẳng hàng trên ảnh A hoặc ảnh B hay không.
 *
 * @param correspondences Danh sách toàn bộ các cặp điểm tương ứng
 * @param indices Mảng 4 chỉ số điểm được lấy mẫu
 * @return true nếu xuất hiện trường hợp suy biến (thẳng hàng), false nếu hợp lệ
 */
bool V0__homography_check_subset_collinear(
    const std::vector<PointCorrespondence>& correspondences,
    const std::array<int, 4>& indices
);

/**
 * @brief Compute isotropic Hartley normalization matrix T and its inverse for 4 points.
 * Centers the points at their centroid and scales coordinates so average distance to centroid is sqrt(2).
 *
 * @param pts 4 input points
 * @param out_T Output 3x3 normalization matrix T
 * @param out_inv_T Output 3x3 inverse normalization matrix T^-1
 * @return true if valid, false if points are coincident
 */
bool V0__homography_compute_normalization_matrix(
    const std::array<Point2D, 4>& pts,
    HomographyMatrix& out_T,
    HomographyMatrix& out_inv_T
);

/**
 * @brief Step 4: Solve 4-point Normalized DLT linear system via Gaussian elimination with partial pivoting.
 */
bool V0__homography_solve_4pt_dlt(
    const std::vector<PointCorrespondence>& correspondences,
    const std::array<int, 4>& indices,
    HomographyMatrix& out_H
);

/**
 * @brief Bước 5: Tính sai số reprojection khoảng cách Euclid chuyển đổi || pt_a - H * pt_b ||_2.
 *
 * @param H Ma trận Homography cần đánh giá
 * @param corr Cặp điểm tương ứng (pt_a, pt_b)
 * @return double Khoảng cách sai số hình học tính bằng pixel
 */
double V0__homography_compute_error(const HomographyMatrix& H, const PointCorrespondence& corr);

/**
 * @brief Bước 6: Đếm số lượng điểm đồng thuận (inliers) thỏa mãn sai số reprojection <= threshold và tính sai số trung bình.
 *
 * @param H Ma trận Homography cần đánh giá
 * @param correspondences Danh sách toàn bộ các cặp điểm tương ứng
 * @param threshold Ngưỡng khoảng cách tối đa để được coi là inlier (pixel)
 * @param out_inliers Vector nhận danh sách các chỉ số điểm được phân loại là inlier
 * @param out_avg_error Tham chiếu nhận giá trị sai số reprojection trung bình của tập inlier
 * @return int Tổng số lượng inliers tìm được
 */
int V0__homography_count_inliers(
    const HomographyMatrix& H,
    const std::vector<PointCorrespondence>& correspondences,
    double threshold,
    std::vector<int>& out_inliers,
    double& out_avg_error
);

/**
 * @brief Bước 7: Điều phối viên thuật toán RANSAC cấp cao nhất ước lượng ma trận Homography từ Stage5Input.
 *
 * @param input Dữ liệu đầu vào Stage5Input
 * @param config Cấu hình tham số RANSAC
 * @return Stage5Output Kết quả ước lượng gồm ma trận tốt nhất, danh sách inliers và thời gian chi tiết
 */
Stage5Output V0__homography_RANSAC(
    const Stage5Input& input,
    const HomographyConfig& config
);

/**
 * @brief Overload tương thích nhận trực tiếp Stage4Input và Stage4Output từ Stage 4.
 *
 * @param stage4Input Dữ liệu đầu vào từ Stage 4
 * @param stage4Output Kết quả so khớp từ Stage 4
 * @param config Cấu hình tham số RANSAC
 * @return Stage5Output Kết quả ước lượng Homography
 */
Stage5Output V0__homography_RANSAC(
    const Stage4Input& stage4Input,
    const Stage4Output& stage4Output,
    const HomographyConfig& config
);

// =========================================================================
// 6. BỘ ĐIỀU KHIỂN DỊCH VỤ STAGE 5 (PIPELINE CONTROLLER)
// =========================================================================

/**
 * @class V0HomographyController
 * @brief Bộ điều khiển dịch vụ pipeline cho Stage 5 Homography Estimation (kế thừa từ Service).
 * Hỗ trợ giao diện đa hình polymorphic execute(), quản lý cấu hình và đo đạc thời gian chi tiết.
 */
class V0HomographyController : public Service {
public:
    /**
     * @brief Khởi tạo controller với cấu hình tùy chọn.
     * @param config Cấu hình HomographyConfig (mặc định nếu không truyền)
     */
    explicit V0HomographyController(HomographyConfig config = {});
    ~V0HomographyController() override = default;

    /**
     * @brief Thực thi dịch vụ theo giao diện đa hình Service::execute.
     * @param input Con trỏ Input trỏ đến đối tượng Stage5Input
     * @return Output* Con trỏ đa hình trỏ đến đối tượng Stage5Output mới được cấp phát (người gọi có trách nhiệm giải phóng)
     */
    Output* execute(const Input* input) const override;

    /**
     * @brief Lấy tên định danh của bộ điều khiển dịch vụ.
     * @return std::string Tên định danh "V0HomographyController"
     */
    std::string getName() const override;

    /**
     * @brief Lấy tổng thời gian thực thi của lần chạy gần nhất (milliseconds).
     * @return double Thời gian thực thi tính bằng ms
     */
    double getExecutionTime() const override;

    /**
     * @brief Thực thi ước lượng Homography với dữ liệu Stage5Input và cấu hình mặc định của controller.
     * @param input Dữ liệu đầu vào Stage5Input
     * @return Stage5Output Kết quả ước lượng Homography
     */
    Stage5Output V0_estimate_homography(const Stage5Input& input);

    /**
     * @brief Thực thi ước lượng Homography với dữ liệu Stage5Input và cấu hình ghi đè tùy biến.
     * @param input Dữ liệu đầu vào Stage5Input
     * @param config Cấu hình HomographyConfig tùy biến
     * @return Stage5Output Kết quả ước lượng Homography
     */
    Stage5Output V0_estimate_homography(const Stage5Input& input, const HomographyConfig& config);

    /**
     * @brief Thực thi ước lượng Homography nhận trực tiếp cặp (Stage4Input, Stage4Output) từ Stage 4.
     * @param stage4Input Dữ liệu đầu vào Stage 4
     * @param stage4Output Kết quả so khớp Stage 4
     * @return Stage5Output Kết quả ước lượng Homography
     */
    Stage5Output V0_estimate_homography(const Stage4Input& stage4Input, const Stage4Output& stage4Output);

    /**
     * @brief Thực thi ước lượng Homography nhận trực tiếp cặp Stage 4 với cấu hình tùy biến.
     * @param stage4Input Dữ liệu đầu vào Stage 4
     * @param stage4Output Kết quả so khớp Stage 4
     * @param config Cấu hình HomographyConfig tùy biến
     * @return Stage5Output Kết quả ước lượng Homography
     */
    Stage5Output V0_estimate_homography(const Stage4Input& stage4Input, const Stage4Output& stage4Output, const HomographyConfig& config);

    /**
     * @brief Lấy cấu hình tham số hiện tại của controller.
     * @return const HomographyConfig& Tham chiếu hằng đến cấu hình
     */
    const HomographyConfig& getConfig() const { return config_; }

    /**
     * @brief Cập nhật cấu hình tham số mới cho controller.
     * @param config Cấu hình tham số mới
     */
    void setConfig(const HomographyConfig& config) {
        validateConfig(config);
        config_ = config;
    }

    /**
     * @brief Lấy chi tiết thông tin đo thời gian của tất cả các bước trong lần chạy gần nhất.
     * @return const Stage5Timing& Cấu trúc lưu thời gian từng bước (sampling, DLT, evaluation, total)
     */
    const Stage5Timing& getTiming() const;

    /**
     * @brief Lấy tổng thời gian thực thi Stage 5 (milliseconds).
     * @return double Tổng thời gian tính bằng ms
     */
    double getTotalTime() const;

    /**
     * @brief Lấy thời gian thực thi bước lấy mẫu ngẫu nhiên và kiểm tra thẳng hàng (milliseconds).
     * @return double Thời gian tính bằng ms
     */
    double getSamplingTime() const;

    /**
     * @brief Lấy thời gian giải hệ phương trình DLT 8x8 (milliseconds).
     * @return double Thời gian tính bằng ms
     */
    double getDltSolveTime() const;

    /**
     * @brief Lấy thời gian đánh giá sai số reprojection và đếm inliers (milliseconds).
     * @return double Thời gian tính bằng ms
     */
    double getEvaluationTime() const;

    /**
     * @brief Đặt lại toàn bộ thông số đo thời gian về 0.
     */
    void resetTiming();

private:
    HomographyConfig config_;               ///< Cấu hình tham số mặc định của controller
    mutable Stage5Timing timing_;           ///< Thông số đo thời gian của lần thực thi gần nhất
    mutable double execution_time_ms_ = 0.0;///< Tổng thời gian thực thi dịch vụ (ms)

    void validateConfig(const HomographyConfig& config) const;
    void validateConfig() const;
    void validateInput(const Stage5Input& input) const;
};
