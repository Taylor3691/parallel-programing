/**
 * @file V0-warping-blending.hpp
 * @brief Khai báo giao diện Stage 6 (V0 CPU): biến đổi phối cảnh ngược (Inverse Warping) và Feather Blending.
 * @authors Hoàng Minh Trung (23122014), Lê Đức Thành (23120165)
 * @date 2026-10-26
 * @history
 *   - 2026-10-25 | Hoàng Minh Trung (23122014): Khởi tạo giao diện Stage 6 V0 Warping & Feather Blending.
 *   - 2026-10-26 | Lê Đức Thành (23120165): Chuẩn hóa metadata tác giả và mô tả đầu file.
 */

#pragma once

#include "V0-homography.hpp"
#include "image.hpp"

#include <cstddef>
#include <string>

/**
 * @struct WarpingBlendingConfig
 * @brief Cấu hình giới hạn bộ nhớ cho bước warping và blending trên CPU.
 */
struct WarpingBlendingConfig {
    // Số pixel canvas tối đa, kiểm tra trước khi cấp phát các ảnh trung gian.
    std::size_t max_canvas_pixels = 32000000;
};

/**
 * @struct Stage6Timing
 * @brief Thời gian từng bước Stage 6, đơn vị milliseconds; không gồm đọc/ghi file.
 */
struct Stage6Timing {
    // Kiểm tra input, tính phạm vi canvas và phép tịnh tiến tọa độ.
    double canvas_ms = 0.0;

    // Cấp phát ảnh/mask và inverse warping hai ảnh bằng nội suy bilinear.
    double warping_ms = 0.0;

    // Tính trọng số khoảng cách và trộn màu theo feather blending.
    double blending_ms = 0.0;

    // Tổng thời gian thực thi Stage 6.
    double total_ms = 0.0;
};

/**
 * @class Stage6Input
 * @brief Hai ảnh màu RGB gốc và homography ánh xạ ảnh B về hệ tọa độ ảnh A.
 * Ảnh grayscale của Stage 1 chỉ phục vụ tìm đặc trưng; panorama dùng ảnh màu.
 */
class Stage6Input : public Input {
public:
    // Ảnh tham chiếu A, ba kênh RGB uint8 trong miền [0, 255].
    ColorImage image_a;

    // Ảnh nguồn B cần được biến đổi để căn chỉnh với ảnh A.
    ColorImage image_b;

    // Quy ước tọa độ đồng nhất: p_A ~ H * p_B.
    HomographyMatrix homography;

public:
    Stage6Input() = default;

    /**
     * @brief Khởi tạo từ hai ảnh màu và ma trận homography được cung cấp trực tiếp.
     * @param a Ảnh tham chiếu A.
     * @param b Ảnh nguồn B.
     * @param h Homography ánh xạ B sang A; được kiểm tra khi xử lý Stage 6.
     */
    Stage6Input(const ColorImage& a, const ColorImage& b, const HomographyMatrix& h);

    /**
     * @brief Nhận kết quả Stage 5 để nối pipeline homography với warping/blending.
     * @param a Ảnh màu gốc A.
     * @param b Ảnh màu gốc B.
     * @param result Kết quả RANSAC, phải có ít nhất bốn inlier.
     * @throws std::invalid_argument Nếu Stage 5 không đủ inlier để ghép ảnh.
     */
    Stage6Input(const ColorImage& a, const ColorImage& b, const Stage5Output& result);

    // Giao diện chung của đối tượng Input: định danh, mô tả, sao chép và xóa dữ liệu.
    std::string getType() const override { return "Stage6Input"; }
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;
};

/**
 * @class Stage6Output
 * @brief Panorama và dữ liệu trung gian trên canvas chung của hai ảnh.
 * Giữ lại ảnh warp/mask để kiểm thử và trực quan hóa kết quả.
 */
class Stage6Output : public Output {
public:
    // Hai ảnh màu sau khi đưa về cùng kích thước và hệ tọa độ canvas.
    ColorImage warped_a;
    ColorImage warped_b;

    // Mask nhị phân: 255 là pixel hợp lệ, 0 là vùng không có dữ liệu.
    GrayImage mask_a;
    GrayImage mask_b;

    // Ảnh panorama sau feather blending; rỗng nếu mới chạy riêng bước warp.
    ColorImage panorama;

    // Ma trận T đưa tọa độ trong hệ A sang chỉ số canvas không âm.
    HomographyMatrix translation;

    // Tọa độ gốc canvas trong hệ A; T dịch theo (-origin_x, -origin_y).
    int origin_x = 0;
    int origin_y = 0;

    // Thời gian riêng của lần xử lý tạo ra output này.
    Stage6Timing timing;

public:
    // Giao diện chung của đối tượng Output.
    std::string getType() const override { return "Stage6Output"; }
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

    /**
     * @brief Lưu thông tin phiên bản, kích thước canvas, phép tịnh tiến và timing.
     * @param path Đường dẫn file JSON; thư mục cha phải tồn tại.
     * @return true nếu ghi file thành công, false nếu mở hoặc ghi file thất bại.
     */
    bool saveToJson(const std::string& path) const;
};

// =========================================================================
// Warping and Blending Algorithm Helper Functions
// =========================================================================

/**
 * @brief Kiểm tra input, tính canvas chung và inverse warping cả hai ảnh.
 * Tọa độ nguồn được lấy mẫu bằng bilinear; pixel ngoài ảnh có mask bằng 0.
 * @param input Hai ảnh màu và homography B sang A.
 * @param config Giới hạn số pixel canvas trước khi cấp phát.
 * @return Stage6Output Chứa ảnh warp, mask, phép tịnh tiến và timing; chưa có panorama.
 * @throws std::invalid_argument Nếu ảnh/H không hợp lệ, H đi qua vô cực hoặc canvas quá lớn.
 */
Stage6Output V0__warping_blending_warp(
    const Stage6Input& input,
    const WarpingBlendingConfig& config = {}
);

/**
 * @brief Trộn hai ảnh warp bằng trọng số khoảng cách Manhattan tới biên vùng hợp lệ.
 * Vùng chỉ có một ảnh giữ nguyên màu; vùng không có dữ liệu giữ màu đen.
 * @param a Ảnh A trên canvas chung.
 * @param b Ảnh B trên canvas chung.
 * @param mask_a Mask 0/255 của ảnh A; pixel đen có mask 255 vẫn hợp lệ.
 * @param mask_b Mask 0/255 của ảnh B, cùng kích thước canvas.
 * @return ColorImage Panorama RGB sau feather blending.
 * @throws std::invalid_argument Nếu bộ đệm, kích thước ảnh hoặc mask không hợp lệ.
 */
ColorImage V0__warping_blending_feather(
    const ColorImage& a,
    const ColorImage& b,
    const GrayImage& mask_a,
    const GrayImage& mask_b
);

/**
 * @brief Chạy trọn Stage 6 tuần tự: tính canvas, warp, feather blend và đo thời gian.
 * @param input Dữ liệu đầu vào Stage 6.
 * @param config Cấu hình giới hạn canvas.
 * @return Stage6Output Panorama cùng ảnh trung gian và timing chi tiết.
 */
Stage6Output V0__warping_blending_process(
    const Stage6Input& input,
    const WarpingBlendingConfig& config = {}
);

// =========================================================================
// Stage 6 Service Controller
// =========================================================================

/**
 * @class V0WarpingBlendingController
 * @brief Điều phối Stage 6 theo giao diện Service và cộng dồn timing qua các lần chạy.
 */
class V0WarpingBlendingController : public Service {
public:
    /**
     * @brief Khởi tạo controller; max_canvas_pixels phải lớn hơn 0.
     */
    explicit V0WarpingBlendingController(WarpingBlendingConfig config = {});

    /**
     * @brief Thực thi qua Service; từ chối con trỏ null hoặc Input sai kiểu.
     * @param input Con trỏ đến Stage6Input.
     * @return Output* Stage6Output mới; bên gọi chịu trách nhiệm giải phóng bộ nhớ.
     */
    Output* execute(const Input* input) const override;

    // Tên dịch vụ và thời gian của lần chạy thành công gần nhất.
    std::string getName() const override;
    double getExecutionTime() const override;

    /**
     * @brief Chạy Stage 6 qua giao diện có kiểu tường minh và cập nhật timing controller.
     * @param input Hai ảnh màu và homography.
     * @return Stage6Output Kết quả riêng của lần chạy này.
     */
    Stage6Output V0_warping_blending(const Stage6Input& input) const;

    // Truy cập cấu hình hiện tại và thời gian cộng dồn từ lúc khởi tạo/reset.
    const WarpingBlendingConfig& getConfig() const { return config_; }
    const Stage6Timing& getTiming() const { return timing_; }
    double getTotalTime() const { return timing_.total_ms; }

    // Đặt lại timing cộng dồn và thời gian lần chạy gần nhất về 0.
    void resetTiming();

private:
    // Cấu hình dùng cho mọi lần thực thi của controller.
    WarpingBlendingConfig config_;

    // Cho phép execute() const cập nhật số liệu đo theo giao diện Service chung.
    mutable Stage6Timing timing_;
    mutable double execution_time_ms_ = 0.0;
};
