#pragma once

#include "service.h"
#include "V0-BRIEF.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct MatchingConfig {
	int max_hamming_distance = 256;
	float ratio_threshold = 0.75F;
	bool cross_check = false;
	bool sort_by_distance = false;
};

struct Stage4Input : public Input {
	std::vector<DescribedKeypoint> descriptors_a;
	std::vector<DescribedKeypoint> descriptors_b;
	std::string image_id_a;
	std::string image_id_b;

	// Mô tả: Trả về tên kiểu dữ liệu của input Stage 4.
	// Input: Đối tượng Stage4Input hiện tại.
	// Output: Chuỗi tên kiểu dữ liệu.
	std::string getType() const override;
	// Mô tả: Tạo thông tin tóm tắt cho input matching.
	// Input: Ảnh và danh sách descriptor của hai phía.
	// Output: Chuỗi thông tin mô tả input.
	std::string printInfo() const override;
	// Mô tả: Tạo một bản sao độc lập của input.
	// Input: Đối tượng Stage4Input hiện tại.
	// Output: Con trỏ tới bản sao Object mới.
	Object* clone() const override;
	// Mô tả: Xóa dữ liệu input hiện tại.
	// Input: Đối tượng Stage4Input hiện tại.
	// Output: Input ở trạng thái rỗng.
	void clear() const override;
};

struct Match {
	std::size_t index_a = 0;
	std::size_t index_b = 0;
	int distance = 0;
	float ratio = 0.0F;
};

struct Stage4Timing {
	double validation_ms = 0.0;
	double hamming_ms = 0.0;
	double search_ms = 0.0;
	double filtering_ms = 0.0;
	double total_ms = 0.0;
};

struct Stage4Output : public Output {
	std::vector<Match> matches;
	Stage4Timing timing;
	std::size_t query_count = 0;
	std::size_t candidate_count = 0;
	std::size_t rejected_count = 0;

	// Mô tả: Trả về tên kiểu dữ liệu của output Stage 4.
	// Input: Đối tượng Stage4Output hiện tại.
	// Output: Chuỗi tên kiểu dữ liệu.
	std::string getType() const override;
	// Mô tả: Tạo thông tin tóm tắt kết quả matching.
	// Input: Danh sách match và timing hiện tại.
	// Output: Chuỗi thông tin mô tả output.
	std::string printInfo() const override;
	// Mô tả: Tạo một bản sao độc lập của output.
	// Input: Đối tượng Stage4Output hiện tại.
	// Output: Con trỏ tới bản sao Object mới.
	Object* clone() const override;
	// Mô tả: Xóa dữ liệu output hiện tại.
	// Input: Đối tượng Stage4Output hiện tại.
	// Output: Output ở trạng thái rỗng.
	void clear() const override;
};

// Mô tả: Tính số bit khác nhau giữa hai descriptor BRIEF.
// Input: Hai descriptor 256 bit của ảnh A và ảnh B.
// Output: Khoảng cách Hamming trong miền [0, 256].
int V0__matching_hamming_distance(
	const BriefDescriptor& descriptor_a,
	const BriefDescriptor& descriptor_b
);

// Mô tả: Cập nhật hai ứng viên có khoảng cách nhỏ nhất.
// Input: Index và distance của ứng viên cùng trạng thái hiện tại.
// Output: Best và second-best candidate được cập nhật qua reference.
void V0__matching_update_best_candidates(
	std::size_t candidate_index,
	int distance,
	std::size_t& best_index,
	int& best_distance,
	std::size_t& second_best_index,
	int& second_best_distance
);

// Mô tả: Kiểm tra ứng viên theo ngưỡng khoảng cách tuyệt đối.
// Input: Khoảng cách tốt nhất và cấu hình matching.
// Output: True nếu ứng viên đạt ngưỡng.
bool V0__matching_pass_distance_threshold(
	int best_distance,
	const MatchingConfig& config
);

// Mô tả: Kiểm tra ứng viên bằng Lowe ratio test.
// Input: Best distance, second-best distance và cấu hình.
// Output: True nếu ứng viên đạt ratio test.
bool V0__matching_pass_ratio_test(
	int best_distance,
	int second_best_distance,
	const MatchingConfig& config
);

// Mô tả: Tạo một record match từ hai index và khoảng cách.
// Input: Index hai descriptor, best distance và second-best distance.
// Output: Một đối tượng Match.
Match V0__matching_create_match(
	std::size_t index_a,
	std::size_t index_b,
	int best_distance,
	int second_best_distance
);

// Mô tả: Kiểm tra tính hợp lệ của một match.
// Input: Match cần kiểm tra và hai danh sách descriptor.
// Output: True nếu index và distance hợp lệ.
bool V0__matching_validate_match(
	const Match& match,
	const Stage4Input& input
);

// Mô tả: Thực hiện brute-force matching cho toàn bộ descriptor.
// Input: Hai tập descriptor và cấu hình matching.
// Output: Stage4Output chứa các match hợp lệ và timing.
Stage4Output V0__matching_brute_force(
	const Stage4Input& input,
	const MatchingConfig& config
);

class V0BruteMatchingController : public Service {
public:
	// Mô tả: Khởi tạo controller với cấu hình matching.
	// Input: Cấu hình ngưỡng Hamming và ratio test.
	// Output: Một controller Stage 4 đã được cấu hình.
	explicit V0BruteMatchingController(MatchingConfig config = {});

	// Mô tả: Thực thi Stage 4 qua interface Service.
	// Input: Con trỏ Input chứa Stage4Input.
	// Output: Con trỏ Output chứa Stage4Output được cấp phát động.
	Output* execute(const Input* input) const override;

	// Mô tả: Trả về tên service matching.
	// Input: Không có dữ liệu runtime.
	// Output: Chuỗi tên controller.
	std::string getName() const override;

	// Mô tả: Trả về thời gian chạy gần nhất.
	// Input: Không có dữ liệu runtime.
	// Output: Thời gian thực thi tính bằng milliseconds.
	double getExecutionTime() const override;

private:
	MatchingConfig config_;
	double execution_time_ms_ = 0.0;

	// Mô tả: Kiểm tra các tham số cấu hình matching.
	// Input: MatchingConfig của controller.
	// Output: Cấu hình hợp lệ hoặc báo lỗi.
	void validateConfig() const;

	// Mô tả: Kiểm tra hai danh sách descriptor đầu vào.
	// Input: Stage4Input chứa descriptor của ảnh A và B.
	// Output: Input hợp lệ hoặc báo lỗi.
	void validateInput(const Stage4Input& input) const;

	// Mô tả: Thêm một match hợp lệ vào output.
	// Input: Stage4Output và Match cần thêm.
	// Output: Output được cập nhật thêm một match.
	void appendMatch(Stage4Output& output, const Match& match) const;
};

