#include "../include/V0-mactching.hpp"

// Mô tả: Cập nhật ứng viên tốt nhất và tốt thứ hai.
// Input: Index, distance của ứng viên và trạng thái hiện tại.
// Output: Các giá trị best/second-best được cập nhật.
void V0__matching_update_best_candidates(
	std::size_t candidate_index,
	int distance,
	std::size_t& best_index,
	int& best_distance,
	std::size_t& second_best_index,
	int& second_best_distance
);

// Mô tả: Kiểm tra ngưỡng khoảng cách tuyệt đối.
// Input: Best distance và MatchingConfig.
// Output: True nếu distance đạt ngưỡng.
bool V0__matching_pass_distance_threshold(
	int best_distance,
	const MatchingConfig& config
);

// Mô tả: Kiểm tra Lowe ratio test.
// Input: Best distance, second-best distance và MatchingConfig.
// Output: True nếu ratio đạt ngưỡng.
bool V0__matching_pass_ratio_test(
	int best_distance,
	int second_best_distance,
	const MatchingConfig& config
);

// Mô tả: Tạo record match từ hai index descriptor.
// Input: Hai index và best/second-best distance.
// Output: Một đối tượng Match.
Match V0__matching_create_match(
	std::size_t index_a,
	std::size_t index_b,
	int best_distance,
	int second_best_distance
);

// Mô tả: Kiểm tra match có hợp lệ với input hay không.
// Input: Match và Stage4Input.
// Output: True nếu index và distance hợp lệ.
bool V0__matching_validate_match(
	const Match& match,
	const Stage4Input& input
);

// Mô tả: Điều phối brute-force matching giữa hai tập descriptor.
// Input: Stage4Input và MatchingConfig.
// Output: Stage4Output chứa match và timing.
Stage4Output V0__matching_brute_force(
	const Stage4Input& input,
	const MatchingConfig& config
);
