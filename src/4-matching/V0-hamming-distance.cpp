#include "../include/V0-mactching.hpp"

// Mô tả: Tính khoảng cách Hamming giữa hai descriptor BRIEF.
// Input: Hai descriptor 256 bit.
// Output: Số bit khác nhau trong khoảng từ 0 đến 256.
int V0__matching_hamming_distance(
	const BriefDescriptor& descriptor_a,
	const BriefDescriptor& descriptor_b
);
