#include "../include/V0-BRIEF.hpp"

// Chỗ define các hàm con của thuật toán BRIEF


BriefPattern V0__description_generate_pattern(const BriefConfig& config);

BriefSamplePair V0__description_transform_test_pair(
	const Keypoint& keypoint,
	const BriefTestPair& test,
	const BriefConfig& config
);

bool V0__description_is_inside_image(
	const GrayImage& image,
	const BriefSample& sample
) ;

bool V0__description_is_inside_patch(
	const GrayImage& image,
	const Keypoint& keypoint,
	const BriefPattern& pattern,
	const BriefConfig& config
) ;

std::uint8_t V0__description_sample_pixel(
	const GrayImage& image,
	const BriefSample& sample
) ;

bool V0__description_compare_samples(
	const GrayImage& image,
	const BriefSamplePair& samples
);

void V0__description_set_descriptor_bit(
	BriefDescriptor& descriptor,
	std::size_t bit_index,
	bool value
);

BriefDescriptor V0__description_compute_descriptor(
	const GrayImage& image,
	const Keypoint& keypoint,
	const BriefPattern& pattern,
	const BriefConfig& config
);

bool V0__description_describe_keypoint(
	const Stage3Input& input,
	const Keypoint& keypoint,
	const BriefPattern& pattern,
	const BriefConfig& config,
	DescribedKeypoint& output
);
