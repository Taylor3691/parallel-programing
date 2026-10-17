#pragma once

#include "service.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>


// Giả lập ảnh xám
struct GrayImage {
	int width = 0;
	int height = 0;
	std::vector<std::uint8_t> pixels;

	bool isValid() const;
	std::uint8_t at(int x, int y) const;
};


// Giả lập Keypoint
struct Keypoint {
	float x = 0.0F;
	float y = 0.0F;
	float response = 0.0F;
	float scale = 1.0F;
	float angle = 0.0F;
};


// Này là cài đặt chế độ sẽ làm gì nếu các điểm sau khi chuyển offset vượt qua giới hạn ảnh
enum class BorderMode {
	Reject,
};


// Cấu hình thuật toán
struct BriefConfig {
	int descriptor_bits = 256; // Số bit thông tin của một keypoint đại diện cho thông tin xung quanh
	int patch_radius = 15; // Bán kính lấy
	bool use_keypoint_angle = false; // Sử dụng góc để quay thay vì cộng tọa độ, cái này ổn định hơn nhưng V0 làm sau
	std::uint32_t pattern_seed = 0x42524945u; // Có thể cấu hình seed khác nma cái này xài đại
	BorderMode border_mode = BorderMode::Reject; 
};

// Ứng viên tham gia so sánh
struct BriefPoint {
	int x = 0;
	int y = 0;
};

// Một cặp ứng viên
struct BriefTestPair {
	BriefPoint first;
	BriefPoint second;
};

// Xây dựng mảng các cặp
struct BriefPattern {
	std::vector<BriefTestPair> tests;
};

struct BriefSample {
	int x = 0;
	int y = 0;
};

struct BriefSamplePair {
	BriefSample first;
	BriefSample second;
};


// Kết quả thông tin sẽ được đưa vào 8 word để lưu trữ, lưu vào mảng gồm 8 phần tử 32 bit
struct BriefDescriptor {
	static constexpr std::size_t kWordCount = 8;
	std::array<std::uint32_t, kWordCount> words{};
};


// Class input đại diện
// Chứa ảnh xám stage 1 và keypoint stage 2
class Stage3Input : public Input {
public:
	GrayImage image;
	std::vector<Keypoint> keypoints;
	std::string image_id;

	std::string getType() const override;
	std::string printInfo() const override;
	Object* clone() const override;
	void clear() const override;
};

// Output stage 3 là keypoint đã có thông tin hàng xóm
struct DescribedKeypoint {
	Keypoint keypoint;
	BriefDescriptor descriptor;
};


//Các đoạn thời gian của stage 3 bao gồm tạo pattern, kiểm tra các điểm vượt biên, tạo thông tin hàng xóm và tổng stage
struct Stage3Timing {
	double pattern_ms = 0.0;
	double border_check_ms = 0.0;
	double descriptor_ms = 0.0;
	double total_ms = 0.0;
};

class Stage3Output : public Output {
public:
	std::vector<DescribedKeypoint> descriptors;
	Stage3Timing timing;
	std::size_t skipped_border_keypoints = 0; // Số keypoint bỏ qua

	std::string getType() const override;
	std::string printInfo() const override;
	Object* clone() const override;
	void clear() const override;
};


// Dưới đây là từng bước, từng hàm trong thuật toán BRIEF
BriefPattern V0__description_generate_pattern(const BriefConfig& config);

BriefSamplePair V0__description_transform_test_pair(
	const Keypoint& keypoint,
	const BriefTestPair& test,
	const BriefConfig& config
);

bool V0__is_description_inside_image(
	const GrayImage& image,
	const BriefSample& sample
);

bool V0__is_description_inside_patch(
	const GrayImage& image,
	const Keypoint& keypoint,
	const BriefPattern& pattern,
	const BriefConfig& config
);

std::uint8_t V0__description_sample_pixel(
	const GrayImage& image,
	const BriefSample& sample
);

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


// Class dùng để controll hành vi của stage 3
class V0BriefController : public Service {
public:
	explicit V0BriefController(BriefConfig config = {});

public:

	Output* execute(const Input* input) const override;

	Stage3Output process(const Stage3Input& input) const;

	std::string getName() const override;
	double getExecutionTime() const override;

private:
	BriefConfig config_;
	double execution_time_ms_ = 0.0;


	void validateConfig() const;
	void validateInput(const Stage3Input& input) const;
	void appendDescriptor(
		Stage3Output& output,
		const DescribedKeypoint& described_keypoint
	) const;
};


// Hàm chạy thuật toán BRIEF
Stage3Output V0__description_BRIEF(
	const Stage3Input& input,
	const BriefConfig& config
);
