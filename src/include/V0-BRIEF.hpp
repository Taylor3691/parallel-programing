#pragma once

#include "service.hpp"
#include "data.hpp"
#include "image.hpp"
#include "V0-FAST.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

/**
 * @brief Policy for handling keypoints where sampling coordinates fall outside image boundaries.
 */
enum class BriefBorderMode {
    Reject, // Reject and discard keypoints if any sample falls outside the image.
};

/**
 * @brief Configuration parameters for Stage 3 (BRIEF Keypoint Description).
 */
struct BriefConfig {
    int descriptor_bits = 256;               // Number of binary tests / bits (typically 256 bits = 32 bytes)
    int patch_radius = 15;                   // Patch radius (patch size = 2 * patch_radius + 1, e.g. 31x31)
    bool use_keypoint_angle = false;         // If true, rotate test sample offsets by keypoint.angle (steered BRIEF)
    std::uint32_t pattern_seed = 0x42524945u;// Deterministic seed ("BRIE") for test pair generation
    BriefBorderMode border_mode = BriefBorderMode::Reject;
};

/**
 * @brief A single relative test point offset inside the patch [-patch_radius, patch_radius].
 */
struct BriefPoint {
    int x = 0;
    int y = 0;
};

/**
 * @brief A pair of test point offsets (p, q) to compare.
 */
struct BriefTestPair {
    BriefPoint first;
    BriefPoint second;
};

/**
 * @brief A set of test pairs defining the BRIEF sampling pattern.
 */
struct BriefPattern {
    std::vector<BriefTestPair> tests;
};

/**
 * @brief An absolute pixel sample coordinate in image space.
 */
struct BriefSample {
    int x = 0;
    int y = 0;
};

/**
 * @brief A pair of absolute pixel sample coordinates in image space.
 */
struct BriefSamplePair {
    BriefSample first;
    BriefSample second;
};

/**
 * @brief Binary descriptor representation stored as packed 32-bit unsigned words.
 * For 256 bits, kWordCount is 8 (8 * 32 = 256 bits).
 */
struct BriefDescriptor {
    static constexpr std::size_t kWordCount = 8;
    std::array<std::uint32_t, kWordCount> words{};

    bool getBit(std::size_t bit_index) const {
        if (bit_index >= 256) return false;
        std::size_t word_idx = bit_index / 32;
        std::size_t bit_offset = bit_index % 32;
        return (words[word_idx] & (1u << bit_offset)) != 0;
    }

    void setBit(std::size_t bit_index, bool value) {
        if (bit_index >= 256) return;
        std::size_t word_idx = bit_index / 32;
        std::size_t bit_offset = bit_index % 32;
        if (value) {
            words[word_idx] |= (1u << bit_offset);
        }
        else {
            words[word_idx] &= ~(1u << bit_offset);
        }
    }
};

/**
 * @brief Input payload for Stage 3 Description.
 * Contains the grayscale/blurred image from Stage 1 and keypoints from Stage 2.
 * Tương thích linh hoạt với cả dữ liệu thủ công và kết quả Stage2Output từ Stage 2.
 */
class Stage3Input : public Input {
public:
    GrayImage image;
    std::vector<Keypoint> keypoints;
    std::string image_id;

public:
    // Constructors
    Stage3Input();
    Stage3Input(const GrayImage& img, const std::vector<Keypoint>& kps, const std::string& id = "");
    
    // Constructor tương thích trực tiếp nhận kết quả Stage2Output từ Stage 2
    explicit Stage3Input(const Stage2Output& stage2Output);

    // Getters & Setters
    const GrayImage& getImage() const { return image; }
    void setImage(const GrayImage& img) { image = img; }

    const std::vector<Keypoint>& getKeypoints() const { return keypoints; }
    void setKeypoints(const std::vector<Keypoint>& kps) { keypoints = kps; }

    const std::string& getImageId() const { return image_id; }
    void setImageId(const std::string& id) { image_id = id; }

    std::string getType() const override { return "Stage3Input"; }
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;
};

/**
 * @brief A keypoint paired with its computed binary BRIEF descriptor.
 */
struct DescribedKeypoint {
    Keypoint keypoint;
    BriefDescriptor descriptor;
};

/**
 * @brief Step-by-step execution timing breakdown for Stage 3 (in milliseconds).
 */
struct Stage3Timing {
    double pattern_ms = 0.0;
    double border_check_ms = 0.0;
    double descriptor_ms = 0.0;
    double total_ms = 0.0;
};

/**
 * @brief Output container for Stage 3 Description.
 * Contains described keypoints, execution timing, and border statistics.
 */
class Stage3Output : public Output {
public:
    std::vector<DescribedKeypoint> descriptors;
    Stage3Timing timing;
    std::size_t skipped_border_keypoints = 0;

    std::string getType() const override { return "Stage3Output"; }
    std::string printInfo() const override;
    Object* clone() const override;
    void clear() override;

    bool saveToCsv(const std::string& filepath) const;
    bool saveToJson(const std::string& filepath) const;
};

// =========================================================================
// BRIEF Algorithm Helper Functions
// =========================================================================

/**
 * @brief Generate a deterministic set of test pairs within [-patch_radius, patch_radius].
 */
BriefPattern V0__description_generate_pattern(const BriefConfig& config);

/**
 * @brief Transform a relative test pair offset into absolute pixel coordinates for a keypoint.
 */
BriefSamplePair V0__description_transform_test_pair(
    const Keypoint& keypoint,
    const BriefTestPair& test,
    const BriefConfig& config
);

/**
 * @brief Check whether an absolute sample coordinate lies within the image dimensions.
 */
bool V0__is_description_inside_image(
    const GrayImage& image,
    const BriefSample& sample
);

/**
 * @brief Check whether all test samples for a keypoint lie within the image dimensions.
 */
bool V0__is_description_inside_patch(
    const GrayImage& image,
    const Keypoint& keypoint,
    const BriefPattern& pattern,
    const BriefConfig& config
);

/**
 * @brief Sample pixel intensity at an absolute coordinate using nearest-neighbor indexing.
 */
std::uint8_t V0__description_sample_pixel(
    const GrayImage& image,
    const BriefSample& sample
);

/**
 * @brief Compare two pixel intensities: returns true (bit 1) if I(p) < I(q), false (bit 0) otherwise.
 */
bool V0__description_compare_samples(
    const GrayImage& image,
    const BriefSamplePair& samples
);

/**
 * @brief Set or clear a specific bit in the packed 256-bit descriptor.
 */
void V0__description_set_descriptor_bit(
    BriefDescriptor& descriptor,
    std::size_t bit_index,
    bool value
);

/**
 * @brief Compute the 256-bit BRIEF descriptor for a keypoint across all pattern test pairs.
 */
BriefDescriptor V0__description_compute_descriptor(
    const GrayImage& image,
    const Keypoint& keypoint,
    const BriefPattern& pattern,
    const BriefConfig& config
);

/**
 * @brief Validate border boundaries and compute descriptor for a single keypoint.
 */
bool V0__description_describe_keypoint(
    const Stage3Input& input,
    const Keypoint& keypoint,
    const BriefPattern& pattern,
    const BriefConfig& config,
    DescribedKeypoint& output
);

/**
 * @brief Top-level execution function for Stage 3 BRIEF keypoint description.
 */
Stage3Output V0__description_BRIEF(
    const Stage3Input& input,
    const BriefConfig& config
);

/**
 * @brief Overload tương thích nhận trực tiếp Stage2Output từ Stage 2.
 */
Stage3Output V0__description_BRIEF(
    const Stage2Output& stage2Output,
    const BriefConfig& config
);

// =========================================================================
// Stage 3 Service Controller
// =========================================================================

/**
 * @brief Pipeline service wrapper for Stage 3 BRIEF description.
 */
class V0BriefController : public Service {
public:
    explicit V0BriefController(BriefConfig config = {});

    Output* execute(const Input* input) const override;
    std::string getName() const override;
    double getExecutionTime() const override;

    // Các hàm thực thi Stage 3 nhận Stage3Input
    Stage3Output V0_description_BRIEF(const Stage3Input& input);
    Stage3Output V0_description_BRIEF(const Stage3Input& input, const BriefConfig& config);

    // Các hàm thực thi Stage 3 nhận trực tiếp Stage2Output từ Stage 2
    Stage3Output V0_description_BRIEF(const Stage2Output& stage2Output);
    Stage3Output V0_description_BRIEF(const Stage2Output& stage2Output, const BriefConfig& config);

    const BriefConfig& getConfig() const { return config_; }
    void setConfig(const BriefConfig& config) { config_ = config; }

private:
    BriefConfig config_;
    mutable double execution_time_ms_ = 0.0;

    void validateConfig() const;
    void validateInput(const Stage3Input& input) const;
    void appendDescriptor(
        Stage3Output& output,
        const DescribedKeypoint& described_keypoint
    ) const;
};