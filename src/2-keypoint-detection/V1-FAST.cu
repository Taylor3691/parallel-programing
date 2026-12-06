/**
 * @file V1-FAST.cu
 * @brief Triển khai Stage 2 V1 (Basic CUDA): phát hiện góc FAST-9, lọc cực đại NMS 7x7 và Parallel Bitonic Sort Top-K.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-01
 */

#include "V1-FAST.hpp"

#include "cuda_buffer.cuh"
#include "cuda_common.cuh"
#include "cuda_device_types.hpp"
#include "flat_image.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kFastBlockX = 16;
constexpr int kFastBlockY = 16;
constexpr int kBitonicBlockSize = 256;

// =========================================================================
// 1. HÀM HỖ TRỢ DEVICE & KERNELS (100% CUDA THUẦN — KHÔNG DÙNG THRUST / CUB / NPP)
// =========================================================================

/**
 * @brief Kiểm tra có ít nhất consecutive_pixels điểm liên tiếp trên vòng tròn sáng hơn hoặc tối hơn tâm quá threshold.
 */
__device__ __forceinline__ bool v1_fast_check_continuous_arc(
    const int diffs[16],
    int threshold,
    int consecutive_pixels
) {
    int extended[32];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        extended[i] = diffs[i];
        extended[i + 16] = diffs[i];
    }

    const int scan_len = 16 + consecutive_pixels - 1;

    int count_bright = 0;
    for (int i = 0; i < scan_len; ++i) {
        if (extended[i] > threshold) {
            ++count_bright;
            if (count_bright >= consecutive_pixels) {
                return true;
            }
        } else {
            count_bright = 0;
        }
    }

    int count_dark = 0;
    for (int i = 0; i < scan_len; ++i) {
        if (extended[i] < -threshold) {
            ++count_dark;
            if (count_dark >= consecutive_pixels) {
                return true;
            }
        } else {
            count_dark = 0;
        }
    }

    return false;
}

/**
 * @brief Tính điểm đáp ứng góc FAST khớp chính xác với V0 trên mọi cung sáng/tối liên tiếp hợp lệ.
 */
__device__ __forceinline__ float v1_fast_calculate_corner_score(
    const int diffs[16],
    int threshold,
    int consecutive_pixels
) {
    int extended[32];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        extended[i] = diffs[i];
        extended[i + 16] = diffs[i];
    }

    float max_score = 0.0f;

    // Cung sáng
    for (int start = 0; start < 16; ++start) {
        bool valid = true;
        float current_score = 0.0f;
        for (int k = 0; k < consecutive_pixels; ++k) {
            const int d = extended[start + k];
            if (d <= threshold) {
                valid = false;
                break;
            }
            current_score += static_cast<float>(d - threshold);
        }
        if (valid && current_score > max_score) {
            max_score = current_score;
        }
    }

    // Cung tối
    for (int start = 0; start < 16; ++start) {
        bool valid = true;
        float current_score = 0.0f;
        for (int k = 0; k < consecutive_pixels; ++k) {
            const int d = extended[start + k];
            if (d >= -threshold) {
                valid = false;
                break;
            }
            current_score += static_cast<float>(-d - threshold);
        }
        if (valid && current_score > max_score) {
            max_score = current_score;
        }
    }

    return max_score;
}

/**
 * @brief Kernel 1: Lọc ứng viên FAST-9 song song 2D theo pixel + kiểm tra vòng tròn 16 điểm + tính điểm góc.
 *
 * Ánh xạ grid: 1 thread/pixel (x, y), block = 16x16.
 * Ghi 0.0f với điểm biên hoặc không phải góc, và điểm đáp ứng FAST chuẩn V0 với các góc hợp lệ.
 */
__global__ void v1_fast_score_kernel(
    const std::uint8_t* __restrict__ d_gray,
    int width,
    int height,
    int threshold,
    int consecutive_pixels,
    float* __restrict__ d_scores
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const int idx = y * width + x;

    // Vùng biên an toàn cho vòng tròn bán kính 3 là [3, width - 4] x [3, height - 4]
    if (x < 3 || x >= width - 3 || y < 3 || y >= height - 3) {
        d_scores[idx] = 0.0f;
        return;
    }

    const int center = static_cast<int>(d_gray[idx]);

    // Bước 1: Lọc nhanh 4 điểm hướng chính (pixel 1, 9, 5, 13)
    const int d1  = static_cast<int>(d_gray[(y - 3) * width + x]) - center;
    const int d9  = static_cast<int>(d_gray[(y + 3) * width + x]) - center;
    const int d5  = static_cast<int>(d_gray[y * width + (x + 3)]) - center;
    const int d13 = static_cast<int>(d_gray[y * width + (x - 3)]) - center;

    const int count_bright = (d1 > threshold) + (d9 > threshold) + (d5 > threshold) + (d13 > threshold);
    const int count_dark   = (d1 < -threshold) + (d9 < -threshold) + (d5 < -threshold) + (d13 < -threshold);

    if (count_bright < 3 && count_dark < 3) {
        d_scores[idx] = 0.0f;
        return;
    }

    // Bước 2: Kiểm tra đủ vòng tròn Bresenham 16 điểm (đúng thứ tự V0_FAST_CIRCLE_OFFSETS)
    constexpr int kCircleDx[16] = {
        0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1
    };
    constexpr int kCircleDy[16] = {
        -3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3
    };
    int diffs[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int cx = x + kCircleDx[i];
        const int cy = y + kCircleDy[i];
        diffs[i] = static_cast<int>(d_gray[cy * width + cx]) - center;
    }

    if (!v1_fast_check_continuous_arc(diffs, threshold, consecutive_pixels)) {
        d_scores[idx] = 0.0f;
        return;
    }

    // Bước 3: Tính điểm đáp ứng FAST chuẩn V0
    d_scores[idx] = v1_fast_calculate_corner_score(diffs, threshold, consecutive_pixels);
}

/**
 * @brief Kernel 2: Lọc cực đại địa phương NMS (tùy chọn) song song 2D + nén mảng bằng atomicAdd.
 *
 * Áp dụng quy tắc hòa chuẩn V0: khi neighborScore == currentScore (> 0),
 * điểm có hàng nhỏ hơn (ny < y) hoặc cùng hàng và cột nhỏ hơn (nx < x) sẽ thắng.
 */
__global__ void v1_fast_nms_compact_kernel(
    const float* __restrict__ d_scores,
    int width,
    int height,
    bool use_nms,
    int nms_radius,
    int max_capacity,
    DeviceKeypoint* __restrict__ d_keypoints,
    int* __restrict__ d_count
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const float current_score = d_scores[y * width + x];
    if (current_score <= 0.0f) {
        return;
    }

    if (use_nms) {
        const int r = (nms_radius > 0) ? nms_radius : 1;
        const int y_min = (y - r > 0) ? (y - r) : 0;
        const int y_max = (y + r < height - 1) ? (y + r) : (height - 1);
        const int x_min = (x - r > 0) ? (x - r) : 0;
        const int x_max = (x + r < width - 1) ? (x + r) : (width - 1);

        for (int ny = y_min; ny <= y_max; ++ny) {
            const int row_off = ny * width;
            for (int nx = x_min; nx <= x_max; ++nx) {
                if (nx == x && ny == y) {
                    continue;
                }
                const float neighbor_score = d_scores[row_off + nx];
                if (neighbor_score > current_score) {
                    return;
                }
                if (neighbor_score == current_score && neighbor_score > 0.0f) {
                    if (ny < y || (ny == y && nx < x)) {
                        return;
                    }
                }
            }
        }
    }

    const int pos = atomicAdd(d_count, 1);
    if (pos < max_capacity) {
        d_keypoints[pos] = DeviceKeypoint{
            static_cast<float>(x),
            static_cast<float>(y),
            current_score
        };
    }
}

/**
 * @brief Bộ so sánh thứ tự toàn phần nghiêm ngặt cho sắp xếp tất định trên GPU:
 *        (response giảm dần, y tăng dần, x tăng dần).
 */
__device__ __forceinline__ bool v1_fast_kp_comes_before(
    const DeviceKeypoint& a,
    const DeviceKeypoint& b
) {
    if (a.response != b.response) {
        return a.response > b.response;
    }
    if (a.y != b.y) {
        return a.y < b.y;
    }
    return a.x < b.x;
}

/**
 * @brief Kernel 3: Đệm các vị trí dư [count, padded_n) bằng giá trị sentinel response = -1.0f
 *        để Parallel Bitonic Sort hoạt động trên độ dài đúng bằng lũy thừa của 2.
 */
__global__ void v1_fast_pad_keypoints_kernel(
    DeviceKeypoint* __restrict__ d_keypoints,
    int count,
    int padded_n
) {
    const int idx = count + blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < padded_n) {
        d_keypoints[idx] = DeviceKeypoint{ 0.0f, 0.0f, -1.0f };
    }
}

/**
 * @brief Kernel 4: Một bước compare-and-swap của Parallel Bitonic Sort tự cài đặt.
 *
 * Loại bỏ hoàn toàn thứ tự không tất định của atomicAdd ngay trên GPU mà không dùng Thrust/CUB.
 */
__global__ void v1_bitonic_sort_step_kernel(
    DeviceKeypoint* __restrict__ d_data,
    int n,
    int j,
    int k
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }

    const int ixj = i ^ j;
    if (ixj > i) {
        const bool ascending = ((i & k) == 0);
        const DeviceKeypoint a = d_data[i];
        const DeviceKeypoint b = d_data[ixj];
        const bool should_swap = ascending
            ? v1_fast_kp_comes_before(b, a)
            : v1_fast_kp_comes_before(a, b);
        if (should_swap) {
            d_data[i] = b;
            d_data[ixj] = a;
        }
    }
}

/**
 * @brief Tính lũy thừa của 2 nhỏ nhất >= n (có kiểm tra tràn số).
 */
int v1_fast_next_power_of_two(int n) {
    if (n <= 1) {
        return 1;
    }
    if (n > (1 << 29)) {
        throw std::length_error("V1_keypoint_detection_FAST: keypoint count exceeds Bitonic Sort capacity");
    }
    int p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

} // namespace

// =========================================================================
// 2. HÀM TỰ DO CẤP CAO: V1_keypoint_detection_FAST
// =========================================================================

Stage2Output V1_keypoint_detection_FAST(
    const Stage2Input& input,
    const FASTConfig& config,
    FASTTiming* out_timing,
    double* out_transfer_ms
) {
    FASTTiming timing{};
    double transfer_ms = 0.0;

    if (input.empty()) {
        if (out_timing != nullptr) {
            *out_timing = timing;
        }
        return Stage2Output({}, input.getImage(), input.getImageId());
    }

    const GrayImage& gray = input.getImage();
    const int width = gray.getWidth();
    const int height = gray.getHeight();
    const int consecutive = (config.consecutive_pixels > 0) ? config.consecutive_pixels : 9;

    if (width < 7 || height < 7 || consecutive > 16) {
        if (out_timing != nullptr) {
            *out_timing = timing;
        }
        return Stage2Output({}, gray, input.getImageId());
    }

    const std::int64_t total_pixels_64 =
        static_cast<std::int64_t>(width) * static_cast<std::int64_t>(height);
    if (total_pixels_64 > static_cast<std::int64_t>(INT_MAX)) {
        throw std::length_error("V1_keypoint_detection_FAST: image pixel count exceeds INT_MAX");
    }
    const int total_pixels = static_cast<int>(total_pixels_64);

    // 1. Trải phẳng ảnh xám trên host và đẩy lên global memory GPU
    const FlatImage flat_gray = flattenGrayImage(gray);

    DeviceBuffer<std::uint8_t> d_gray;
    uploadFlatImage(flat_gray, d_gray, transfer_ms);

    DeviceBuffer<float> d_scores(static_cast<std::size_t>(total_pixels));
    DeviceBuffer<DeviceKeypoint> d_keypoints(static_cast<std::size_t>(total_pixels));
    DeviceBuffer<int> d_count(1);
    d_count.zero();

    // 2. Kernel 1: Lọc 4 điểm FAST-9 + kiểm tra vòng tròn 16 điểm + bản đồ điểm góc
    const dim3 block2d(kFastBlockX, kFastBlockY);
    const dim3 grid2d(
        static_cast<unsigned int>(cudaDivUp(width, kFastBlockX)),
        static_cast<unsigned int>(cudaDivUp(height, kFastBlockY))
    );

    CudaEventTimer score_timer;
    score_timer.start();
    v1_fast_score_kernel<<<grid2d, block2d>>>(
        d_gray.data(),
        width,
        height,
        config.threshold,
        consecutive,
        d_scores.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    const double score_ms = score_timer.stopMs();
    timing.score_calculation_time_ms = score_ms;

    // 3. Kernel 2: NMS (tùy chọn) + nén danh sách bằng atomicAdd
    CudaEventTimer nms_timer;
    nms_timer.start();
    v1_fast_nms_compact_kernel<<<grid2d, block2d>>>(
        d_scores.data(),
        width,
        height,
        config.use_nms,
        config.nms_radius,
        total_pixels,
        d_keypoints.data(),
        d_count.data()
    );
    CUDA_CHECK_LAST_KERNEL();
    const double nms_ms = nms_timer.stopMs();
    timing.nms_time_ms = nms_ms;

    // 4. Tải số lượng góc giữ lại về host
    int h_count = 0;
    d_count.copyToHost(&h_count, 1, transfer_ms);
    if (h_count < 0) {
        h_count = 0;
    }
    const int count = (h_count < total_pixels) ? h_count : total_pixels;

    if (count == 0) {
        timing.fast_algorithm_time_ms = score_ms + nms_ms;
        timing.stage_total_time_ms = timing.fast_algorithm_time_ms;
        if (out_timing != nullptr) {
            *out_timing = timing;
        }
        if (out_transfer_ms != nullptr) {
            *out_transfer_ms += transfer_ms;
        }
        return Stage2Output({}, gray, input.getImageId());
    }

    // 5. Kernel 3 & 4: Parallel Bitonic Sort trên GPU đảm bảo thứ tự tất định 100% & chọn Top-K
    const int padded_n = v1_fast_next_power_of_two(count);
    DeviceBuffer<DeviceKeypoint> d_sort_overflow;
    DeviceKeypoint* sort_ptr = d_keypoints.data();

    if (padded_n > total_pixels) {
        d_sort_overflow.allocate(static_cast<std::size_t>(padded_n));
        CUDA_CHECK(cudaMemcpy(
            d_sort_overflow.data(),
            d_keypoints.data(),
            static_cast<std::size_t>(count) * sizeof(DeviceKeypoint),
            cudaMemcpyDeviceToDevice
        ));
        sort_ptr = d_sort_overflow.data();
    }

    CudaEventTimer topk_timer;
    topk_timer.start();

    if (padded_n > count) {
        const int pad_count = padded_n - count;
        const int pad_grid = cudaDivUp(pad_count, kBitonicBlockSize);
        v1_fast_pad_keypoints_kernel<<<pad_grid, kBitonicBlockSize>>>(sort_ptr, count, padded_n);
        CUDA_CHECK_LAST_KERNEL();
    }

    const int sort_grid = cudaDivUp(padded_n, kBitonicBlockSize);
    for (int k = 2; k <= padded_n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            v1_bitonic_sort_step_kernel<<<sort_grid, kBitonicBlockSize>>>(sort_ptr, padded_n, j, k);
            CUDA_CHECK_LAST_KERNEL();
        }
    }

    const double topk_ms = topk_timer.stopMs();
    timing.topk_selection_time_ms = topk_ms;

    // 6. Chỉ tải Top-K keypoint giữ lại về host
    const int keep_count = (config.max_keypoints > 0 && count > config.max_keypoints)
        ? config.max_keypoints
        : count;

    std::vector<DeviceKeypoint> h_keypoints(static_cast<std::size_t>(keep_count));
    if (padded_n > total_pixels) {
        d_sort_overflow.copyToHost(h_keypoints.data(), static_cast<std::size_t>(keep_count), transfer_ms);
    } else {
        d_keypoints.copyToHost(h_keypoints.data(), static_cast<std::size_t>(keep_count), transfer_ms);
    }

    // 7. Đóng gói lại thành vector Keypoint cho Stage2Output (đúng các trường metadata như V0)
    std::vector<Keypoint> result_keypoints;
    result_keypoints.reserve(static_cast<std::size_t>(keep_count));
    for (int i = 0; i < keep_count; ++i) {
        result_keypoints.emplace_back(
            h_keypoints[static_cast<std::size_t>(i)].x,
            h_keypoints[static_cast<std::size_t>(i)].y,
            h_keypoints[static_cast<std::size_t>(i)].response,
            7.0f,  // Kích thước (đường kính)
            -1.0f, // Góc hướng
            0      // Tầng octave
        );
    }

    timing.fast_algorithm_time_ms = score_ms + nms_ms + topk_ms;
    timing.stage_total_time_ms = timing.fast_algorithm_time_ms;

    if (out_timing != nullptr) {
        *out_timing = timing;
    }
    if (out_transfer_ms != nullptr) {
        *out_transfer_ms += transfer_ms;
    }

    return Stage2Output(result_keypoints, gray, input.getImageId());
}

Stage2Output V1_keypoint_detection_FAST(
    const Stage1Output& stage1Output,
    const FASTConfig& config,
    FASTTiming* out_timing,
    double* out_transfer_ms
) {
    Stage2Input input(stage1Output);
    return V1_keypoint_detection_FAST(input, config, out_timing, out_transfer_ms);
}

// =========================================================================
// 3. TRIỂN KHAI SERVICE CONTROLLER (V1FASTController)
// =========================================================================

V1FASTController::V1FASTController()
    : m_config(), m_timing(), m_transfer_time_ms(0.0) {
}

V1FASTController::V1FASTController(const FASTConfig& config)
    : m_config(config), m_timing(), m_transfer_time_ms(0.0) {
}

V1FASTController::~V1FASTController() = default;

const FASTConfig& V1FASTController::getConfig() const {
    return m_config;
}

void V1FASTController::setConfig(const FASTConfig& config) {
    m_config = config;
}

void V1FASTController::setThreshold(int threshold) {
    m_config.threshold = threshold;
}

void V1FASTController::setConsecutivePixels(int consecutivePixels) {
    m_config.consecutive_pixels = consecutivePixels;
}

void V1FASTController::setUseNMS(bool useNms) {
    m_config.use_nms = useNms;
}

void V1FASTController::setMaxKeypoints(int maxKeypoints) {
    m_config.max_keypoints = maxKeypoints;
}

const FASTTiming& V1FASTController::getTiming() const {
    return m_timing;
}

void V1FASTController::setTiming(const FASTTiming& timing) {
    m_timing = timing;
}

double V1FASTController::getStageTotalTime() const {
    return m_timing.stage_total_time_ms;
}

double V1FASTController::getAlgorithmTime() const {
    return m_timing.fast_algorithm_time_ms;
}

double V1FASTController::getScoreCalculationTime() const {
    return m_timing.score_calculation_time_ms;
}

double V1FASTController::getNmsTime() const {
    return m_timing.nms_time_ms;
}

double V1FASTController::getTopKSelectionTime() const {
    return m_timing.topk_selection_time_ms;
}

double V1FASTController::getTransferTime() const {
    return m_transfer_time_ms;
}

void V1FASTController::resetTiming() {
    m_timing = FASTTiming{};
    m_transfer_time_ms = 0.0;
}

std::string V1FASTController::getName() const {
    return "V1FASTController";
}

double V1FASTController::getExecutionTime() const {
    return getStageTotalTime();
}

Output* V1FASTController::execute(const Input* input) const {
    if (input == nullptr) {
        return nullptr;
    }
    const auto* stage2Input = dynamic_cast<const Stage2Input*>(input);
    if (stage2Input == nullptr) {
        return nullptr;
    }

    auto* nonConstThis = const_cast<V1FASTController*>(this);
    Stage2Output result = nonConstThis->V1_keypoint_detection_FAST(*stage2Input);
    return new Stage2Output(result);
}

Stage2Output V1FASTController::V1_keypoint_detection_FAST(const Stage2Input& input) {
    return V1_keypoint_detection_FAST(input, m_config);
}

Stage2Output V1FASTController::V1_keypoint_detection_FAST(const Stage2Input& input, const FASTConfig& config) {
    FASTTiming run_timing{};
    double run_transfer_ms = 0.0;

    Stage2Output output = ::V1_keypoint_detection_FAST(input, config, &run_timing, &run_transfer_ms);

    m_timing.candidate_filter_time_ms += run_timing.candidate_filter_time_ms;
    m_timing.circle_test_time_ms += run_timing.circle_test_time_ms;
    m_timing.score_calculation_time_ms += run_timing.score_calculation_time_ms;
    m_timing.nms_time_ms += run_timing.nms_time_ms;
    m_timing.topk_selection_time_ms += run_timing.topk_selection_time_ms;
    m_timing.fast_algorithm_time_ms += run_timing.fast_algorithm_time_ms;
    m_timing.stage_total_time_ms += run_timing.stage_total_time_ms;
    m_transfer_time_ms += run_transfer_ms;

    return output;
}
