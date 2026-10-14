/**
 * @file V0-harris.cpp
 * @brief Implementation of Harris Corner Detector (Stage 2, Version 0, CPU)
 *
 * Adapted from:
 *   1. Chris Harris and Mike Stephens, "A Combined Corner and Edge Detector",
 *      Alvey Vision Conference, 1988, pp. 147-151.
 *   2. Javier Sánchez, Nelson Monzón, and Agustín Salgado,
 *      "An Analysis and Implementation of the Harris Corner Detector",
 *      Image Processing On Line (IPOL), 8 (2018), pp. 305–328.
 *      https://doi.org/10.5201/ipol.2018.229
 */

#include "V0-harris.hpp"
#include "../utils/timer.hpp"

#include <chrono>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <memory>

namespace {

    /**
     * @brief Builds a 1D normalized Gaussian kernel.
     */
    std::vector<float> buildGaussianKernel1D(int ksize, float sigma) {
        if (ksize <= 0) ksize = 3;
        if ((ksize % 2) == 0) ksize += 1;
        if (sigma <= 0.0f) sigma = 1.0f;

        std::vector<float> kernel(ksize);
        int center = ksize / 2;
        float sum = 0.0f;

        for (int i = 0; i < ksize; ++i) {
            float x = static_cast<float>(i - center);
            float val = std::exp(-(x * x) / (2.0f * sigma * sigma));
            kernel[i] = val;
            sum += val;
        }

        if (sum > 0.0f) {
            for (float& v : kernel) {
                v /= sum;
            }
        }
        return kernel;
    }

    /**
     * @brief Applies separable 1D Gaussian blur horizontally then vertically.
     */
    void separableGaussianBlur(const FloatImage& src, FloatImage& dst, int ksize, float sigma) {
        int w = src.width;
        int h = src.height;
        dst.resize(w, h);

        if (w <= 0 || h <= 0) return;

        std::vector<float> kernel = buildGaussianKernel1D(ksize, sigma);
        int radius = static_cast<int>(kernel.size()) / 2;

        FloatImage temp(w, h);

        // 1. Horizontal pass
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float sum = 0.0f;
                for (int k = -radius; k <= radius; ++k) {
                    int px = std::clamp(x + k, 0, w - 1);
                    sum += src.at(px, y) * kernel[k + radius];
                }
                temp.at(x, y) = sum;
            }
        }

        // 2. Vertical pass
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float sum = 0.0f;
                for (int k = -radius; k <= radius; ++k) {
                    int py = std::clamp(y + k, 0, h - 1);
                    sum += temp.at(x, py) * kernel[k + radius];
                }
                dst.at(x, y) = sum;
            }
        }
    }

    /**
     * @brief Computes spatial gradients Ix and Iy using 3x3 Sobel operator
     *        with edge-replicate boundary padding (std::clamp).
     */
    void computeSobelGradients(const GrayImage& gray, FloatImage& gradX, FloatImage& gradY) {
        int w = gray.width;
        int h = gray.height;
        gradX.resize(w, h, 0.0f);
        gradY.resize(w, h, 0.0f);

        if (w < 1 || h < 1) return;

        // Sobel kernels normalized by 1/8.0f for accurate gradient magnitude
        const float inv8 = 1.0f / 8.0f;

        for (int y = 0; y < h; ++y) {
            int ym1 = std::clamp(y - 1, 0, h - 1);
            int yp1 = std::clamp(y + 1, 0, h - 1);

            for (int x = 0; x < w; ++x) {
                int xm1 = std::clamp(x - 1, 0, w - 1);
                int xp1 = std::clamp(x + 1, 0, w - 1);

                float p00 = gray.at(xm1, ym1);
                float p01 = gray.at(x,   ym1);
                float p02 = gray.at(xp1, ym1);

                float p10 = gray.at(xm1, y);
                float p12 = gray.at(xp1, y);

                float p20 = gray.at(xm1, yp1);
                float p21 = gray.at(x,   yp1);
                float p22 = gray.at(xp1, yp1);

                // Gx = [-1 0 1; -2 0 2; -1 0 1]
                float gx = (p02 - p00) + 2.0f * (p12 - p10) + (p22 - p20);
                // Gy = [-1 -2 -1; 0 0 0; 1 2 1]
                float gy = (p20 - p00) + 2.0f * (p21 - p01) + (p22 - p02);

                gradX.at(x, y) = gx * inv8;
                gradY.at(x, y) = gy * inv8;
            }
        }
    }

} // anonymous namespace

Stage2Result V0__keypoint_detection_Harris(const Stage2Input& input, const Stage2Config& config) {
    Stage2Result result;
    result.algorithm_name = "Harris";
    result.version = "V0_CPU";
    result.input_width = input.image.width;
    result.input_height = input.image.height;

    if (input.image.empty() || input.image.width <= 0 || input.image.height <= 0) {
        std::cerr << "[Error] Input image is empty in V0__keypoint_detection_Harris.\n";
        return result;
    }

    // Validate and sanitize config parameters
    int winSize = config.harris_window_size;
    if (winSize < 3) {
        std::cerr << "[Warning] config.harris_window_size (" << config.harris_window_size
                  << ") is too small (must be >= 3). Clamping to 3.\n";
        winSize = 3;
    }
    if ((winSize % 2) == 0) {
        std::cerr << "[Warning] config.harris_window_size (" << config.harris_window_size
                  << ") is even (must be odd). Incrementing to " << (winSize + 1) << ".\n";
        winSize += 1;
    }

    int nmsRadius = config.nms_radius;
    if (nmsRadius < 1) {
        std::cerr << "[Warning] config.nms_radius (" << config.nms_radius
                  << ") must be >= 1. Clamping to 1.\n";
        nmsRadius = 1;
    }

    int borderSize = config.border_size;
    if (borderSize < nmsRadius) {
        std::cerr << "[Warning] config.border_size (" << config.border_size
                  << ") is smaller than nms_radius (" << nmsRadius
                  << "). Setting border_size to " << nmsRadius << ".\n";
        borderSize = nmsRadius;
    }

    int w = input.image.width;
    int h = input.image.height;

    auto totalStart = std::chrono::high_resolution_clock::now();

    // -------------------------------------------------------------
    // Step 1: Spatial Gradients Ix, Iy
    // -------------------------------------------------------------
    FloatImage gradX, gradY;
    result.timing.gradient_ms = Profiling::measureMs([&]() {
        computeSobelGradients(input.image, gradX, gradY);
    });

    // -------------------------------------------------------------
    // Step 2: Compute structure tensor components (A=Ix^2, B=Ix*Iy, C=Iy^2)
    //         and smooth with Gaussian window
    // -------------------------------------------------------------
    FloatImage Sxx, Sxy, Syy;
    result.timing.structure_tensor_ms = Profiling::measureMs([&]() {
        FloatImage A(w, h), B(w, h), C(w, h);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float dx = gradX.at(x, y);
                float dy = gradY.at(x, y);
                A.at(x, y) = dx * dx;
                B.at(x, y) = dx * dy;
                C.at(x, y) = dy * dy;
            }
        }

        // Compute Gaussian window standard deviation sigma.
        // For winSize = 3, sigma = 1.0. For larger windows, sigma scales linearly
        // so that the Gaussian kernel radius spans approximately 2.5-3 sigma.
        float sigma = 1.0f + 0.3f * (winSize - 3);

        separableGaussianBlur(A, Sxx, winSize, sigma);
        separableGaussianBlur(B, Sxy, winSize, sigma);
        separableGaussianBlur(C, Syy, winSize, sigma);
    });

    // -------------------------------------------------------------
    // Step 3: Compute Harris Corner Response Map R
    //         R = det(M) - k * (trace(M))^2 = (Sxx * Syy - Sxy^2) - k * (Sxx + Syy)^2
    // -------------------------------------------------------------
    result.response_map.resize(w, h, 0.0f);
    result.timing.response_map_ms = Profiling::measureMs([&]() {
        float k = config.harris_k;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float a = Sxx.at(x, y);
                float b = Sxy.at(x, y);
                float c = Syy.at(x, y);

                float det = a * c - b * b;
                float trace = a + c;
                float r_val = det - k * trace * trace;

                result.response_map.at(x, y) = std::isfinite(r_val) ? r_val : 0.0f;
            }
        }
    });

    // -------------------------------------------------------------
    // Step 4: Thresholding & Non-Maximum Suppression (NMS)
    // -------------------------------------------------------------
    std::vector<Keypoint> candidates;
    result.timing.nms_ms = Profiling::measureMs([&]() {
        int border = borderSize;
        int r = nmsRadius;
        float threshold = config.response_threshold;

        for (int y = border; y < h - border; ++y) {
            for (int x = border; x < w - border; ++x) {
                float center = result.response_map.at(x, y);
                if (center <= threshold) continue;

                bool isMax = true;
                for (int dy = -r; dy <= r && isMax; ++dy) {
                    for (int dx = -r; dx <= r; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        float neighbor = result.response_map.at(x + dx, y + dy);

                        // Strict local maximum with deterministic tie-breaking:
                        // favor smaller dy and smaller dx on equality
                        if (neighbor > center) {
                            isMax = false;
                            break;
                        }
                        else if (neighbor == center) {
                            if (dy > 0 || (dy == 0 && dx > 0)) {
                                isMax = false;
                                break;
                            }
                        }
                    }
                }

                if (isMax) {
                    Keypoint kp;
                    kp.x = static_cast<float>(x);
                    kp.y = static_cast<float>(y);
                    kp.response = center;
                    kp.scale = 1.0f;
                    kp.angle = 0.0f;
                    kp.image_id = input.image_id;
                    candidates.push_back(kp);
                }
            }
        }
    });

    // -------------------------------------------------------------
    // Step 5: Stable Sorting & Top-K Selection
    // -------------------------------------------------------------
    result.timing.sorting_ms = Profiling::measureMs([&]() {
        std::stable_sort(candidates.begin(), candidates.end(), [](const Keypoint& p1, const Keypoint& p2) {
            if (p1.response != p2.response) {
                return p1.response > p2.response;
            }
            if (p1.y != p2.y) return p1.y < p2.y;
            return p1.x < p2.x;
        });

        if (config.max_keypoints > 0 && static_cast<int>(candidates.size()) > config.max_keypoints) {
            candidates.resize(static_cast<size_t>(config.max_keypoints));
        }
    });
    result.keypoints = std::move(candidates);

    auto totalEnd = std::chrono::high_resolution_clock::now();
    result.timing.total_ms = std::chrono::duration<double, std::milli>(totalEnd - totalStart).count();

    return result;
}

Output* HarrisKeypointService::execute(const Input* input) const {
    const auto* stage2Input = dynamic_cast<const Stage2Input*>(input);
    if (!stage2Input) {
        std::cerr << "[Error] Input must be of type Stage2Input in HarrisKeypointService.\n";
        return nullptr;
    }
    Stage2Result res = V0__keypoint_detection_Harris(*stage2Input, _config);
    _execution_time = res.timing.total_ms;
    return new Stage2Result(std::move(res));
}

Stage2Result V0__keypoint_detection_process(const Stage2Input& input, const Stage2Config& config) {
    HarrisKeypointService service(config);
    std::unique_ptr<Output> output(service.execute(&input));
    if (auto* resultPtr = dynamic_cast<Stage2Result*>(output.get())) {
        return std::move(*resultPtr);
    }
    return Stage2Result{};
}
