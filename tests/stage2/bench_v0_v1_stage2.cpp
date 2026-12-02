/**
 * @file bench_v0_v1_stage2.cpp
 * @brief Dedicated Stage 2 (FAST-9) V0 (CPU) vs V1 (Basic CUDA) timing benchmark & Markdown/CSV reporter.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-12-01
 *
 * Usage:
 *   ./bench_stage2_v0_v1 [--runs N] [--dataset datasets/processed] [--out output/stage2_bench]
 *
 * Protocol (Final.pdf Section 4.2):
 *   - Loads pairs from datasets/processed/{small,medium,large}/standard/ (fallback: data/processed/)
 *   - Preprocesses left + right images via Stage 1 V0 once outside Stage 2 timing
 *   - Runs 1 warmup + N timed runs (default N=5) for V0 (and V1 when HAVE_CUDA=1)
 *   - Exports CSV and Markdown report to output/stage2_bench/
 */

#include "V0-FAST.hpp"
#include "V0-preprocessing.hpp"
#include "cuda_device_types.hpp"

#if HAVE_CUDA
#include "V1-FAST.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct ResolutionSpec {
    std::string name;
    std::string suffix;
};

struct PairBenchRow {
    std::string size;
    std::string resolution;
    std::string pair_id;
    int kp_left = 0;
    int kp_right = 0;

    // V0 (CPU) average per pair (left + right, ms)
    double v0_filter_ms = 0.0;
    double v0_circle_ms = 0.0;
    double v0_score_ms = 0.0;
    double v0_nms_ms = 0.0;
    double v0_topk_ms = 0.0;
    double v0_total_ms = 0.0;

    // V1 (CUDA) average per pair (left + right, ms)
    bool has_v1 = false;
    double v1_score_ms = 0.0;
    double v1_nms_ms = 0.0;
    double v1_topk_ms = 0.0;
    double v1_kernel_ms = 0.0;
    double v1_transfer_ms = 0.0;
    double v1_total_ms = 0.0;
    double v1_min_overlap_pct = 0.0;
    bool v1_deterministic = false;
};

#if HAVE_CUDA
bool sameFloatBits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

bool checkDeterminism(const Stage2Output& r1, const Stage2Output& r2) {
    const auto& k1 = r1.getKeypoints();
    const auto& k2 = r2.getKeypoints();
    if (k1.size() != k2.size()) {
        return false;
    }
    for (std::size_t i = 0; i < k1.size(); ++i) {
        if (!sameFloatBits(k1[i].x, k2[i].x) ||
            !sameFloatBits(k1[i].y, k2[i].y) ||
            !sameFloatBits(k1[i].response, k2[i].response)) {
            return false;
        }
    }
    return true;
}

double computeTopKOverlapPct(const Stage2Output& v0_out, const Stage2Output& v1_out) {
    const auto& k0 = v0_out.getKeypoints();
    const auto& k1 = v1_out.getKeypoints();
    if (k0.empty() && k1.empty()) {
        return 100.0;
    }
    if (k0.size() != k1.size()) {
        return 0.0;
    }

    std::map<std::pair<int, int>, float> map0;
    for (const auto& kp : k0) {
        map0[{ static_cast<int>(kp.x), static_cast<int>(kp.y) }] = kp.response;
    }
    std::size_t matched = 0;
    for (const auto& kp : k1) {
        auto it = map0.find({ static_cast<int>(kp.x), static_cast<int>(kp.y) });
        if (it != map0.end() && sameFloatBits(it->second, kp.response)) {
            ++matched;
        }
    }
    return 100.0 * static_cast<double>(matched) / static_cast<double>(k0.size());
}
#endif

std::string fmtDouble(double val, int prec = 2) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << val;
    return oss.str();
}

void writeCsvReport(const fs::path& csv_path, const std::vector<PairBenchRow>& rows) {
    std::ofstream out(csv_path, std::ios::out | std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open CSV file for writing: " + csv_path.string());
    }
    out << "size,resolution,pair_id,kp_left,kp_right,"
        << "v0_filter_ms,v0_circle_ms,v0_score_ms,v0_nms_ms,v0_topk_ms,v0_total_ms,"
        << "has_v1,v1_score_ms,v1_nms_ms,v1_bitonic_ms,v1_kernel_ms,v1_transfer_ms,v1_total_ms,"
        << "speedup_kernel,speedup_total,v1_min_overlap_pct,v1_deterministic\n";

    for (const auto& r : rows) {
        const double sp_k = (r.has_v1 && r.v1_kernel_ms > 1e-9) ? (r.v0_total_ms / r.v1_kernel_ms) : 0.0;
        const double sp_t = (r.has_v1 && r.v1_total_ms > 1e-9) ? (r.v0_total_ms / r.v1_total_ms) : 0.0;
        out << r.size << "," << r.resolution << "," << r.pair_id << ","
            << r.kp_left << "," << r.kp_right << ","
            << fmtDouble(r.v0_filter_ms, 3) << ","
            << fmtDouble(r.v0_circle_ms, 3) << ","
            << fmtDouble(r.v0_score_ms, 3) << ","
            << fmtDouble(r.v0_nms_ms, 3) << ","
            << fmtDouble(r.v0_topk_ms, 3) << ","
            << fmtDouble(r.v0_total_ms, 3) << ","
            << (r.has_v1 ? 1 : 0) << ",";
        if (r.has_v1) {
            out << fmtDouble(r.v1_score_ms, 3) << ","
                << fmtDouble(r.v1_nms_ms, 3) << ","
                << fmtDouble(r.v1_topk_ms, 3) << ","
                << fmtDouble(r.v1_kernel_ms, 3) << ","
                << fmtDouble(r.v1_transfer_ms, 3) << ","
                << fmtDouble(r.v1_total_ms, 3) << ","
                << fmtDouble(sp_k, 2) << ","
                << fmtDouble(sp_t, 2) << ","
                << fmtDouble(r.v1_min_overlap_pct, 2) << ","
                << (r.v1_deterministic ? "true" : "false") << "\n";
        } else {
            out << ",,,,,,,,,\n";
        }
    }
}

void writeMarkdownReport(
    const fs::path& md_path,
    const std::string& dataset_str,
    int timed_runs,
    bool v1_enabled,
    const std::vector<PairBenchRow>& rows
) {
    std::ofstream out(md_path, std::ios::out | std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open Markdown report for writing: " + md_path.string());
    }

    out << "# Báo cáo Benchmark Stage 2 (FAST-9): V0 (CPU) vs V1 (Basic CUDA)\n\n";
    out << "- **Dataset:** `" << dataset_str << "` (5 cặp `standard` × 3 độ phân giải = 15 cặp / 30 ảnh)\n";
    out << "- **Cấu hình FAST:** `threshold = 20`, `consecutive_pixels = 9`, `use_nms = true`, `nms_radius = 3` (7×7), `max_keypoints = 5000`\n";
    out << "- **Giao thức đo:** `1 warmup + " << timed_runs << " timed runs` mỗi cặp ảnh (tổng thời gian 2 ảnh Left + Right, không tính Disk I/O và Stage 1)\n";
    out << "- **GPU Device:** `" << getActiveGpuDeviceName() << "`\n";
    out << "- **Trạng thái V1 CUDA:** "
        << (v1_enabled ? "**Đã biên dịch & đo trực tiếp trên GPU (`HAVE_CUDA=1`)**"
                       : "**Chưa kích hoạt (`HAVE_CUDA=0` — máy hiện chưa có `nvcc`; chỉ đo V0 CPU thực tế, không ước lượng giả V1)**")
        << "\n\n";

    // Summary table by resolution
    out << "## 1. Tổng hợp thời gian trung bình theo độ phân giải (ms / cặp 2 ảnh)\n\n";
    if (v1_enabled) {
        out << "| Độ phân giải | Số cặp | V0 CPU (ms) | V1 Kernel (ms) | V1 Transfer (ms) | V1 Total (ms) | Speedup (Kernel) | Speedup (Total) | Min Overlap vs V0 | Tất định |\n";
        out << "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|\n";
    } else {
        out << "| Độ phân giải | Số cặp | V0 Filter (ms) | V0 Circle (ms) | V0 Score (ms) | V0 NMS (ms) | V0 Top-K (ms) | **V0 Total (ms)** | V1 CUDA |\n";
        out << "|---|---:|---:|---:|---:|---:|---:|---:|:---:|\n";
    }

    const std::vector<ResolutionSpec> specs = {
        { "small", "1280x720" },
        { "medium", "1920x1080" },
        { "large", "3840x2160" }
    };

    for (const auto& sp : specs) {
        std::vector<PairBenchRow> sub;
        for (const auto& r : rows) {
            if (r.size == sp.name) {
                sub.push_back(r);
            }
        }
        if (sub.empty()) {
            continue;
        }
        const double n = static_cast<double>(sub.size());
        double s_v0_f = 0.0, s_v0_c = 0.0, s_v0_s = 0.0, s_v0_n = 0.0, s_v0_t = 0.0, s_v0 = 0.0;
        double s_v1_k = 0.0, s_v1_x = 0.0, s_v1_tot = 0.0;
        double min_ov = 100.0;
        bool all_det = true;
        for (const auto& r : sub) {
            s_v0_f += r.v0_filter_ms;
            s_v0_c += r.v0_circle_ms;
            s_v0_s += r.v0_score_ms;
            s_v0_n += r.v0_nms_ms;
            s_v0_t += r.v0_topk_ms;
            s_v0 += r.v0_total_ms;
            s_v1_k += r.v1_kernel_ms;
            s_v1_x += r.v1_transfer_ms;
            s_v1_tot += r.v1_total_ms;
            if (r.has_v1) {
                min_ov = std::min(min_ov, r.v1_min_overlap_pct);
                all_det = all_det && r.v1_deterministic;
            }
        }
        const double avg_v0 = s_v0 / n;
        if (v1_enabled) {
            const double avg_k = s_v1_k / n;
            const double avg_x = s_v1_x / n;
            const double avg_tot = s_v1_tot / n;
            out << "| `" << sp.name << "` (" << sp.suffix << ") | " << sub.size()
                << " | " << fmtDouble(avg_v0)
                << " | " << fmtDouble(avg_k)
                << " | " << fmtDouble(avg_x)
                << " | " << fmtDouble(avg_tot)
                << " | **" << fmtDouble(avg_v0 / std::max(1e-6, avg_k)) << "×**"
                << " | **" << fmtDouble(avg_v0 / std::max(1e-6, avg_tot)) << "×**"
                << " | " << fmtDouble(min_ov) << "%"
                << " | " << (all_det ? "100% PASS" : "FAIL") << " |\n";
        } else {
            out << "| `" << sp.name << "` (" << sp.suffix << ") | " << sub.size()
                << " | " << fmtDouble(s_v0_f / n)
                << " | " << fmtDouble(s_v0_c / n)
                << " | " << fmtDouble(s_v0_s / n)
                << " | " << fmtDouble(s_v0_n / n)
                << " | " << fmtDouble(s_v0_t / n)
                << " | **" << fmtDouble(avg_v0) << "**"
                << " | `N/A (HAVE_CUDA=0)` |\n";
        }
    }

    // Per-pair breakdown
    out << "\n## 2. Chi tiết từng cặp ảnh\n\n";
    if (v1_enabled) {
        out << "| Size | Pair | KP (L / R) | V0 Total (ms) | V1 Score (ms) | V1 NMS (ms) | V1 Bitonic (ms) | V1 Kernel (ms) | Transfer (ms) | Speedup (Kernel) | Overlap |\n";
        out << "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n";
        for (const auto& r : rows) {
            out << "| " << r.size << " | `" << r.pair_id << "` | " << r.kp_left << " / " << r.kp_right
                << " | " << fmtDouble(r.v0_total_ms)
                << " | " << fmtDouble(r.v1_score_ms)
                << " | " << fmtDouble(r.v1_nms_ms)
                << " | " << fmtDouble(r.v1_topk_ms)
                << " | " << fmtDouble(r.v1_kernel_ms)
                << " | " << fmtDouble(r.v1_transfer_ms)
                << " | " << fmtDouble(r.v0_total_ms / std::max(1e-6, r.v1_kernel_ms)) << "×"
                << " | " << fmtDouble(r.v1_min_overlap_pct) << "% |\n";
        }
    } else {
        out << "| Size | Pair | KP (L / R) | Filter (ms) | Circle (ms) | Score (ms) | NMS (ms) | Top-K (ms) | **V0 Total (ms)** |\n";
        out << "|---|---|---|---:|---:|---:|---:|---:|---:|\n";
        for (const auto& r : rows) {
            out << "| " << r.size << " | `" << r.pair_id << "` | " << r.kp_left << " / " << r.kp_right
                << " | " << fmtDouble(r.v0_filter_ms)
                << " | " << fmtDouble(r.v0_circle_ms)
                << " | " << fmtDouble(r.v0_score_ms)
                << " | " << fmtDouble(r.v0_nms_ms)
                << " | " << fmtDouble(r.v0_topk_ms)
                << " | **" << fmtDouble(r.v0_total_ms) << "** |\n";
        }
    }
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        int timed_runs = 5;
        fs::path dataset_root;
        fs::path out_dir("output/stage2_bench");

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--runs" && i + 1 < argc) {
                timed_runs = std::max(1, std::stoi(argv[++i]));
            } else if (arg == "--dataset" && i + 1 < argc) {
                dataset_root = fs::path(argv[++i]);
            } else if (arg == "--out" && i + 1 < argc) {
                out_dir = fs::path(argv[++i]);
            }
        }

        if (dataset_root.empty()) {
            if (fs::exists("datasets/processed/small/standard")) {
                dataset_root = fs::path("datasets/processed");
            } else if (fs::exists("data/processed/small/standard")) {
                dataset_root = fs::path("data/processed");
            } else {
                std::cerr << "[ERROR] Neither datasets/processed/ nor data/processed/ found.\n";
                return 1;
            }
        }

        const bool v1_enabled =
#if HAVE_CUDA
            cudaIsAvailable();
#else
            false;
#endif

        std::cout << "=============================================================================\n";
        std::cout << "  STAGE 2 (FAST-9) BENCHMARK: V0 (CPU) vs V1 (Basic CUDA)\n";
        std::cout << "  GPU Device : " << getActiveGpuDeviceName() << "\n";
        std::cout << "  HAVE_CUDA  : " << HAVE_CUDA << " (V1 active: " << (v1_enabled ? "YES" : "NO") << ")\n";
        std::cout << "  Dataset    : " << dataset_root.string() << "\n";
        std::cout << "  Protocol   : 1 warmup + " << timed_runs << " timed runs per pair (Left + Right)\n";
        std::cout << "=============================================================================\n";

        FASTConfig fast_cfg;
        fast_cfg.threshold = 20;
        fast_cfg.consecutive_pixels = 9;
        fast_cfg.use_nms = true;
        fast_cfg.nms_radius = 3;
        fast_cfg.max_keypoints = 5000;

        const std::vector<ResolutionSpec> resolutions = {
            { "small",  "1280x720" },
            { "medium", "1920x1080" },
            { "large",  "3840x2160" }
        };

        V0PreprocessingController prep;
        std::vector<PairBenchRow> all_rows;

        for (const auto& res : resolutions) {
            const fs::path dir = dataset_root / res.name / "standard";
            if (!fs::exists(dir)) {
                continue;
            }

            std::vector<fs::path> left_files;
            for (const auto& entry : fs::directory_iterator(dir)) {
                const std::string fname = entry.path().filename().string();
                if (fname.find("_left_" + res.suffix + ".jpg") != std::string::npos) {
                    left_files.push_back(entry.path());
                }
            }
            std::sort(left_files.begin(), left_files.end());

            std::cout << "\n--- [" << res.name << " " << res.suffix << "] (" << left_files.size() << " pairs) ---\n";

            double sum_v0 = 0.0;
            double sum_v0_f = 0.0, sum_v0_c = 0.0, sum_v0_s = 0.0, sum_v0_n = 0.0, sum_v0_t = 0.0;
            double sum_v1_k = 0.0, sum_v1_x = 0.0, sum_v1_tot = 0.0;
            int count = 0;

            for (const auto& left_path : left_files) {
                std::string right_str = left_path.string();
                const std::size_t pos = right_str.rfind("_left_");
                if (pos == std::string::npos) {
                    continue;
                }
                right_str.replace(pos, 6, "_right_");
                if (!fs::exists(right_str)) {
                    continue;
                }

                const std::string fname = left_path.filename().string();
                const std::string pair_id = fname.substr(0, fname.find("_left_"));

                ColorImage img_a;
                ColorImage img_b;
                if (!img_a.load(left_path.string()) || !img_b.load(right_str)) {
                    throw std::runtime_error("Failed to load pair: " + pair_id);
                }

                // Stage 1 preprocessing (outside Stage 2 timing)
                const Stage2Input s2_a(prep.V0_grayscaleThenBlur(Stage1Input(img_a, "A")));
                const Stage2Input s2_b(prep.V0_grayscaleThenBlur(Stage1Input(img_b, "B")));

                // Warmup V0
                V0FASTController v0_ctrl(fast_cfg);
                const Stage2Output warm_v0_a = v0_ctrl.V0_keypoint_detection_FAST(s2_a);
                const Stage2Output warm_v0_b = v0_ctrl.V0_keypoint_detection_FAST(s2_b);

                // Timed runs V0
                v0_ctrl.resetTiming();
                for (int r = 0; r < timed_runs; ++r) {
                    (void)v0_ctrl.V0_keypoint_detection_FAST(s2_a);
                    (void)v0_ctrl.V0_keypoint_detection_FAST(s2_b);
                }
                const FASTTiming t0 = v0_ctrl.getTiming();
                const double inv_runs = 1.0 / static_cast<double>(timed_runs);

                PairBenchRow row;
                row.size = res.name;
                row.resolution = res.suffix;
                row.pair_id = pair_id;
                row.kp_left = static_cast<int>(warm_v0_a.getKeypointCount());
                row.kp_right = static_cast<int>(warm_v0_b.getKeypointCount());
                row.v0_filter_ms = t0.candidate_filter_time_ms * inv_runs;
                row.v0_circle_ms = t0.circle_test_time_ms * inv_runs;
                row.v0_score_ms = t0.score_calculation_time_ms * inv_runs;
                row.v0_nms_ms = t0.nms_time_ms * inv_runs;
                row.v0_topk_ms = t0.topk_selection_time_ms * inv_runs;
                row.v0_total_ms = t0.stage_total_time_ms * inv_runs;

#if HAVE_CUDA
                if (v1_enabled) {
                    // Warmup + correctness + determinism verification
                    const Stage2Output v1_a1 = V1_keypoint_detection_FAST(s2_a, fast_cfg);
                    const Stage2Output v1_a2 = V1_keypoint_detection_FAST(s2_a, fast_cfg);
                    const Stage2Output v1_b1 = V1_keypoint_detection_FAST(s2_b, fast_cfg);
                    const Stage2Output v1_b2 = V1_keypoint_detection_FAST(s2_b, fast_cfg);

                    row.has_v1 = true;
                    row.v1_deterministic = checkDeterminism(v1_a1, v1_a2) && checkDeterminism(v1_b1, v1_b2);
                    row.v1_min_overlap_pct = std::min(
                        computeTopKOverlapPct(warm_v0_a, v1_a1),
                        computeTopKOverlapPct(warm_v0_b, v1_b1)
                    );

                    double acc_score = 0.0;
                    double acc_nms = 0.0;
                    double acc_topk = 0.0;
                    double acc_kernel = 0.0;
                    double acc_xfer = 0.0;
                    for (int r = 0; r < timed_runs; ++r) {
                        FASTTiming ta{};
                        FASTTiming tb{};
                        double xfer = 0.0;
                        (void)V1_keypoint_detection_FAST(s2_a, fast_cfg, &ta, &xfer);
                        (void)V1_keypoint_detection_FAST(s2_b, fast_cfg, &tb, &xfer);
                        acc_score += ta.score_calculation_time_ms + tb.score_calculation_time_ms;
                        acc_nms += ta.nms_time_ms + tb.nms_time_ms;
                        acc_topk += ta.topk_selection_time_ms + tb.topk_selection_time_ms;
                        acc_kernel += ta.stage_total_time_ms + tb.stage_total_time_ms;
                        acc_xfer += xfer;
                    }
                    row.v1_score_ms = acc_score * inv_runs;
                    row.v1_nms_ms = acc_nms * inv_runs;
                    row.v1_topk_ms = acc_topk * inv_runs;
                    row.v1_kernel_ms = acc_kernel * inv_runs;
                    row.v1_transfer_ms = acc_xfer * inv_runs;
                    row.v1_total_ms = row.v1_kernel_ms + row.v1_transfer_ms;
                }
#endif

                all_rows.push_back(row);
                sum_v0 += row.v0_total_ms;
                sum_v0_f += row.v0_filter_ms;
                sum_v0_c += row.v0_circle_ms;
                sum_v0_s += row.v0_score_ms;
                sum_v0_n += row.v0_nms_ms;
                sum_v0_t += row.v0_topk_ms;
                sum_v1_k += row.v1_kernel_ms;
                sum_v1_x += row.v1_transfer_ms;
                sum_v1_tot += row.v1_total_ms;
                ++count;

                std::cout << std::fixed << std::setprecision(2)
                          << "  " << std::left << std::setw(15) << row.pair_id
                          << " | KP=" << std::setw(4) << row.kp_left << "/" << std::setw(4) << row.kp_right
                          << " | V0=" << std::setw(7) << row.v0_total_ms << " ms"
                          << " (flt=" << row.v0_filter_ms << ", cir=" << row.v0_circle_ms
                          << ", scr=" << row.v0_score_ms << ", nms=" << row.v0_nms_ms
                          << ", topk=" << row.v0_topk_ms << ")";
                if (row.has_v1) {
                    std::cout << " | V1_k=" << row.v1_kernel_ms << " ms"
                              << " (scr=" << row.v1_score_ms << ", nms=" << row.v1_nms_ms
                              << ", bit=" << row.v1_topk_ms << ")"
                              << " | xfer=" << row.v1_transfer_ms << " ms"
                              << " | sp_k=" << (row.v0_total_ms / std::max(1e-6, row.v1_kernel_ms)) << "x"
                              << " | ov=" << row.v1_min_overlap_pct << "%";
                }
                std::cout << "\n";
            }

            if (count > 0) {
                const double inv_c = 1.0 / static_cast<double>(count);
                std::cout << std::fixed << std::setprecision(2)
                          << "  >> AVG [" << res.name << "]: "
                          << "V0=" << (sum_v0 * inv_c) << " ms"
                          << " (flt=" << (sum_v0_f * inv_c) << ", cir=" << (sum_v0_c * inv_c)
                          << ", scr=" << (sum_v0_s * inv_c) << ", nms=" << (sum_v0_n * inv_c)
                          << ", topk=" << (sum_v0_t * inv_c) << ")";
                if (v1_enabled) {
                    const double ak = sum_v1_k * inv_c;
                    const double ax = sum_v1_x * inv_c;
                    const double at = sum_v1_tot * inv_c;
                    std::cout << " | V1_kernel=" << ak << " ms | xfer=" << ax << " ms | V1_total=" << at << " ms"
                              << " | Speedup(k)=" << ((sum_v0 * inv_c) / std::max(1e-6, ak)) << "x"
                              << " | Speedup(tot)=" << ((sum_v0 * inv_c) / std::max(1e-6, at)) << "x";
                }
                std::cout << "\n";
            }
        }

        fs::create_directories(out_dir);
        const fs::path csv_path = out_dir / "stage2_v0_v1_benchmark.csv";
        const fs::path md_path = out_dir / "stage2_v0_v1_report.md";
        writeCsvReport(csv_path, all_rows);
        writeMarkdownReport(md_path, dataset_root.string(), timed_runs, v1_enabled, all_rows);

        std::cout << "\n=============================================================================\n";
        std::cout << "Saved CSV report     : " << csv_path.string() << "\n";
        std::cout << "Saved Markdown report: " << md_path.string() << "\n";
        if (!v1_enabled) {
            std::cout << "\n[NOTE] V1 CUDA was skipped because HAVE_CUDA=0 (nvcc not found on this machine).\n"
                      << "To measure both V0 and V1 side-by-side on a CUDA GPU / Google Colab:\n"
                      << "  cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release\n"
                      << "  cmake --build build-cuda --config Release --target bench_stage2_v0_v1 -j\n"
                      << "  ./build-cuda/bench_stage2_v0_v1 --runs 5\n";
        }
        std::cout << "=============================================================================\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] " << ex.what() << "\n";
        return 1;
    }
}
