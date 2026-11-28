"""
@file benchmark_utils.py
@brief Python helpers for benchmark execution, timing data collection, and Amdahl analysis.
@authors Hoàng Ngọc (23120146)
@date 2026-10-26
"""

"""Tiện ích chạy thực nghiệm V0 (./stitch), thu thập thời gian từng stage & hàm con,
kiểm chứng độ chính xác Homography và lập bảng/biểu đồ phân tích hiệu năng cho Section 5.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Iterable

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from . import dataset_utils as du

# ---------------------------------------------------------------------------
# Định nghĩa cấu trúc cây thời gian (Tổng Stage + các hàm con trong struct Timing)
# ---------------------------------------------------------------------------

TIMING_ROWS: list[tuple[str, str, str, int]] = [
    # (key, Nhóm Stage, Tên hiển thị trong bảng, level: 0=Stage tổng, 1=Hàm con, 2=Tổng pipeline)
    ("stage1_prep_ms", "Stage 1", "Stage 1: Tiền xử lý (Preprocessing — Tổng)", 0),
    ("s1_grayscale_ms", "Stage 1", "Chuyển đổi ảnh xám (grayscale_time_ms)", 1),
    ("s1_blur_ms", "Stage 1", "Làm mờ Gaussian 5×5 (blur_time_ms)", 1),
    ("stage2_fast_ms", "Stage 2", "Stage 2: Phát hiện góc FAST-9 (Tổng)", 0),
    ("s2_candidate_filter_ms", "Stage 2", "Lọc nhanh 4 điểm cực (candidate_filter_time_ms)", 1),
    ("s2_circle_test_ms", "Stage 2", "Kiểm tra vòng tròn 16 pixel (circle_test_time_ms)", 1),
    ("s2_score_ms", "Stage 2", "Tính điểm phản hồi góc (score_calculation_time_ms)", 1),
    ("s2_nms_ms", "Stage 2", "Khử cực đại địa phương NMS (nms_time_ms)", 1),
    ("s2_topk_ms", "Stage 2", "Chọn lọc Top-K keypoints (topk_selection_time_ms)", 1),
    ("stage3_brief_ms", "Stage 3", "Stage 3: Mô tả đặc trưng BRIEF-256 (Tổng)", 0),
    ("s3_pattern_ms", "Stage 3", "Sinh mẫu kiểm thử nhị phân (pattern_ms)", 1),
    ("s3_border_check_ms", "Stage 3", "Kiểm tra biên ảnh (border_check_ms)", 1),
    ("s3_descriptor_ms", "Stage 3", "So sánh & đóng gói 256-bit (descriptor_ms)", 1),
    ("stage4_matching_ms", "Stage 4", "Stage 4: So khớp Brute-Force Hamming (Tổng)", 0),
    ("s4_validation_ms", "Stage 4", "Kiểm tra dữ liệu đầu vào (validation_ms)", 1),
    ("s4_hamming_ms", "Stage 4", "Tính khoảng cách Hamming (hamming_ms)", 1),
    ("s4_search_ms", "Stage 4", "Tìm kiếm láng giềng 1-NN / 2-NN (search_ms)", 1),
    ("s4_filtering_ms", "Stage 4", "Lọc Lowe's Ratio & sắp xếp (filtering_ms)", 1),
    ("stage5_homography_ms", "Stage 5", "Stage 5: Ước lượng Homography RANSAC (Tổng)", 0),
    ("s5_sampling_ms", "Stage 5", "Lấy mẫu 4 điểm & kiểm tra suy biến (sampling_ms)", 1),
    ("s5_dlt_solve_ms", "Stage 5", "Giải hệ phương trình DLT 8×8 (dlt_solve_ms)", 1),
    ("s5_evaluation_ms", "Stage 5", "Tính sai số chiếu & đếm inliers (evaluation_ms)", 1),
    ("stage6_warping_ms", "Stage 6", "Stage 6: Warping & Feather Blending (Tổng)", 0),
    ("s6_canvas_ms", "Stage 6", "Tính khung bao Canvas & tịnh tiến (canvas_ms)", 1),
    ("s6_warping_ms", "Stage 6", "Ánh xạ ngược nội suy song tuyến (warping_ms)", 1),
    ("s6_blending_ms", "Stage 6", "Hòa trộn chuyển mờ Feathering (blending_ms)", 1),
    ("total_kernel_ms", "Tổng cộng", "Tổng thời gian xử lý thuần (Total Processing Time)", 2),
]

STAGE_MAIN_ROWS: list[tuple[str, str]] = [
    ("stage1_prep_ms", "Stage 1: Preprocessing (Grayscale + Blur 5×5)"),
    ("stage2_fast_ms", "Stage 2: Keypoint Detection (FAST-9 + NMS)"),
    ("stage3_brief_ms", "Stage 3: Feature Description (BRIEF-256)"),
    ("stage4_matching_ms", "Stage 4: Feature Matching (Brute-Force Hamming)"),
    ("stage5_homography_ms", "Stage 5: Homography Estimation (RANSAC DLT)"),
    ("stage6_warping_ms", "Stage 6: Warping & Blending (Inverse + Feather)"),
]


def find_project_root(data_dir: Path | None = None) -> Path:
    """Tìm thư mục gốc của project chứa CMakeLists.txt."""
    candidates = []
    if data_dir is not None:
        candidates.append(Path(data_dir).resolve().parent)
    candidates.extend([Path.cwd(), *Path.cwd().parents, Path("/content/parallel-programing")])
    for cand in candidates:
        if (cand / "CMakeLists.txt").is_file():
            return cand.resolve()
    return Path.cwd().resolve()


def find_stitch_binary(root: Path) -> Path:
    """Tìm file thực thi ./stitch hoặc build/stitch."""
    suffix = ".exe" if os.name == "nt" else ""
    for cand in [
        root / f"stitch{suffix}",
        root / "build" / f"stitch{suffix}",
        root / "build" / "Release" / f"stitch{suffix}",
    ]:
        if cand.is_file():
            return cand
    raise FileNotFoundError("Không tìm thấy file thực thi stitch. Hãy biên dịch project trước.")


# ---------------------------------------------------------------------------
# 1. Kiểm chứng tính đúng đắn (Correctness) trên cặp ảnh tổng hợp (Synthetic Pair)
# ---------------------------------------------------------------------------

def evaluate_synthetic_homography(
    data_dir: Path,
    output_dir: Path | None = None,
    pair_id: str = "site_03_pair_01",
    size: str = "small",
    runs: int = 3,
) -> tuple[pd.DataFrame, dict]:
    """Tạo cặp ảnh tổng hợp (synthetic pair) từ một ảnh thực bằng ma trận Homography
    biết trước H_gt, chạy ./stitch --version 0 và tính sai số giữa H_v0 và H_gt.
    """
    root = find_project_root(data_dir)
    stitch_bin = find_stitch_binary(root)
    if output_dir is None:
        output_dir = root / "output" / "v0" / "synthetic"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    meta, _ = du.load_metadata(data_dir)
    row = meta[(meta["pair_id"] == pair_id) & (meta["size"] == size)].iloc[0]
    src_path = Path(data_dir) / row["left_image"]
    img_bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    h, w = img_bgr.shape[:2]

    # Phép biến đổi phối cảnh tổng hợp đã biết H_B_to_A (xoay nhẹ + dịch ngang + phối cảnh nhỏ)
    angle_rad = np.deg2rad(3.5)
    cos_a, sin_a = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    tx, ty = 140.0, -18.0
    H_gt = np.array(
        [
            [cos_a, -sin_a, tx],
            [sin_a, cos_a, ty],
            [1.2e-5, -0.8e-5, 1.0],
        ],
        dtype=np.float64,
    )
    H_gt /= H_gt[2, 2]

    # Tạo ảnh B tổng hợp sao cho p_A ~ H_gt * p_B  =>  warp A bằng H_A_to_B = inv(H_gt)
    H_inv = np.linalg.inv(H_gt)
    syn_b = cv2.warpPerspective(img_bgr, H_inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    syn_a_path = output_dir / f"{pair_id}_synthetic_left_{w}x{h}.png"
    syn_b_path = output_dir / f"{pair_id}_synthetic_right_{w}x{h}.png"
    syn_out_path = output_dir / f"{pair_id}_synthetic_v0_{w}x{h}.jpg"
    syn_json_path = syn_out_path.with_suffix(".json")

    cv2.imwrite(str(syn_a_path), img_bgr)
    cv2.imwrite(str(syn_b_path), syn_b)

    subprocess.run(
        [
            str(stitch_bin),
            str(syn_a_path),
            str(syn_b_path),
            str(syn_out_path),
            "--version",
            "0",
            "--runs",
            str(runs),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )

    with open(syn_json_path, "r", encoding="utf-8") as f:
        res_json = json.load(f)

    H_v0 = np.array(res_json["homography"], dtype=np.float64).reshape(3, 3)
    H_v0 /= H_v0[2, 2]

    # Sai số chuẩn Frobenius trên ma trận đã chuẩn hóa h22 = 1
    diff_H = H_v0 - H_gt
    frob_norm_err = float(np.linalg.norm(diff_H, ord="fro"))
    max_abs_err = float(np.max(np.abs(diff_H)))

    # Sai số chiếu 4 góc vùng chồng lấp hợp lệ của ảnh B sang hệ tọa độ ảnh A (pixel)
    corners_b = np.array(
        [[180.0, 120.0, 1.0], [w - 220.0, 120.0, 1.0], [w - 220.0, h - 120.0, 1.0], [180.0, h - 120.0, 1.0]],
        dtype=np.float64,
    )
    proj_gt = (H_gt @ corners_b.T).T
    proj_gt = proj_gt[:, :2] / proj_gt[:, 2:3]
    proj_v0 = (H_v0 @ corners_b.T).T
    proj_v0 = proj_v0[:, :2] / proj_v0[:, 2:3]
    corner_errors = np.linalg.norm(proj_v0 - proj_gt, axis=1)

    summary_df = pd.DataFrame(
        [
            ("Cặp ảnh gốc dùng tạo mẫu tổng hợp", f"{pair_id} ({w}×{h})"),
            ("Số keypoints phát hiện (Ảnh A / Ảnh B)", f"{res_json['keypoints_left']} / {res_json['keypoints_right']}"),
            ("Số cặp khớp (Matches) / Inliers RANSAC", f"{res_json['raw_matches']} / {res_json['inliers']} ({100.0 * res_json['inliers'] / max(1, res_json['raw_matches']):.1f}%)"),
            ("Sai số chuẩn Frobenius ||H_V0 - H_GT||_F", f"{frob_norm_err:.6f}"),
            ("Sai số phần tử lớn nhất max|H_V0 - H_GT|", f"{max_abs_err:.6f}"),
            ("Sai số chiếu trung bình trên tập Inliers (px)", f"{res_json['avg_inlier_error']:.4f} px"),
            ("Sai số chiếu trung bình 4 góc kiểm tra (px)", f"{float(np.mean(corner_errors)):.4f} px"),
            ("Sai số chiếu cực đại 4 góc kiểm tra (px)", f"{float(np.max(corner_errors)):.4f} px"),
        ],
        columns=["Chỉ số kiểm chứng độ chính xác (Synthetic Pair)", "Giá trị đạt được (V0)"],
    )

    info = {
        "H_gt": H_gt,
        "H_v0": H_v0,
        "syn_a_path": syn_a_path,
        "syn_b_path": syn_b_path,
        "syn_out_path": syn_out_path,
        "corner_errors": corner_errors,
        "json": res_json,
    }
    return summary_df, info


# ---------------------------------------------------------------------------
# 2. Chạy Benchmark V0 trên toàn bộ các độ phân giải và lưu ảnh vào output/
# ---------------------------------------------------------------------------

def run_v0_benchmark_suite(
    data_dir: Path,
    output_root: Path | None = None,
    sizes: Iterable[str] = ("small", "medium", "large"),
    categories: Iterable[str] = ("standard",),
    runs_per_size: dict[str, int] | None = None,
    force_rerun: bool = False,
) -> pd.DataFrame:
    """Chạy ./stitch --version 0 trên các cặp ảnh theo từng độ phân giải,
    lưu ảnh panorama (.jpg) và thông số chi tiết (.json) vào thư mục output/v0/.
    """
    root = find_project_root(data_dir)
    stitch_bin = find_stitch_binary(root)
    if output_root is None:
        output_root = root / "output" / "v0"
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if runs_per_size is None:
        runs_per_size = {"small": 5, "medium": 3, "large": 1}

    meta, _ = du.load_metadata(data_dir)
    sub_meta = meta[meta["size"].isin(list(sizes)) & meta["category"].isin(list(categories))].copy()

    records: list[dict] = []
    for _, row in sub_meta.iterrows():
        pair_id = row["pair_id"]
        size = row["size"]
        category = row["category"]
        res_str = row["resolution"]
        runs = int(runs_per_size.get(size, 3))

        left_path = Path(data_dir) / row["left_image"]
        right_path = Path(data_dir) / row["right_image"]
        out_dir = output_root / size / category
        out_dir.mkdir(parents=True, exist_ok=True)

        out_img = out_dir / f"{pair_id}_v0_{res_str}.jpg"
        out_json = out_dir / f"{pair_id}_v0_{res_str}.json"

        if force_rerun or not (out_img.is_file() and out_json.is_file()):
            proc = subprocess.run(
                [
                    str(stitch_bin),
                    str(left_path),
                    str(right_path),
                    str(out_img),
                    "--version",
                    "0",
                    "--runs",
                    str(runs),
                ],
                cwd=root,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0 or not out_json.is_file():
                records.append(
                    {
                        "pair_id": pair_id,
                        "site": row["site"],
                        "category": category,
                        "size": size,
                        "resolution": res_str,
                        "status": "failed",
                        "output_image": "",
                    }
                )
                continue

        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        rec = {
            "pair_id": pair_id,
            "site": row["site"],
            "category": category,
            "size": size,
            "resolution": res_str,
            "status": "ok",
            "runs": data.get("runs", runs),
            "keypoints_left": data["keypoints_left"],
            "keypoints_right": data["keypoints_right"],
            "raw_matches": data["raw_matches"],
            "inliers": data["inliers"],
            "inlier_ratio_pct": round(100.0 * data["inliers"] / max(1, data["raw_matches"]), 2),
            "avg_inlier_error": round(float(data.get("avg_inlier_error", 0.0)), 4),
            "panorama_w": data["panorama_width"],
            "panorama_h": data["panorama_height"],
            "io_read_ms": data["io_read_ms"],
            "io_write_ms": data["io_write_ms"],
            "end_to_end_ms": data["end_to_end_ms"],
            "output_image": out_img.relative_to(root).as_posix(),
            "output_json": out_json.relative_to(root).as_posix(),
        }
        for key, _, _, _ in TIMING_ROWS:
            rec[key] = float(data["avg"].get(key, 0.0))
            rec[f"min_{key}"] = float(data["min"].get(key, 0.0))
        records.append(rec)

    df = pd.DataFrame(records)
    csv_path = output_root / "v0_benchmark_summary.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return df


# ---------------------------------------------------------------------------
# 3. Lập bảng thời gian chi tiết (Tổng Stage + hàm con) cho từng độ phân giải
# ---------------------------------------------------------------------------

def build_size_timing_table(df: pd.DataFrame, size: str) -> pd.DataFrame:
    """Tạo bảng đo thời gian chi tiết (gồm tổng từng Stage và toàn bộ hàm con trong
    cấu trúc Timing) cho một độ phân giải cụ thể ('small', 'medium' hoặc 'large').
    """
    sub = df[(df["size"] == size) & (df["status"] == "ok")].sort_values("pair_id").reset_index(drop=True)
    pair_ids = list(sub["pair_id"])
    total_avg_all = float(sub["total_kernel_ms"].mean()) if len(sub) > 0 else 1.0

    rows = []
    for key, stage_group, label, level in TIMING_ROWS:
        vals = [float(sub.loc[i, key]) for i in range(len(sub))]
        min_vals = [float(sub.loc[i, f"min_{key}"]) for i in range(len(sub))]
        avg_ms = float(np.mean(vals)) if vals else 0.0
        min_ms = float(np.mean(min_vals)) if min_vals else 0.0
        share_pct = 100.0 * avg_ms / max(1e-9, total_avg_all)

        row_dict: dict[str, object] = {
            "Nhóm": stage_group,
            "Stage / Hàm con trong cấu trúc Timing": label,
            "Loại": "Tổng Stage" if level == 0 else ("Tổng Pipeline" if level == 2 else "Hàm con"),
        }
        for pid, v in zip(pair_ids, vals):
            short_id = pid.replace("_pair_01", "")
            row_dict[f"{short_id} (ms)"] = round(v, 3)

        row_dict["Trung bình (ms)"] = round(avg_ms, 3)
        row_dict["Min TB (ms)"] = round(min_ms, 3)
        row_dict["Tỉ trọng (%)"] = round(share_pct, 2)
        rows.append(row_dict)

    return pd.DataFrame(rows)


def style_size_timing_table(table_df: pd.DataFrame):
    """Định dạng bảng thời gian của một độ phân giải: tô đậm các dòng Tổng Stage và Tổng Pipeline."""
    num_cols = [c for c in table_df.columns if c.endswith("(ms)")]
    fmt_dict = {c: "{:.2f}" for c in num_cols}
    fmt_dict["Tỉ trọng (%)"] = "{:.2f}%"

    def _highlight_row(row):
        if row["Loại"] == "Tổng Pipeline":
            return ["font-weight: bold; background-color: rgba(25, 118, 210, 0.18);"] * len(row)
        if row["Loại"] == "Tổng Stage":
            return ["font-weight: bold; background-color: rgba(120, 144, 156, 0.14);"] * len(row)
        return [""] * len(row)

    return table_df.style.apply(_highlight_row, axis=1).format(fmt_dict).hide(axis="index")


# ---------------------------------------------------------------------------
# 4. Bảng so sánh thời gian chạy giữa các Stage qua 3 độ phân giải & Amdahl
# ---------------------------------------------------------------------------

def build_stage_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    """Lập bảng so sánh thời gian chạy trung bình (ms), tỉ trọng (%) và hệ số tăng
    theo độ phân giải giữa 6 Stage trên cả 3 bộ small, medium, large.
    """
    ok_df = df[df["status"] == "ok"].copy()
    means_by_size = {
        sz: ok_df[ok_df["size"] == sz].mean(numeric_only=True)
        for sz in ("small", "medium", "large")
    }

    rows = []
    for key, label in STAGE_MAIN_ROWS + [("total_kernel_ms", "Tổng thời gian Pipeline (Pure Compute)")]:
        s_ms = float(means_by_size["small"].get(key, 0.0))
        m_ms = float(means_by_size["medium"].get(key, 0.0))
        l_ms = float(means_by_size["large"].get(key, 0.0))

        s_tot = max(1e-9, float(means_by_size["small"].get("total_kernel_ms", 1.0)))
        m_tot = max(1e-9, float(means_by_size["medium"].get("total_kernel_ms", 1.0)))
        l_tot = max(1e-9, float(means_by_size["large"].get("total_kernel_ms", 1.0)))

        rows.append(
            {
                "Stage": label,
                "Small 1280×720 (ms)": round(s_ms, 2),
                "Small (%)": round(100.0 * s_ms / s_tot, 2),
                "Medium 1920×1080 (ms)": round(m_ms, 2),
                "Medium (%)": round(100.0 * m_ms / m_tot, 2),
                "Large 3840×2160 (ms)": round(l_ms, 2),
                "Large (%)": round(100.0 * l_ms / l_tot, 2),
                "Tăng M/S (×)": round(m_ms / max(1e-9, s_ms), 2),
                "Tăng L/S (×)": round(l_ms / max(1e-9, s_ms), 2),
            }
        )

    return pd.DataFrame(rows)


def build_amdahl_table(df: pd.DataFrame) -> pd.DataFrame:
    """Tính tỉ lệ thời gian song song hóa p và giới hạn tăng tốc tối đa theo Định luật Amdahl
    S_max = 1 / (1 - p) cho từng phương án tăng tốc GPU trên 3 độ phân giải.
    """
    ok_df = df[df["status"] == "ok"].copy()
    plans = [
        (
            "Phương án 1: Tăng tốc 2 Stage mức điểm ảnh (Stage 1 + Stage 6)",
            ["stage1_prep_ms", "stage6_warping_ms"],
        ),
        (
            "Phương án 2: Tăng tốc 3 Hot Stages (Stage 1 + Stage 4 + Stage 6)",
            ["stage1_prep_ms", "stage4_matching_ms", "stage6_warping_ms"],
        ),
        (
            "Phương án 3: Tăng tốc 5 Stage trên GPU (Stage 1 + 2 + 3 + 4 + 6, giữ Stage 5 trên CPU)",
            ["stage1_prep_ms", "stage2_fast_ms", "stage3_brief_ms", "stage4_matching_ms", "stage6_warping_ms"],
        ),
    ]

    rows = []
    for plan_name, stage_keys in plans:
        for sz, res_label in [
            ("small", "Small (1280×720)"),
            ("medium", "Medium (1920×1080)"),
            ("large", "Large (3840×2160)"),
        ]:
            sub = ok_df[ok_df["size"] == sz]
            tot_ms = float(sub["total_kernel_ms"].mean())
            par_ms = float(sum(sub[k].mean() for k in stage_keys))
            p = min(0.9999, par_ms / max(1e-9, tot_ms))
            seq_ms = max(0.0, tot_ms - par_ms)
            s_max = 1.0 / max(1e-6, 1.0 - p)
            rows.append(
                {
                    "Kế hoạch tăng tốc GPU": plan_name,
                    "Độ phân giải": res_label,
                    "Thời gian phần song song (ms)": round(par_ms, 2),
                    "Thời gian phần tuần tự còn lại (ms)": round(seq_ms, 2),
                    "Tỉ lệ song song p (%)": round(100.0 * p, 2),
                    "Speedup tối đa Amdahl 1/(1-p)": f"{s_max:.2f}×",
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Biểu đồ trực quan hóa thời gian & Gallery ảnh Panorama V0 trong output/
# ---------------------------------------------------------------------------

def plot_stage_timing_comparison(df: pd.DataFrame) -> None:
    """Vẽ 2 biểu đồ cạnh nhau: (1) Thời gian tuyệt đối (ms, thang log/tuyến tính)
    và (2) Tỉ trọng phần trăm (%) của 6 Stage theo 3 độ phân giải.
    """
    ok_df = df[df["status"] == "ok"].copy()
    sizes = ["small", "medium", "large"]
    size_labels = ["Small\n(1280×720)", "Medium\n(1920×1080)", "Large\n(3840×2160)"]
    stage_short = [
        ("stage1_prep_ms", "S1: Preprocessing"),
        ("stage2_fast_ms", "S2: FAST-9"),
        ("stage3_brief_ms", "S3: BRIEF-256"),
        ("stage4_matching_ms", "S4: Matching"),
        ("stage5_homography_ms", "S5: RANSAC DLT"),
        ("stage6_warping_ms", "S6: Warping & Blending"),
    ]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#17becf"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    x = np.arange(len(sizes))
    width = 0.13
    for idx, (key, name) in enumerate(stage_short):
        vals = [float(ok_df[ok_df["size"] == sz][key].mean()) for sz in sizes]
        bars = ax1.bar(x + (idx - 2.5) * width, vals, width, label=name, color=colors[idx])
        ax1.bar_label(bars, fmt="%.1f", fontsize=7.5, padding=2)

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(size_labels)
    ax1.set_ylabel("Thời gian thực thi trung bình (ms — thang log)")
    ax1.set_title("So sánh thời gian chạy từng Stage theo độ phân giải", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5)

    bottom = np.zeros(len(sizes))
    for idx, (key, name) in enumerate(stage_short):
        shares = []
        for sz in sizes:
            sub = ok_df[ok_df["size"] == sz]
            tot = max(1e-9, float(sub["total_kernel_ms"].mean()))
            shares.append(100.0 * float(sub[key].mean()) / tot)
        shares_arr = np.array(shares)
        ax2.bar(size_labels, shares_arr, bottom=bottom, label=name, color=colors[idx], width=0.5)
        for i, val in enumerate(shares_arr):
            if val >= 5.0:
                ax2.text(
                    i,
                    bottom[i] + val / 2.0,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold",
                    fontsize=9,
                )
        bottom += shares_arr

    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Tỉ trọng thời gian (%)")
    ax2.set_title("Cơ cấu tỉ trọng thời gian (Hot Stages) theo độ phân giải", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.show()


def show_v0_output_gallery(
    data_dir: Path,
    df: pd.DataFrame,
    size: str = "small",
    ncols: int = 2,
) -> None:
    """Hiển thị gallery các ảnh Panorama V0 đã lưu trong thư mục output/."""
    root = find_project_root(data_dir)
    sub = df[(df["size"] == size) & (df["status"] == "ok")].sort_values("pair_id").reset_index(drop=True)
    n = len(sub)
    if n == 0:
        return
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4.0 * nrows))
    axes_flat = np.array(axes).reshape(-1)

    for idx, row in sub.iterrows():
        ax = axes_flat[idx]
        img_path = root / row["output_image"]
        with Image.open(img_path) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(
            f"{row['pair_id']} · {row['site']} ({row['category']}) | "
            f"Canvas: {row['panorama_w']}×{row['panorama_h']} | "
            f"Inliers: {row['inliers']}/{row['raw_matches']} | "
            f"Total: {row['total_kernel_ms']:.1f} ms",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.axis("off")

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(
        f"Kết quả ảnh Panorama V0 lưu trong output/v0/{size}/ ({len(sub)} site)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.show()
