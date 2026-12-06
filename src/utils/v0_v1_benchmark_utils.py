"""
@file v0_v1_benchmark_utils.py
@brief Utilities for loading, verifying, analyzing, and visualizing V0 vs V1
       end-to-end benchmark results on a single GPU (e.g., RTX 4050, Tesla T4).
@authors Hoàng Ngọc (23120146)
@date 2026-12-02
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from . import gt_utils as gu

SIZE_ORDER = ["small", "medium", "large"]
SIZE_LABELS = {
    "small": "Small (1280×720)",
    "medium": "Medium (1920×1080)",
    "large": "Large (3840×2160)",
}

STAGE_SPECS: list[tuple[str, str, str, str]] = [
    ("stage1_prep_ms", "s1_transfer_ms", "Stage 1", "Stage 1: Preprocessing (Grayscale + Blur 5×5)"),
    ("stage2_fast_ms", "s2_transfer_ms", "Stage 2", "Stage 2: Keypoint Detection (FAST-9 + NMS + Top-K)"),
    ("stage3_brief_ms", "s3_transfer_ms", "Stage 3", "Stage 3: Feature Description (BRIEF-256)"),
    ("stage4_matching_ms", "s4_transfer_ms", "Stage 4", "Stage 4: Feature Matching (Brute-Force Hamming)"),
    ("stage5_homography_ms", "s5_transfer_ms", "Stage 5", "Stage 5: Homography Estimation (RANSAC DLT)"),
    ("stage6_warping_ms", "s6_transfer_ms", "Stage 6", "Stage 6: Warping & Blending (Inverse + Feather)"),
]

SUBSTEP_SPECS: list[tuple[str, str, str]] = [
    ("s1_grayscale_ms", "Stage 1", "Grayscale BT.601"),
    ("s1_blur_ms", "Stage 1", "Gaussian Blur 5×5"),
    ("s2_candidate_filter_ms", "Stage 2", "Candidate Filter (4-pt)"),
    ("s2_circle_test_ms", "Stage 2", "Circle Test (16-pt)"),
    ("s2_score_ms", "Stage 2", "FAST Score Kernel"),
    ("s2_nms_ms", "Stage 2", "NMS 7×7 (+ atomicAdd)"),
    ("s2_topk_ms", "Stage 2", "Top-K Selection (Bitonic Sort)"),
    ("s3_pattern_ms", "Stage 3", "Sampling Pattern"),
    ("s3_border_check_ms", "Stage 3", "Border Check"),
    ("s3_descriptor_ms", "Stage 3", "Descriptor Packing 256-bit"),
    ("s4_validation_ms", "Stage 4", "Input Validation"),
    ("s4_hamming_ms", "Stage 4", "Hamming + 1NN/2NN"),
    ("s4_search_ms", "Stage 4", "Search (V0 separate)"),
    ("s4_filtering_ms", "Stage 4", "Ratio Filter & Sort"),
    ("s5_sampling_ms", "Stage 5", "LCG 4-Point Sampling"),
    ("s5_dlt_solve_ms", "Stage 5", "Normalized DLT 8×8 (FP64)"),
    ("s5_evaluation_ms", "Stage 5", "Reprojection & Inlier Count"),
    ("s6_canvas_ms", "Stage 6", "Canvas Bounds & H^-1 (Host)"),
    ("s6_warping_ms", "Stage 6", "Inverse Bilinear Warp"),
    ("s6_blending_ms", "Stage 6", "Separable L1 DT & Feather Blend"),
]

ALL_TIMING_KEYS: list[str] = [
    "stage1_prep_ms", "s1_grayscale_ms", "s1_blur_ms",
    "stage2_fast_ms", "s2_candidate_filter_ms", "s2_circle_test_ms", "s2_score_ms", "s2_nms_ms", "s2_topk_ms",
    "stage3_brief_ms", "s3_pattern_ms", "s3_border_check_ms", "s3_descriptor_ms",
    "stage4_matching_ms", "s4_validation_ms", "s4_hamming_ms", "s4_search_ms", "s4_filtering_ms",
    "stage5_homography_ms", "s5_sampling_ms", "s5_dlt_solve_ms", "s5_evaluation_ms",
    "stage6_warping_ms", "s6_canvas_ms", "s6_warping_ms", "s6_blending_ms",
    "host_device_transfer_ms",
    "s1_transfer_ms", "s2_transfer_ms", "s3_transfer_ms",
    "s4_transfer_ms", "s5_transfer_ms", "s6_transfer_ms",
    "host_overhead_ms",
    "total_kernel_ms",
]


def _compute_ssim_rgb(img1: np.ndarray, img2: np.ndarray) -> float:
    y1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY).astype(np.float64)
    y2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(y1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(y2, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(y1 * y1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(y2 * y2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(y1 * y2, (11, 11), 1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def load_version_records(
    bench_root: Path,
    version_tag: str,
    datasets_dir: Path,
) -> pd.DataFrame:
    """Load all benchmark JSON reports from output/v0_v1_rtx4050/{v0,v1}/... into a DataFrame."""
    bench_root = Path(bench_root)
    meta = pd.read_csv(Path(datasets_dir) / "metadata.csv", encoding="utf-8-sig")
    meta_map = {(str(r["pair_id"]), str(r["size"])): r for _, r in meta.iterrows()}

    ver_dir = bench_root / version_tag
    rows: list[dict[str, Any]] = []
    for json_path in sorted(ver_dir.rglob("*.json")):
        if json_path.name.endswith("_FAILED.json"):
            continue
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if data.get("status") == "failed":
            continue
        # Filename pattern: {pair_id}_{version_tag}_{resolution}.json
        size = json_path.parent.parent.name
        category = json_path.parent.name
        stem = json_path.stem
        pair_id = stem.split(f"_{version_tag}_")[0]
        mrow = meta_map.get((pair_id, size))

        avg = data.get("avg", {})
        mn = data.get("min", {})
        pure_compute_ms = sum(float(avg.get(k, 0.0)) for k, _, _, _ in STAGE_SPECS)
        xfer_ms = float(avg.get("host_device_transfer_ms", 0.0))
        host_oh_ms = float(avg.get("host_overhead_ms", 0.0))
        wall_ms = float(avg.get("total_kernel_ms", pure_compute_ms + xfer_ms + host_oh_ms))

        rec: dict[str, Any] = {
            "version": int(data.get("version", 0 if version_tag == "v0" else 1)),
            "version_tag": version_tag,
            "version_name": data.get("version_name", ""),
            "gpu_name": data.get("gpu_name", ""),
            "pair_id": pair_id,
            "site_id": str(mrow["site_id"]) if mrow is not None else "",
            "site": str(mrow["site"]) if mrow is not None else "",
            "category": category,
            "size": size,
            "resolution": f"{data.get('width', 0)}x{data.get('height', 0)}",
            "width": int(data.get("width", 0)),
            "height": int(data.get("height", 0)),
            "panorama_w": int(data.get("panorama_width", 0)),
            "panorama_h": int(data.get("panorama_height", 0)),
            "runs": int(data.get("runs", 0)),
            "keypoints_left": int(data.get("keypoints_left", 0)),
            "keypoints_right": int(data.get("keypoints_right", 0)),
            "raw_matches": int(data.get("raw_matches", 0)),
            "inliers": int(data.get("inliers", 0)),
            "avg_inlier_error": float(data.get("avg_inlier_error", 0.0)),
            "homography": data.get("homography", []),
            "io_read_ms": float(data.get("io_read_ms", 0.0)),
            "io_write_ms": float(data.get("io_write_ms", 0.0)),
            "end_to_end_ms": float(data.get("end_to_end_ms", 0.0)),
            "pure_compute_ms": pure_compute_ms,
            "gpu_plus_xfer_ms": pure_compute_ms + xfer_ms,
            "wall_pipeline_ms": wall_ms,
            "output_image": str(json_path.with_suffix(".jpg")),
            "output_json": str(json_path),
        }
        for key in ALL_TIMING_KEYS:
            rec[key] = float(avg.get(key, 0.0))
            rec[f"min_{key}"] = float(mn.get(key, 0.0))
        rows.append(rec)

    df = pd.DataFrame(rows)
    if not df.empty:
        size_rank = {"small": 0, "medium": 1, "large": 2}
        cat_rank = {"standard": 0, "challenging": 1}
        df["_sr"] = df["size"].map(size_rank)
        df["_cr"] = df["category"].map(cat_rank)
        df = df.sort_values(["_sr", "_cr", "pair_id"]).drop(columns=["_sr", "_cr"]).reset_index(drop=True)
    return df


def _align_panoramas_in_frame_a(
    arr0: np.ndarray,
    arr1: np.ndarray,
    h0: np.ndarray,
    h1: np.ndarray,
    img_w: int,
    img_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Align V0 and V1 panoramas in Image A's coordinate frame using their exact canvas origins."""
    ox0, oy0, _, _, _ = gu.compute_canvas_bounds((img_h, img_w), (img_h, img_w), h0, max_canvas_pixels=200_000_000)
    ox1, oy1, _, _, _ = gu.compute_canvas_bounds((img_h, img_w), (img_h, img_w), h1, max_canvas_pixels=200_000_000)

    x_start = max(ox0, ox1)
    y_start = max(oy0, oy1)
    x_end = min(ox0 + arr0.shape[1], ox1 + arr1.shape[1])
    y_end = min(oy0 + arr0.shape[0], oy1 + arr1.shape[0])

    if x_end <= x_start or y_end <= y_start:
        mh = min(arr0.shape[0], arr1.shape[0])
        mw = min(arr0.shape[1], arr1.shape[1])
        return arr0[:mh, :mw], arr1[:mh, :mw]

    c0 = arr0[(y_start - oy0):(y_end - oy0), (x_start - ox0):(x_end - ox0)]
    c1 = arr1[(y_start - oy1):(y_end - oy1), (x_start - ox1):(x_end - ox1)]
    return c0, c1


def verify_v1_against_v0(
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    datasets_dir: Path | None = None,
) -> pd.DataFrame:
    """Compare V1 vs V0 end-to-end outputs (aligned in Frame A) and optionally against H_gt."""
    meta_map: dict[tuple[str, str], Any] = {}
    if datasets_dir is not None:
        meta = pd.read_csv(Path(datasets_dir) / "metadata.csv", encoding="utf-8-sig")
        meta_map = {(str(r["pair_id"]), str(r["size"])): r for _, r in meta.iterrows()}

    merged = df_v0.merge(
        df_v1,
        on=["pair_id", "size", "category", "resolution", "width", "height"],
        suffixes=("_v0", "_v1"),
    )

    rows: list[dict[str, Any]] = []
    for _, r in merged.iterrows():
        w = int(r["width"])
        h = int(r["height"])
        h0 = np.array(r["homography_v0"], dtype=np.float64).reshape(3, 3)
        h1 = np.array(r["homography_v1"], dtype=np.float64).reshape(3, 3)
        if abs(h0[2, 2]) > 1e-12:
            h0 = h0 / h0[2, 2]
        if abs(h1[2, 2]) > 1e-12:
            h1 = h1 / h1[2, 2]

        corners = np.array(
            [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]],
            dtype=np.float64,
        ).reshape(-1, 1, 2)
        p0 = cv2.perspectiveTransform(corners, h0).reshape(-1, 2)
        p1 = cv2.perspectiveTransform(corners, h1).reshape(-1, 2)
        mace_px = float(np.mean(np.linalg.norm(p1 - p0, axis=1)))
        frob_err = float(np.linalg.norm(h1 - h0, ord="fro"))

        mace_v0_gt = np.nan
        mace_v1_gt = np.nan
        if datasets_dir is not None and (str(r["pair_id"]), str(r["size"])) in meta_map:
            mrow = meta_map[(str(r["pair_id"]), str(r["size"]))]
            pjson = json.loads((Path(datasets_dir) / mrow["pair_json"]).read_text(encoding="utf-8"))
            h_gt = np.array(pjson["homography_b_to_a"], dtype=np.float64)
            if abs(h_gt[2, 2]) > 1e-12:
                h_gt = h_gt / h_gt[2, 2]
            pgt = cv2.perspectiveTransform(corners, h_gt).reshape(-1, 2)
            mace_v0_gt = float(np.mean(np.linalg.norm(p0 - pgt, axis=1)))
            mace_v1_gt = float(np.mean(np.linalg.norm(p1 - pgt, axis=1)))

        mae = np.nan
        psnr_db = np.nan
        ssim_val = np.nan
        same_canvas = (int(r["panorama_w_v0"]) == int(r["panorama_w_v1"])) and (
            int(r["panorama_h_v0"]) == int(r["panorama_h_v1"])
        )
        img0_path = Path(r["output_image_v0"])
        img1_path = Path(r["output_image_v1"])
        if img0_path.is_file() and img1_path.is_file():
            with Image.open(img0_path) as im0, Image.open(img1_path) as im1:
                arr0 = np.array(im0.convert("RGB"))
                arr1 = np.array(im1.convert("RGB"))
            c0, c1 = _align_panoramas_in_frame_a(arr0, arr1, h0, h1, w, h)
            diff = np.abs(c0.astype(np.float64) - c1.astype(np.float64))
            mae = float(np.mean(diff))
            mse = float(np.mean(diff * diff))
            psnr_db = 99.99 if mse <= 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse))
            ssim_val = _compute_ssim_rgb(c0, c1)

        rows.append(
            {
                "size": r["size"],
                "category": r["category"],
                "pair_id": r["pair_id"],
                "resolution": r["resolution"],
                "kp_L_v0": int(r["keypoints_left_v0"]),
                "kp_L_v1": int(r["keypoints_left_v1"]),
                "kp_R_v0": int(r["keypoints_right_v0"]),
                "kp_R_v1": int(r["keypoints_right_v1"]),
                "matches_v0": int(r["raw_matches_v0"]),
                "matches_v1": int(r["raw_matches_v1"]),
                "inliers_v0": int(r["inliers_v0"]),
                "inliers_v1": int(r["inliers_v1"]),
                "same_canvas": same_canvas,
                "mace_v0_vs_gt_px": round(mace_v0_gt, 3) if np.isfinite(mace_v0_gt) else np.nan,
                "mace_v1_vs_gt_px": round(mace_v1_gt, 3) if np.isfinite(mace_v1_gt) else np.nan,
                "mace_v1_vs_v0_px": round(mace_px, 4),
                "frob_h_diff": round(frob_err, 6),
                "pano_mae": round(mae, 4) if np.isfinite(mae) else np.nan,
                "pano_psnr_db": round(psnr_db, 2) if np.isfinite(psnr_db) else np.nan,
                "pano_ssim": round(ssim_val, 5) if np.isfinite(ssim_val) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def build_overall_speedup_table(
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    category: str | None = "standard",
) -> pd.DataFrame:
    """Build master V0 vs V1 summary table across small / medium / large."""
    sub0 = df_v0 if category is None else df_v0[df_v0["category"] == category]
    sub1 = df_v1 if category is None else df_v1[df_v1["category"] == category]

    rows: list[dict[str, Any]] = []
    for sz in SIZE_ORDER:
        g0 = sub0[sub0["size"] == sz]
        g1 = sub1[sub1["size"] == sz]
        if g0.empty or g1.empty:
            continue
        v0_total = float(g0["wall_pipeline_ms"].mean())
        v1_compute = float(g1["pure_compute_ms"].mean())
        v1_xfer = float(g1["host_device_transfer_ms"].mean())
        v1_gpu_xfer = float(g1["gpu_plus_xfer_ms"].mean())
        v1_host_oh = float(g1["host_overhead_ms"].mean())
        v1_wall = float(g1["wall_pipeline_ms"].mean())
        rows.append(
            {
                "Độ phân giải": SIZE_LABELS[sz],
                "Số cặp": len(g1),
                "V0 CPU (ms)": round(v0_total, 2),
                "V1 Pure Compute (ms)": round(v1_compute, 2),
                "V1 PCIe Xfer (ms)": round(v1_xfer, 2),
                "V1 GPU+Xfer (ms)": round(v1_gpu_xfer, 2),
                "V1 Host Glue (ms)": round(v1_host_oh, 2),
                "V1 Wall Total (ms)": round(v1_wall, 2),
                "Speedup (Pure Compute)": f"{v0_total / max(v1_compute, 1e-9):.2f}×",
                "Speedup (GPU+Xfer)": f"{v0_total / max(v1_gpu_xfer, 1e-9):.2f}×",
                "Speedup (Wall Total)": f"{v0_total / max(v1_wall, 1e-9):.2f}×",
            }
        )
    return pd.DataFrame(rows)


def build_stage_comparison_table(
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    size: str,
    category: str | None = "standard",
) -> pd.DataFrame:
    """Build per-stage comparison table (V0 vs V1 compute, transfer, total, speedup, share)."""
    sub0 = df_v0[df_v0["size"] == size]
    sub1 = df_v1[df_v1["size"] == size]
    if category is not None:
        sub0 = sub0[sub0["category"] == category]
        sub1 = sub1[sub1["category"] == category]

    v0_total = float(sub0["wall_pipeline_ms"].mean())
    v1_wall = float(sub1["wall_pipeline_ms"].mean())
    v1_gpu_xfer_total = float(sub1["gpu_plus_xfer_ms"].mean())

    rows: list[dict[str, Any]] = []
    for st_key, xf_key, short_name, full_name in STAGE_SPECS:
        t0 = float(sub0[st_key].mean())
        t1_comp = float(sub1[st_key].mean())
        t1_xf = float(sub1[xf_key].mean())
        t1_tot = t1_comp + t1_xf
        rows.append(
            {
                "Stage": full_name,
                "V0 CPU (ms)": round(t0, 2),
                "V0 Share (%)": round(100.0 * t0 / max(v0_total, 1e-9), 1),
                "V1 Compute (ms)": round(t1_comp, 2),
                "V1 Transfer (ms)": round(t1_xf, 2),
                "V1 Compute+Xfer (ms)": round(t1_tot, 2),
                "Speedup (Compute)": f"{t0 / max(t1_comp, 1e-9):.2f}×",
                "Speedup (Compute+Xfer)": f"{t0 / max(t1_tot, 1e-9):.2f}×",
                "V1 Share of GPU+Xfer (%)": round(100.0 * t1_tot / max(v1_gpu_xfer_total, 1e-9), 1),
                "V1 Share of Wall (%)": round(100.0 * t1_tot / max(v1_wall, 1e-9), 1),
            }
        )

    host_oh = float(sub1["host_overhead_ms"].mean())
    rows.append(
        {
            "Stage": "Host Glue Overhead (flatten/unflatten + cudaMalloc/Free)",
            "V0 CPU (ms)": 0.0,
            "V0 Share (%)": 0.0,
            "V1 Compute (ms)": 0.0,
            "V1 Transfer (ms)": 0.0,
            "V1 Compute+Xfer (ms)": round(host_oh, 2),
            "Speedup (Compute)": "—",
            "Speedup (Compute+Xfer)": "—",
            "V1 Share of GPU+Xfer (%)": 0.0,
            "V1 Share of Wall (%)": round(100.0 * host_oh / max(v1_wall, 1e-9), 1),
        }
    )
    rows.append(
        {
            "Stage": "TỔNG PIPELINE (In-Memory, excl. Disk I/O)",
            "V0 CPU (ms)": round(v0_total, 2),
            "V0 Share (%)": 100.0,
            "V1 Compute (ms)": round(float(sub1["pure_compute_ms"].mean()), 2),
            "V1 Transfer (ms)": round(float(sub1["host_device_transfer_ms"].mean()), 2),
            "V1 Compute+Xfer (ms)": round(v1_wall, 2),
            "Speedup (Compute)": f"{v0_total / max(float(sub1['pure_compute_ms'].mean()), 1e-9):.2f}×",
            "Speedup (Compute+Xfer)": f"{v0_total / max(v1_wall, 1e-9):.2f}×",
            "V1 Share of GPU+Xfer (%)": 100.0,
            "V1 Share of Wall (%)": 100.0,
        }
    )
    return pd.DataFrame(rows)


def build_substep_table(
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    size: str = "large",
    category: str | None = "standard",
) -> pd.DataFrame:
    """Build detailed sub-step timing breakdown for a given resolution."""
    sub0 = df_v0[df_v0["size"] == size]
    sub1 = df_v1[df_v1["size"] == size]
    if category is not None:
        sub0 = sub0[sub0["category"] == category]
        sub1 = sub1[sub1["category"] == category]

    rows: list[dict[str, Any]] = []
    for key, stage, label in SUBSTEP_SPECS:
        v0_val = float(sub0[key].mean())
        v1_val = float(sub1[key].mean())
        sp = f"{v0_val / v1_val:.2f}×" if (v0_val > 0.001 and v1_val > 0.001) else "—"
        rows.append(
            {
                "Stage": stage,
                "Bước con (Sub-step)": label,
                "V0 CPU (ms)": round(v0_val, 3),
                "V1 CUDA (ms)": round(v1_val, 3),
                "Speedup": sp,
            }
        )
    return pd.DataFrame(rows)


def _infer_gpu_label(df_v1: pd.DataFrame, gpu_label: str | None = None) -> str:
    """Infer concise GPU display label from df_v1['gpu_name'] when not explicitly provided."""
    if gpu_label:
        return gpu_label
    if not df_v1.empty and "gpu_name" in df_v1.columns:
        raw = str(df_v1["gpu_name"].iloc[0]).strip()
        if raw:
            return raw.split(" (")[0].strip()
    return "CUDA GPU"


def plot_v0_vs_v1_stage_bars(
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    category: str | None = "standard",
    gpu_label: str | None = None,
) -> None:
    """Plot log-scale comparison of V0 CPU vs V1 Compute vs V1 Compute+Xfer per stage."""
    sub0 = df_v0 if category is None else df_v0[df_v0["category"] == category]
    sub1 = df_v1 if category is None else df_v1[df_v1["category"] == category]
    avail_sizes = [sz for sz in SIZE_ORDER if not sub0[sub0["size"] == sz].empty and not sub1[sub1["size"] == sz].empty]
    if not avail_sizes:
        return

    gpu = _infer_gpu_label(df_v1, gpu_label)
    fig, axes = plt.subplots(1, len(avail_sizes), figsize=(6.0 * len(avail_sizes), 5.2), sharey=True)
    if len(avail_sizes) == 1:
        axes = [axes]
    x = np.arange(len(STAGE_SPECS))
    width = 0.27
    labels = [s[2] for s in STAGE_SPECS]

    for ax, sz in zip(axes, avail_sizes):
        g0 = sub0[sub0["size"] == sz]
        g1 = sub1[sub1["size"] == sz]
        v0_vals = [float(g0[k].mean()) for k, _, _, _ in STAGE_SPECS]
        v1_comp = [float(g1[k].mean()) for k, _, _, _ in STAGE_SPECS]
        v1_tot = [float(g1[k].mean()) + float(g1[xk].mean()) for k, xk, _, _ in STAGE_SPECS]

        b0 = ax.bar(x - width, v0_vals, width, label="V0 CPU", color="#546e7a")
        b1 = ax.bar(x, v1_comp, width, label="V1 GPU Compute", color="#1e88e5")
        b2 = ax.bar(x + width, v1_tot, width, label="V1 GPU + PCIe Xfer", color="#fb8c00")

        ax.set_yscale("log")
        ax.set_title(SIZE_LABELS[sz], fontsize=11.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.grid(axis="y", linestyle="--", alpha=0.45)

        for bar in b0:
            h = bar.get_height()
            if np.isfinite(h) and h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h * 1.12, f"{h:.0f}" if h >= 10 else f"{h:.1f}",
                        ha="center", va="bottom", fontsize=7.5, color="#37474f")
        for bar in b2:
            h = bar.get_height()
            if np.isfinite(h) and h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h * 1.12, f"{h:.1f}" if h < 100 else f"{h:.0f}",
                        ha="center", va="bottom", fontsize=7.5, color="#e65100")

    axes[0].set_ylabel("Thời gian trung bình (ms, thang log)", fontsize=10.5)
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle(f"So sánh thời gian từng Stage: V0 (CPU) vs V1 (Basic CUDA) trên {gpu}", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_speedup_by_stage(
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    category: str | None = "standard",
    gpu_label: str | None = None,
) -> None:
    """Plot per-stage speedup (Compute-only vs Compute+Transfer) across available resolutions."""
    sub0 = df_v0 if category is None else df_v0[df_v0["category"] == category]
    sub1 = df_v1 if category is None else df_v1[df_v1["category"] == category]
    avail_sizes = [sz for sz in SIZE_ORDER if not sub0[sub0["size"] == sz].empty and not sub1[sub1["size"] == sz].empty]
    if not avail_sizes:
        return

    gpu = _infer_gpu_label(df_v1, gpu_label)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2))
    x = np.arange(len(STAGE_SPECS))
    width = 0.25
    labels = [s[2] for s in STAGE_SPECS]
    colors = {"small": "#42a5f5", "medium": "#1565c0", "large": "#0d47a1"}
    n_sz = len(avail_sizes)

    for ax, mode, title in [
        (axes[0], "compute", "Speedup theo Pure GPU Compute (V0 / V1_compute)"),
        (axes[1], "total", "Speedup thực tế gồm PCIe Transfer (V0 / (V1_compute + Xfer))"),
    ]:
        for i, sz in enumerate(avail_sizes):
            g0 = sub0[sub0["size"] == sz]
            g1 = sub1[sub1["size"] == sz]
            vals = []
            for k, xk, _, _ in STAGE_SPECS:
                t0 = float(g0[k].mean())
                t1 = float(g1[k].mean()) if mode == "compute" else (float(g1[k].mean()) + float(g1[xk].mean()))
                vals.append(t0 / max(t1, 1e-9))
            offset = (i - (n_sz - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width, label=SIZE_LABELS[sz], color=colors[sz])
            for bar in bars:
                h = bar.get_height()
                if np.isfinite(h) and h > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, h * 1.06, f"{h:.1f}×" if h < 100 else f"{h:.0f}×",
                            ha="center", va="bottom", fontsize=7.5)
        ax.set_yscale("log")
        ax.axhline(1.0, color="red", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_ylabel("Speedup (×, thang log)", fontsize=10.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.legend(fontsize=8.5)

    fig.suptitle(f"Hệ số tăng tốc V1 so với V0 theo từng Stage và Độ phân giải ({gpu})", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_v1_bottleneck_and_v2_roadmap(
    df_v1: pd.DataFrame,
    category: str | None = "standard",
    gpu_label: str | None = None,
) -> None:
    """Visualize V1 time composition: Stage 1-5 Compute vs Stage 6 Compute vs PCIe Transfer vs Host Glue."""
    sub1 = df_v1 if category is None else df_v1[df_v1["category"] == category]
    avail_sizes = [sz for sz in SIZE_ORDER if not sub1[sub1["size"] == sz].empty]
    if not avail_sizes:
        return

    gpu = _infer_gpu_label(df_v1, gpu_label)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.4))

    # Left: Stacked bar of absolute time (ms) across available resolutions
    s15_comp, s6_comp, xfer, host_oh = [], [], [], []
    for sz in avail_sizes:
        g1 = sub1[sub1["size"] == sz]
        c15 = sum(float(g1[k].mean()) for k, _, _, _ in STAGE_SPECS[:5])
        c6 = float(g1["stage6_warping_ms"].mean())
        xf = float(g1["host_device_transfer_ms"].mean())
        oh = float(g1["host_overhead_ms"].mean())
        s15_comp.append(c15)
        s6_comp.append(c6)
        xfer.append(xf)
        host_oh.append(oh)

    x = np.arange(len(avail_sizes))
    xlabels = [SIZE_LABELS[s] for s in avail_sizes]
    ax = axes[0]
    ax.bar(x, s15_comp, width=0.52, label="Stage 1–5 GPU Compute", color="#26a69a")
    ax.bar(x, s6_comp, width=0.52, bottom=s15_comp, label="Stage 6 GPU Compute (Warp + Blend)", color="#ef5350")
    bot2 = [a + b for a, b in zip(s15_comp, s6_comp)]
    ax.bar(x, xfer, width=0.52, bottom=bot2, label="PCIe Transfer (H2D + D2H)", color="#ffa726")
    bot3 = [a + b for a, b in zip(bot2, xfer)]
    ax.bar(x, host_oh, width=0.52, bottom=bot3, label="Host Glue Overhead (flatten/unflatten + alloc)", color="#8d6e63")

    for i in range(len(avail_sizes)):
        tot = bot3[i] + host_oh[i]
        ax.text(x[i], tot + max(tot * 0.02, 1.5), f"Tổng: {tot:.1f} ms", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=9.5)
    ax.set_ylabel("Thời gian trung bình (ms)", fontsize=10.5)
    ax.set_title("Cấu trúc thời gian V1 End-to-End (ms)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.5)

    # Right: Percentage share stacked bar (100%)
    ax2 = axes[1]
    totals = [s15_comp[i] + s6_comp[i] + xfer[i] + host_oh[i] for i in range(len(avail_sizes))]
    p15 = [100.0 * s15_comp[i] / max(totals[i], 1e-9) for i in range(len(avail_sizes))]
    p6 = [100.0 * s6_comp[i] / max(totals[i], 1e-9) for i in range(len(avail_sizes))]
    pxf = [100.0 * xfer[i] / max(totals[i], 1e-9) for i in range(len(avail_sizes))]
    poh = [100.0 * host_oh[i] / max(totals[i], 1e-9) for i in range(len(avail_sizes))]

    ax2.bar(x, p15, width=0.52, label="Stage 1–5 GPU Compute", color="#26a69a")
    ax2.bar(x, p6, width=0.52, bottom=p15, label="Stage 6 GPU Compute", color="#ef5350")
    pb2 = [a + b for a, b in zip(p15, p6)]
    ax2.bar(x, pxf, width=0.52, bottom=pb2, label="PCIe Transfer (H2D+D2H)", color="#ffa726")
    pb3 = [a + b for a, b in zip(pb2, pxf)]
    ax2.bar(x, poh, width=0.52, bottom=pb3, label="Host Glue Overhead", color="#8d6e63")

    for i in range(len(avail_sizes)):
        for val, base in [(p15[i], 0.0), (p6[i], p15[i]), (pxf[i], pb2[i]), (poh[i], pb3[i])]:
            if val >= 6.0:
                ax2.text(x[i], base + val / 2.0, f"{val:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)

    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=9.5)
    ax2.set_ylabel("Tỷ trọng trong tổng thời gian V1 (%)", fontsize=10.5)
    ax2.set_ylim(0, 105)
    ax2.set_title("Tỷ trọng Bottleneck V1 → Cơ sở thiết kế V2", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)

    fig.suptitle(f"Phân tích cấu trúc Bottleneck của V1 trên {gpu} (Động lực cho V2 Device-Resident & Stage 6)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_panorama_v0_vs_v1_diff(
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    corr_df: pd.DataFrame,
    pair_id: str = "site_01_pair_01",
    size: str = "medium",
) -> None:
    """Display V0 Panorama, V1 Panorama, and 20x amplified |V1 - V0| pixel difference map."""
    sub0 = df_v0[(df_v0["pair_id"] == pair_id) & (df_v0["size"] == size)]
    sub1 = df_v1[(df_v1["pair_id"] == pair_id) & (df_v1["size"] == size)]
    subc = corr_df[(corr_df["pair_id"] == pair_id) & (corr_df["size"] == size)]
    if sub0.empty or sub1.empty or subc.empty:
        print(f"[SKIP] Không tìm thấy cặp ({pair_id}, {size}) trong kết quả V0/V1.")
        return

    r0 = sub0.iloc[0]
    r1 = sub1.iloc[0]
    rc = subc.iloc[0]

    with Image.open(r0["output_image"]) as im0, Image.open(r1["output_image"]) as im1:
        a0 = np.array(im0.convert("RGB"))
        a1 = np.array(im1.convert("RGB"))

    h0 = np.array(r0["homography"], dtype=np.float64).reshape(3, 3)
    h1 = np.array(r1["homography"], dtype=np.float64).reshape(3, 3)
    c0, c1 = _align_panoramas_in_frame_a(a0, a1, h0, h1, int(r0["width"]), int(r0["height"]))
    diff = np.abs(c0.astype(np.int16) - c1.astype(np.int16))
    diff_vis = np.clip(diff * 20, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.4))
    axes[0].imshow(a0)
    axes[0].set_title(f"V0 CPU Panorama ({r0['wall_pipeline_ms']:.1f} ms)", fontsize=10.5, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(a1)
    axes[1].set_title(f"V1 CUDA Panorama ({r1['wall_pipeline_ms']:.1f} ms)", fontsize=10.5, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(diff_vis)
    axes[2].set_title(
        f"20× |V1 − V0| · MAE={rc['pano_mae']:.3f}, PSNR={rc['pano_psnr_db']:.1f} dB, SSIM={rc['pano_ssim']:.4f}",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[2].axis("off")

    fig.suptitle(f"Đối chiếu trực quan Panorama V0 vs V1 — {pair_id} ({SIZE_LABELS[size]})", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.show()
