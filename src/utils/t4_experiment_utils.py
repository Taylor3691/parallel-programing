"""
@file t4_experiment_utils.py
@brief Unified Tesla T4 Colab experiment utilities shared across V1_T4_experiment.ipynb,
       V2_T4_experiment.ipynb, V3_T4_experiment.ipynb, and tools/run_all_t4_experiments.py.
@authors Hoàng Ngọc (23120146)
@date 2026-12-05
"""
from __future__ import annotations

import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image as IPyImage
from IPython.display import Markdown, display

SIZE_ORDER = ["small", "medium", "large"]
SIZE_LABELS = {
    "small": "Small (1280×720)",
    "medium": "Medium (1920×1080)",
    "large": "Large (3840×2160)",
}

STAGE_SPECS: list[tuple[str, str, str]] = [
    ("stage1_prep_ms", "s1_transfer_ms", "Stage 1: Preprocessing"),
    ("stage2_fast_ms", "s2_transfer_ms", "Stage 2: FAST-9 + NMS + Top-K"),
    ("stage3_brief_ms", "s3_transfer_ms", "Stage 3: BRIEF-256"),
    ("stage4_matching_ms", "s4_transfer_ms", "Stage 4: Matching (Hamming)"),
    ("stage5_homography_ms", "s5_transfer_ms", "Stage 5: RANSAC DLT"),
    ("stage6_warping_ms", "s6_transfer_ms", "Stage 6: Warping & Blending"),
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
    ("s6_warping_ms", "Stage 6", "Inverse Bilinear / Mask B"),
    ("s6_blending_ms", "Stage 6", "Separable L1 DT & Feather Blend"),
]


@dataclass
class T4ExperimentContext:
    """Shared execution context for all standardized T4 experiment notebooks."""

    work_root: Path
    build_dir: Path
    out_root: Path
    raw_dir: Path
    stitch_bin: Path
    gpu_name: str
    cuda_arch: str
    has_nsys: bool
    runs: int
    reuse_existing: bool
    run_challenging: bool
    run_nsys: bool
    all_pairs: list[dict[str, Any]]
    std_pairs: list[dict[str, Any]]


def sh(cmd: str | list[str], cwd: Path | None = None) -> tuple[int, str]:
    """Run a command and return (returncode, combined_output)."""
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        shell=isinstance(cmd, str),
        capture_output=True,
        text=True,
    )
    out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
    return proc.returncode, out


def load_dataset_pairs(work_root: Path, include_challenging: bool = True) -> list[dict[str, Any]]:
    """Load dataset pair metadata from datasets/metadata.csv."""
    ds_dir = work_root / "datasets"
    meta = pd.read_csv(ds_dir / "metadata.csv")
    if not include_challenging:
        meta = meta[meta["category"] == "standard"]

    pairs: list[dict[str, Any]] = []
    for _, row in meta.iterrows():
        pairs.append({
            "pair_id": str(row["pair_id"]),
            "site_id": str(row["site_id"]),
            "site": str(row["site"]),
            "category": str(row["category"]),
            "size": str(row["size"]),
            "resolution": str(row["resolution"]),
            "width": int(row["width"]),
            "height": int(row["height"]),
            "overlap_note": str(row["overlap_note"]),
            "left_path": ds_dir / str(row["left_image"]),
            "right_path": ds_dir / str(row["right_image"]),
            "gt_image_path": ds_dir / str(row["gt_image"]),
            "pair_json_path": ds_dir / str(row["pair_json"]),
        })
    return pairs


def bootstrap_and_build(
    work_root: Path,
    build_targets: list[str],
    runs: int = 5,
    reuse_existing: bool | None = None,
    run_challenging: bool = True,
    run_nsys: bool = True,
    display_hw: bool = True,
) -> T4ExperimentContext:
    """Detect GPU/CUDA environment, verify dataset SHA-256, show dataset summary, and build Release."""
    if Path("/usr/local/cuda/bin").exists() and "/usr/local/cuda/bin" not in os.environ.get("PATH", ""):
        os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")

    if reuse_existing is None:
        reuse_existing = os.environ.get("T4_EXP_REUSE_CACHE", "0") == "1"
    if "T4_EXP_RUNS" in os.environ:
        runs = int(os.environ["T4_EXP_RUNS"])

    rc_gpu, gpu_csv = sh(
        "nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader",
        cwd=work_root,
    )
    assert rc_gpu == 0 and gpu_csv, f"Không phát hiện GPU CUDA! Output: {gpu_csv}"
    gpu_parts = [p.strip() for p in gpu_csv.splitlines()[0].split(",")]
    gpu_name, vram_total, driver_ver, compute_cap = gpu_parts[0], gpu_parts[1], gpu_parts[2], gpu_parts[3]
    cuda_arch = compute_cap.replace(".", "")

    _, nvcc_ver = sh("nvcc --version", cwd=work_root)
    _, gxx_ver = sh("g++ --version", cwd=work_root)
    _, cmake_ver = sh("cmake --version", cwd=work_root)
    _, lscpu_out = sh("lscpu", cwd=work_root)
    _, os_rel = sh("cat /etc/os-release", cwd=work_root)
    rc_nsys, nsys_ver = sh("nsys --version", cwd=work_root)
    has_nsys = rc_nsys == 0

    cpu_model = next(
        (ln.split(":", 1)[1].strip() for ln in lscpu_out.splitlines() if "Model name:" in ln),
        "Unknown CPU",
    )
    os_pretty = next(
        (ln.split("=", 1)[1].strip().strip('"') for ln in os_rel.splitlines() if ln.startswith("PRETTY_NAME=")),
        platform.platform(),
    )

    if display_hw:
        hw_df = pd.DataFrame([
            ("GPU Device", f"{gpu_name} ({vram_total}, sm_{cuda_arch})"),
            ("NVIDIA Driver", driver_ver),
            ("CUDA Compiler (nvcc)", nvcc_ver.splitlines()[-1] if nvcc_ver else "N/A"),
            ("CPU Host", cpu_model),
            ("OS", os_pretty),
            ("g++ / CMake", f"{gxx_ver.splitlines()[0]} | {cmake_ver.splitlines()[0]}"),
            ("Nsight Systems (nsys)", nsys_ver.splitlines()[0] if has_nsys else "Not installed"),
            ("Cache Mode (reuse_existing)", str(reuse_existing)),
        ], columns=["Thành phần", "Thông số môi trường"])
        display(hw_df)

    if shutil.which("sha256sum") and (work_root / "datasets/checksums.sha256").exists():
        rc_sha, sha_out = sh("sha256sum -c checksums.sha256 | tail -n 5", cwd=work_root / "datasets")
        print(f"[Dataset SHA-256] exit={rc_sha}")
        if sha_out:
            print(sha_out)

    if display_hw:
        meta = pd.read_csv(work_root / "datasets" / "metadata.csv")
        display(Markdown("**Phân bố bộ dữ liệu `datasets/` (`category × size`):**"))
        display(meta.groupby(["category", "size"]).size().unstack().rename_axis(None, axis=1))
        display(Markdown("**8 cặp ảnh gốc (`standard` + `challenging`):**"))
        display(meta.drop_duplicates("pair_id")[["pair_id", "category", "site", "overlap_note"]].reset_index(drop=True))

    build_dir = work_root / "build-t4-exp"
    out_root = work_root / "output" / "t4_experiments"
    raw_dir = out_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    stitch_bin = build_dir / "stitch"

    skip_build = (os.environ.get("T4_EXP_SKIP_BUILD", "0") == "1") and stitch_bin.exists()
    if skip_build:
        print(f"[Build] Reusing prebuilt binaries in {build_dir} (T4_EXP_SKIP_BUILD=1)")
    else:
        if Path("/content").exists() and not shutil.which("ninja"):
            sh("apt-get update -qq && apt-get install -y -qq ninja-build", cwd=work_root)
        cmake_cmd = [
            "cmake", "-S", ".", "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}",
        ]
        if shutil.which("ninja"):
            cmake_cmd += ["-G", "Ninja"]
        if nvcc_bin := shutil.which("nvcc"):
            cmake_cmd += [f"-DCMAKE_CUDA_COMPILER={nvcc_bin}"]
        rc_cfg, cfg_out = sh(cmake_cmd, cwd=work_root)
        print(cfg_out)
        assert rc_cfg == 0, "CMake configure failed!"

        rc_bld, bld_out = sh(["cmake", "--build", str(build_dir), "--target", *build_targets, "-j"], cwd=work_root)
        print("\n".join(bld_out.splitlines()[-15:]))
        assert rc_bld == 0, "CMake build failed!"

    assert stitch_bin.exists(), f"Missing binary: {stitch_bin}"
    all_pairs = load_dataset_pairs(work_root, include_challenging=run_challenging)
    std_pairs = [p for p in all_pairs if p["category"] == "standard"]
    print(f"[READY] GPU={gpu_name} (sm_{cuda_arch}) | runs={runs} | pairs={len(all_pairs)} | reuse_existing={reuse_existing}")

    return T4ExperimentContext(
        work_root=work_root,
        build_dir=build_dir,
        out_root=out_root,
        raw_dir=raw_dir,
        stitch_bin=stitch_bin,
        gpu_name=gpu_name,
        cuda_arch=cuda_arch,
        has_nsys=has_nsys,
        runs=runs,
        reuse_existing=reuse_existing,
        run_challenging=run_challenging,
        run_nsys=run_nsys,
        all_pairs=all_pairs,
        std_pairs=std_pairs,
    )


def run_unit_tests(ctx: T4ExperimentContext, test_binaries: list[str]) -> pd.DataFrame:
    """Execute automated unit/integration test binaries and display PASS/FAIL summary."""
    rows = []
    for name in test_binaries:
        exe = ctx.build_dir / name
        assert exe.exists(), f"Test binary not found: {exe}"
        t0 = time.perf_counter()
        rc, out = sh(str(exe), cwd=ctx.work_root)
        elapsed = time.perf_counter() - t0
        status = "PASS" if rc == 0 else f"FAIL (exit={rc})"
        print(f"[TEST] {name:24s} -> {status} ({elapsed:.2f}s)")
        if rc != 0:
            print(out)
        rows.append({"Test Binary": name, "Time (s)": round(elapsed, 3), "Status": status})
    df = pd.DataFrame(rows)
    display(df)
    assert all(r["Status"] == "PASS" for r in rows), "Một hoặc nhiều unit test thất bại!"
    return df


def compute_mace(H1: list[float], H2: list[float], w: int, h: int) -> float:
    """Compute Mean Average Corner Error (px) between two 3x3 homographies."""
    pts = [(0.0, 0.0), (float(w - 1), 0.0), (float(w - 1), float(h - 1)), (0.0, float(h - 1))]
    err = 0.0
    for x, y in pts:
        w1 = H1[6] * x + H1[7] * y + H1[8]
        w2 = H2[6] * x + H2[7] * y + H2[8]
        if abs(w1) < 1e-12 or abs(w2) < 1e-12:
            return float("nan")
        x1 = (H1[0] * x + H1[1] * y + H1[2]) / w1
        y1 = (H1[3] * x + H1[4] * y + H1[5]) / w1
        x2 = (H2[0] * x + H2[1] * y + H2[2]) / w2
        y2 = (H2[3] * x + H2[4] * y + H2[5]) / w2
        err += math.hypot(x1 - x2, y1 - y2)
    return err / 4.0


def compute_ssim_rgb(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute luminance SSIM between two BGR images."""
    y1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float64)
    y2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(y1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(y2, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1_sq = cv2.GaussianBlur(y1 * y1, (11, 11), 1.5) - mu1_sq
    s2_sq = cv2.GaussianBlur(y2 * y2, (11, 11), 1.5) - mu2_sq
    s12 = cv2.GaussianBlur(y1 * y2, (11, 11), 1.5) - mu1_mu2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * s12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def compute_overlap_ncc_iou(im1: np.ndarray, im2: np.ndarray) -> tuple[float, float]:
    """Compute normalized cross-correlation (NCC) on overlap and non-black Mask IoU."""
    hh, ww = min(im1.shape[0], im2.shape[0]), min(im1.shape[1], im2.shape[1])
    c1, c2 = im1[:hh, :ww], im2[:hh, :ww]
    m1 = np.any(c1 > 0, axis=2)
    m2 = np.any(c2 > 0, axis=2)
    inter = m1 & m2
    union = m1 | m2
    iou = float(inter.sum()) / float(max(int(union.sum()), 1))
    if not np.any(inter):
        return 0.0, round(iou, 4)
    g1 = cv2.cvtColor(c1, cv2.COLOR_BGR2GRAY).astype(np.float64)[inter]
    g2 = cv2.cvtColor(c2, cv2.COLOR_BGR2GRAY).astype(np.float64)[inter]
    g1 -= g1.mean()
    g2 -= g2.mean()
    ncc = float((g1 * g2).sum() / (math.sqrt(float((g1 ** 2).sum() * (g2 ** 2).sum())) + 1e-12))
    return round(ncc, 4), round(iou, 4)


def compare_panoramas(ref_path: Path, cand_path: Path) -> dict[str, float]:
    """Compute MAE, PSNR, SSIM, max_px_diff, Overlap NCC, and Mask IoU between two panoramas."""
    im1 = cv2.imread(str(ref_path))
    im2 = cv2.imread(str(cand_path))
    if im1 is None or im2 is None:
        return {
            "mae": float("nan"),
            "psnr": float("nan"),
            "ssim": float("nan"),
            "max_px_diff": float("nan"),
            "overlap_ncc": float("nan"),
            "mask_iou": float("nan"),
        }
    hh, ww = min(im1.shape[0], im2.shape[0]), min(im1.shape[1], im2.shape[1])
    c1, c2 = im1[:hh, :ww], im2[:hh, :ww]
    diff = np.abs(c1.astype(np.float64) - c2.astype(np.float64))
    mae = float(diff.mean())
    mse = float((diff ** 2).mean())
    psnr = 99.99 if mse <= 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse))
    ncc, iou = compute_overlap_ncc_iou(c1, c2)
    return {
        "mae": mae,
        "psnr": psnr,
        "ssim": compute_ssim_rgb(c1, c2),
        "max_px_diff": float(diff.max()),
        "overlap_ncc": ncc,
        "mask_iou": iou,
    }


def _run_or_load_pair(ctx: T4ExperimentContext, pair: dict[str, Any], version: int) -> dict[str, Any]:
    out_dir = ctx.raw_dir / f"v{version}" / pair["size"] / pair["category"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_img = out_dir / f"{pair['pair_id']}.jpg"
    out_json = out_img.with_suffix(".json")
    status_json = out_dir / f"{pair['pair_id']}.status.json"

    gt_data = json.loads(pair["pair_json_path"].read_text(encoding="utf-8"))
    H_gt = [float(v) for row in gt_data["homography_b_to_a"] for v in row]

    used_cache = False
    if ctx.reuse_existing and (out_json.exists() or status_json.exists()):
        used_cache = True
        if out_json.exists():
            success = True
            err_msg = ""
        else:
            st = json.loads(status_json.read_text(encoding="utf-8"))
            success = False
            err_msg = st.get("error", "cached failure")
    else:
        cmd = [
            str(ctx.stitch_bin),
            str(pair["left_path"]),
            str(pair["right_path"]),
            str(out_img),
            "--version", str(version),
            "--runs", str(ctx.runs),
        ]
        rc, log_txt = sh(cmd, cwd=ctx.work_root)
        success = (rc == 0 and out_json.exists())
        err_msg = "" if success else (log_txt.splitlines()[-1] if log_txt else f"exit={rc}")
        if not success:
            status_json.write_text(json.dumps({"success": False, "error": err_msg}), encoding="utf-8")

    rec: dict[str, Any] = {
        "version": version,
        "pair_id": pair["pair_id"],
        "site_id": pair["site_id"],
        "category": pair["category"],
        "size": pair["size"],
        "resolution": pair["resolution"],
        "width": pair["width"],
        "height": pair["height"],
        "output_image": out_img,
        "output_json": out_json,
        "H_gt": H_gt,
        "success": success,
        "error": err_msg,
        "cached": used_cache,
    }

    if success:
        data = json.loads(out_json.read_text(encoding="utf-8"))
        rec["gpu_name"] = data.get("gpu_name", ctx.gpu_name)
        rec["keypoints_left"] = int(data["keypoints_left"])
        rec["keypoints_right"] = int(data["keypoints_right"])
        rec["raw_matches"] = int(data["raw_matches"])
        rec["inliers"] = int(data["inliers"])
        rec["avg_inlier_error"] = float(data["avg_inlier_error"])
        rec["pano_w"] = int(data["panorama_width"])
        rec["pano_h"] = int(data["panorama_height"])
        rec["homography"] = [float(x) for x in data["homography"]]
        rec["mace_gt"] = compute_mace(rec["homography"], H_gt, pair["width"], pair["height"])
        rec["io_read_ms"] = float(data["io_read_ms"])
        rec["io_write_ms"] = float(data["io_write_ms"])
        rec["end_to_end_ms"] = float(data["end_to_end_ms"])
        for stat_key in ("avg", "min", "max"):
            for k, v in data[stat_key].items():
                rec[f"{stat_key}_{k}"] = float(v)
        rec["avg_pure_compute_ms"] = (
            rec["avg_stage1_prep_ms"] + rec["avg_stage2_fast_ms"] +
            rec["avg_stage3_brief_ms"] + rec["avg_stage4_matching_ms"] +
            rec["avg_stage5_homography_ms"] + rec["avg_stage6_warping_ms"]
        )
    else:
        rec["gpu_name"] = ctx.gpu_name
        rec["mace_gt"] = float("nan")
    return rec


def run_or_load_version(ctx: T4ExperimentContext, version: int) -> pd.DataFrame:
    """Benchmark all pairs for `version` or load from shared same-session cache."""
    rows = []
    t0 = time.perf_counter()
    for idx, p in enumerate(ctx.all_pairs, 1):
        rec = _run_or_load_pair(ctx, p, version)
        src_tag = "cache" if rec["cached"] else "live"
        status = f"{rec['avg_total_kernel_ms']:.2f} ms" if rec["success"] else f"EXPECTED FAIL ({rec['error'][:42]})"
        print(f"[V{version}|{src_tag}] ({idx:02d}/{len(ctx.all_pairs)}) {p['size']:6s}/{p['category']:11s}/{p['pair_id']} -> {status}")
        rows.append(rec)
    print(f"==> V{version} ready in {time.perf_counter() - t0:.1f}s (GPU: {ctx.gpu_name})\n")
    return pd.DataFrame(rows)


def _std_ok(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["category"] == "standard") & (df["success"])].copy()


def show_per_pair_benchmark_summary(
    ctx: T4ExperimentContext,
    df_ref: pd.DataFrame,
    df_cur: pd.DataFrame,
    ref_label: str,
    cur_label: str,
) -> pd.DataFrame:
    """Display per-pair benchmark table (all 24 pairs) plus any failed pairs."""
    rows = []
    failed_rows = []
    for _, rc in df_cur.iterrows():
        rr = df_ref[(df_ref["pair_id"] == rc["pair_id"]) & (df_ref["size"] == rc["size"])].iloc[0]
        if not rc["success"]:
            failed_rows.append({"Version": cur_label, "Size": rc["size"], "Category": rc["category"], "Pair": rc["pair_id"], "Error": rc["error"]})
        if not rr["success"]:
            failed_rows.append({"Version": ref_label, "Size": rr["size"], "Category": rr["category"], "Pair": rr["pair_id"], "Error": rr["error"]})
        if rc["success"] and rr["success"]:
            rows.append({
                "Size": rc["size"],
                "Category": rc["category"],
                "Pair": rc["pair_id"],
                "Canvas": f"{int(rc['pano_w'])}×{int(rc['pano_h'])}",
                f"{ref_label} Wall (ms)": round(rr["avg_total_kernel_ms"], 2),
                f"{cur_label} Compute (ms)": round(rc["avg_pure_compute_ms"], 2),
                f"{cur_label} PCIe (ms)": round(rc["avg_host_device_transfer_ms"], 2),
                f"{cur_label} Glue (ms)": round(rc["avg_host_overhead_ms"], 2),
                f"{cur_label} Wall (ms)": round(rc["avg_total_kernel_ms"], 2),
                "Speedup": f"{rr['avg_total_kernel_ms'] / rc['avg_total_kernel_ms']:.2f}×",
            })
    df_pairs = pd.DataFrame(rows)
    print(f"=== PER-PAIR BENCHMARK: {cur_label} vs {ref_label} ({ctx.gpu_name}) ===")
    display(df_pairs)
    if failed_rows:
        display(Markdown("**Các cặp không ghép được (pipeline trả lỗi an toàn):**"))
        display(pd.DataFrame(failed_rows))
    return df_pairs


def show_correctness_report(
    ctx: T4ExperimentContext,
    df_ref: pd.DataFrame,
    df_cur: pd.DataFrame,
    ref_label: str,
    cur_label: str,
    expect_bit_exact: bool = False,
) -> pd.DataFrame:
    """Verify correctness across all 24 pairs (standard, challenging & group averages)."""
    rows = []
    for _, rc in df_cur.iterrows():
        rr = df_ref[(df_ref["pair_id"] == rc["pair_id"]) & (df_ref["size"] == rc["size"])].iloc[0]
        if rc["success"] and rr["success"]:
            mace_cr = compute_mace(rc["homography"], rr["homography"], rc["width"], rc["height"])
            max_h_diff = max(abs(a - b) for a, b in zip(rc["homography"], rr["homography"]))
            im_m = compare_panoramas(rr["output_image"], rc["output_image"])
            rows.append({
                "Size": rc["size"],
                "Category": rc["category"],
                "Pair": rc["pair_id"],
                f"Kps({ref_label}|{cur_label})": f"{int(rr['keypoints_left'])}/{int(rr['keypoints_right'])} | {int(rc['keypoints_left'])}/{int(rc['keypoints_right'])}",
                f"Inliers({ref_label}|{cur_label})": f"{int(rr['inliers'])} | {int(rc['inliers'])}",
                f"MACE({ref_label},GT)": round(rr["mace_gt"], 3),
                f"MACE({cur_label},GT)": round(rc["mace_gt"], 3),
                f"MACE({cur_label},{ref_label})": round(mace_cr, 3),
                "max_H_diff": f"{max_h_diff:.2e}",
                "max_px_diff": int(im_m["max_px_diff"]),
                "MAE": round(im_m["mae"], 3),
                "PSNR(dB)": round(im_m["psnr"], 2),
                "SSIM": round(im_m["ssim"], 5),
                "Overlap NCC": im_m["overlap_ncc"],
                "Mask IoU": im_m["mask_iou"],
                "Status": "PASS",
            })
        else:
            rows.append({
                "Size": rc["size"],
                "Category": rc["category"],
                "Pair": rc["pair_id"],
                f"Kps({ref_label}|{cur_label})": "—",
                f"Inliers({ref_label}|{cur_label})": "—",
                f"MACE({ref_label},GT)": round(rr["mace_gt"], 3) if rr["success"] else None,
                f"MACE({cur_label},GT)": None,
                f"MACE({cur_label},{ref_label})": None,
                "max_H_diff": "—",
                "max_px_diff": None,
                "MAE": None,
                "PSNR(dB)": None,
                "SSIM": None,
                "Overlap NCC": None,
                "Mask IoU": None,
                "Status": f"Expected Fail ({rc['error'][:36]})",
            })

    corr_df = pd.DataFrame(rows)
    print(f"=== CORRECTNESS VERIFICATION: {cur_label} vs {ref_label} & GT ({ctx.gpu_name}) ===")
    for cat in ("standard", "challenging"):
        sub = corr_df[corr_df["Category"] == cat].reset_index(drop=True)
        if len(sub) > 0:
            display(Markdown(f"#### Nhóm `{cat}` ({len(sub)} cặp)"))
            display(sub)

    ok_df = corr_df[corr_df["Status"] == "PASS"]
    if len(ok_df) > 0:
        grp_cols = [
            f"MACE({ref_label},GT)", f"MACE({cur_label},GT)", f"MACE({cur_label},{ref_label})",
            "MAE", "PSNR(dB)", "SSIM", "Overlap NCC", "Mask IoU",
        ]
        display(Markdown("#### Trung bình theo nhóm (`standard` vs `challenging`)"))
        display(ok_df.groupby("Category")[grp_cols].mean(numeric_only=True).round(4))

    std_pass = ok_df[ok_df["Category"] == "standard"]
    if expect_bit_exact and len(std_pass) > 0:
        max_px = int(std_pass["max_px_diff"].max())
        print(f"Bit-Exact Check ({cur_label} vs {ref_label}): max_px_diff={max_px} px, min_PSNR={std_pass['PSNR(dB)'].min():.2f} dB")
        assert max_px == 0, f"Expected bit-exact parity between {cur_label} and {ref_label}, got max_px_diff={max_px}"
    return corr_df


def _build_overall_df(
    ctx: T4ExperimentContext,
    dfs: dict[int, pd.DataFrame],
    target_version: int,
    prev_version: int,
    standard_only: bool,
) -> pd.DataFrame:
    def filt(df: pd.DataFrame) -> pd.DataFrame:
        return _std_ok(df) if standard_only else df[df["success"]].copy()

    cur_df = filt(dfs[target_version])
    prev_df = filt(dfs[prev_version])
    v0_df = filt(dfs[0]) if 0 in dfs else None

    rows = []
    for sz in SIZE_ORDER:
        sc = cur_df[cur_df["size"] == sz]
        sp = prev_df[prev_df["size"] == sz]
        tc_wall = sc["avg_total_kernel_ms"].mean()
        tc_comp = sc["avg_pure_compute_ms"].mean()
        tc_xfer = sc["avg_host_device_transfer_ms"].mean()
        tc_gpux = tc_comp + tc_xfer
        tp_wall = sp["avg_total_kernel_ms"].mean()
        tp_comp = sp["avg_pure_compute_ms"].mean()
        tp_gpux = tp_comp + sp["avg_host_device_transfer_ms"].mean()
        row: dict[str, Any] = {
            "GPU": ctx.gpu_name,
            "Độ phân giải": SIZE_LABELS[sz],
            "Pairs": len(sc),
            f"V{prev_version} Wall (ms)": round(tp_wall, 2),
            f"V{target_version} PureComp (ms)": round(tc_comp, 2),
            f"V{target_version} PCIe Xfer (ms)": round(tc_xfer, 2),
            f"V{target_version} GPU+Xfer (ms)": round(tc_gpux, 2),
            f"V{target_version} Host Glue (ms)": round(sc["avg_host_overhead_ms"].mean(), 2),
            f"V{target_version} Wall Avg (ms)": round(tc_wall, 2),
            f"V{target_version} Min / Max (ms)": f"{sc['min_total_kernel_ms'].min():.2f} / {sc['max_total_kernel_ms'].max():.2f}",
            "Spd(Compute)": f"{tp_comp / tc_comp:.2f}×",
            "Spd(GPU+Xfer)": f"{tp_gpux / tc_gpux:.2f}×",
            f"Spd(Wall vs V{prev_version})": f"{tp_wall / tc_wall:.2f}×",
            f"V{target_version} FPS": round(1000.0 / tc_wall, 2),
        }
        if v0_df is not None and prev_version != 0:
            t0 = v0_df[v0_df["size"] == sz]["avg_total_kernel_ms"].mean()
            row["V0 CPU (ms)"] = round(t0, 2)
            row[f"Spd(Wall vs V0)"] = f"{t0 / tc_wall:.2f}×"
        rows.append(row)
    return pd.DataFrame(rows)


def show_overall_and_io_tables(
    ctx: T4ExperimentContext,
    dfs: dict[int, pd.DataFrame],
    target_version: int,
    prev_version: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Display overall standard, overall all-pairs, and Disk I/O tables."""
    overall_std = _build_overall_df(ctx, dfs, target_version, prev_version, standard_only=True)
    overall_all = _build_overall_df(ctx, dfs, target_version, prev_version, standard_only=False)

    cur_std = _std_ok(dfs[target_version])
    prev_std = _std_ok(dfs[prev_version])
    io_rows = []
    for sz in SIZE_ORDER:
        sc = cur_std[cur_std["size"] == sz]
        sp = prev_std[prev_std["size"] == sz]
        io_rows.append({
            "Độ phân giải": SIZE_LABELS[sz],
            f"V{prev_version} Read (ms)": round(sp["io_read_ms"].mean(), 2),
            f"V{prev_version} Write (ms)": round(sp["io_write_ms"].mean(), 2),
            f"V{prev_version} E2E (ms)": round(sp["end_to_end_ms"].mean(), 2),
            f"V{target_version} Read (ms)": round(sc["io_read_ms"].mean(), 2),
            f"V{target_version} Write (ms)": round(sc["io_write_ms"].mean(), 2),
            f"V{target_version} E2E (ms)": round(sc["end_to_end_ms"].mean(), 2),
        })
    io_df = pd.DataFrame(io_rows)

    print(f"=== OVERALL PERFORMANCE — 5 STANDARD PAIRS (--runs {ctx.runs}, GPU: {ctx.gpu_name}) ===")
    display(overall_std)
    print(f"=== OVERALL PERFORMANCE — ALL SUCCESSFUL PAIRS (standard + challenging) ===")
    display(overall_all)
    print(f"=== DISK I/O & END-TO-END WALL CLOCK (1 Warm-up + {ctx.runs} Runs) ===")
    display(io_df)
    return overall_std, overall_all, io_df


def show_stage_substep_transfer_reports(
    ctx: T4ExperimentContext,
    df_ref: pd.DataFrame,
    df_cur: pd.DataFrame,
    ref_label: str,
    cur_label: str,
) -> dict[str, pd.DataFrame]:
    """Display 6-stage, 20-substep (all 3 resolutions), PCIe transfer tables and charts."""
    s_ref, s_cur = _std_ok(df_ref), _std_ok(df_cur)
    tables: dict[str, pd.DataFrame] = {}

    # 1. 6-Stage comparison across 3 resolutions
    stage_rows = []
    for sz in SIZE_ORDER:
        sr = s_ref[s_ref["size"] == sz]
        sc = s_cur[s_cur["size"] == sz]
        tot_c = sc["avg_total_kernel_ms"].mean()
        for col, _, name in STAGE_SPECS:
            vr = sr[f"avg_{col}"].mean()
            vc = sc[f"avg_{col}"].mean()
            stage_rows.append({
                "Size": sz,
                "Stage": name,
                f"{ref_label} (ms)": round(vr, 3),
                f"{cur_label} (ms)": round(vc, 3),
                f"{cur_label} Min/Max (ms)": f"{sc[f'min_{col}'].min():.3f} / {sc[f'max_{col}'].max():.3f}",
                f"{cur_label} Share (%)": round(100.0 * vc / tot_c, 1),
                f"Speedup ({ref_label}/{cur_label})": f"{vr / max(vc, 1e-6):.2f}×",
            })
    tables["stages"] = pd.DataFrame(stage_rows)
    print(f"=== 6-STAGE COMPARISON: {cur_label} vs {ref_label} ({ctx.gpu_name}) ===")
    display(tables["stages"])

    # 2. 20 Sub-steps for ALL 3 resolutions
    print(f"=== 20 SUB-STEPS (ALL 3 RESOLUTIONS): {cur_label} vs {ref_label} ({ctx.gpu_name}) ===")
    for sz in SIZE_ORDER:
        sr_sz = s_ref[s_ref["size"] == sz]
        sc_sz = s_cur[s_cur["size"] == sz]
        sub_rows = []
        for key, st_name, desc in SUBSTEP_SPECS:
            vr = sr_sz[f"avg_{key}"].mean()
            vc = sc_sz[f"avg_{key}"].mean()
            sub_rows.append({
                "Stage": st_name,
                "Key": key,
                "Sub-step": desc,
                f"{ref_label} (ms)": round(vr, 4),
                f"{cur_label} (ms)": round(vc, 4),
                f"{cur_label} Min/Max (ms)": f"{sc_sz[f'min_{key}'].min():.4f} / {sc_sz[f'max_{key}'].max():.4f}",
                "Speedup": f"{vr / max(vc, 1e-6):.2f}×" if vc > 1e-6 else "—",
            })
        sub_df = pd.DataFrame(sub_rows)
        tables[f"substeps_{sz}"] = sub_df
        display(Markdown(f"#### Sub-steps — {SIZE_LABELS[sz]}"))
        display(sub_df)

    # 3. PCIe Transfer & Host Glue breakdown across 3 resolutions
    xfer_keys = [f"s{i}_transfer_ms" for i in range(1, 7)] + ["host_device_transfer_ms", "host_overhead_ms"]
    xfer_rows = []
    for sz in SIZE_ORDER:
        sr = s_ref[s_ref["size"] == sz]
        sc = s_cur[s_cur["size"] == sz]
        for k in xfer_keys:
            vr = sr[f"avg_{k}"].mean()
            vc = sc[f"avg_{k}"].mean()
            xfer_rows.append({
                "Size": sz,
                "Metric": k,
                f"{ref_label} (ms)": round(vr, 3),
                f"{cur_label} (ms)": round(vc, 3),
                f"{cur_label} Min/Max (ms)": f"{sc[f'min_{k}'].min():.3f} / {sc[f'max_{k}'].max():.3f}",
                "Ratio": f"{vr / max(vc, 1e-6):.2f}×" if vc > 1e-6 else "—",
            })
    tables["transfers"] = pd.DataFrame(xfer_rows)
    print(f"=== PCIe TRANSFER & HOST GLUE BREAKDOWN: {cur_label} vs {ref_label} ({ctx.gpu_name}) ===")
    display(tables["transfers"])

    # 4. Charts: 4K Stage Bar Comparison + Stacked Breakdown across 3 resolutions
    sr_4k, sc_4k = s_ref[s_ref["size"] == "large"], s_cur[s_cur["size"] == "large"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    labels = [s[2].split(": ")[1] for s in STAGE_SPECS]
    vals_r = [sr_4k[f"avg_{s[0]}"].mean() for s in STAGE_SPECS]
    vals_c = [sc_4k[f"avg_{s[0]}"].mean() for s in STAGE_SPECS]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.18, vals_r, width=0.36, label=ref_label, color="#4C72B0")
    axes[0].bar(x + 0.18, vals_c, width=0.36, label=cur_label, color="#55A868")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Time @ 4K (ms)")
    axes[0].set_title(f"4K Per-Stage Compute: {ref_label} vs {cur_label} ({ctx.gpu_name})")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    comp_specs = [
        ("avg_stage1_prep_ms", "Stage 1", "#4C72B0"),
        ("avg_stage2_fast_ms", "Stage 2", "#DD8452"),
        ("avg_stage3_brief_ms", "Stage 3", "#55A868"),
        ("avg_stage4_matching_ms", "Stage 4", "#C44E52"),
        ("avg_stage5_homography_ms", "Stage 5", "#8172B3"),
        ("avg_stage6_warping_ms", "Stage 6", "#937860"),
        ("avg_host_device_transfer_ms", "PCIe Xfer", "#DA8BC3"),
        ("avg_host_overhead_ms", "Host Glue", "#8C8C8C"),
    ]
    sx = np.arange(len(SIZE_ORDER) * 2)
    bottom = np.zeros(len(SIZE_ORDER) * 2)
    for col, lbl, c in comp_specs:
        vals = []
        for sz in SIZE_ORDER:
            vals.append(s_ref[s_ref["size"] == sz][col].mean())
            vals.append(s_cur[s_cur["size"] == sz][col].mean())
        axes[1].bar(sx, vals, bottom=bottom, label=lbl, color=c)
        bottom += np.array(vals)
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels([f"{sz}\n{lbl}" for sz in SIZE_ORDER for lbl in (ref_label, cur_label)], fontsize=8)
    axes[1].set_ylabel("Wall Time (ms)")
    axes[1].set_title(f"Wall Time Breakdown ({ref_label} vs {cur_label})")
    axes[1].legend(loc="upper left", fontsize=7.5, ncol=2)
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()
    return tables


def show_bottleneck_and_nsys(
    ctx: T4ExperimentContext,
    df_cur: pd.DataFrame,
    cur_label: str,
    nsys_versions: list[int],
    timeline_images: list[tuple[str, str]] | None = None,
    runs: int = 2,
) -> tuple[pd.DataFrame, dict[int, str]]:
    """Display bottleneck share table, 4K bottleneck chart, and nsys 4K stats/timelines."""
    s_cur = _std_ok(df_cur)
    b_rows = []
    for sz in SIZE_ORDER:
        g = s_cur[s_cur["size"] == sz]
        wall = g["avg_total_kernel_ms"].mean()
        glue_pct = 100.0 * g["avg_host_overhead_ms"].mean() / wall
        xfer_pct = 100.0 * g["avg_host_device_transfer_ms"].mean() / wall
        s6_pct = 100.0 * g["avg_stage6_warping_ms"].mean() / wall
        s1_5_pct = 100.0 * (
            g["avg_stage1_prep_ms"] + g["avg_stage2_fast_ms"] +
            g["avg_stage3_brief_ms"] + g["avg_stage4_matching_ms"] +
            g["avg_stage5_homography_ms"]
        ).mean() / wall
        b_rows.append({
            "Độ phân giải": SIZE_LABELS[sz],
            f"{cur_label} Wall (ms)": round(wall, 2),
            "Host Glue (%)": round(glue_pct, 1),
            "PCIe Xfer (%)": round(xfer_pct, 1),
            "Stage 6 (%)": round(s6_pct, 1),
            "Stage 1..5 (%)": round(s1_5_pct, 1),
        })
    bott_df = pd.DataFrame(b_rows)
    print(f"=== BOTTLENECK SHARE TABLE — {cur_label} ({ctx.gpu_name}) ===")
    display(bott_df)

    # 4K Bottleneck Horizontal Bar Chart
    g4 = s_cur[s_cur["size"] == "large"]
    parts = {
        "Host Glue Overhead": g4["avg_host_overhead_ms"].mean(),
        "PCIe Transfer (H2D+D2H)": g4["avg_host_device_transfer_ms"].mean(),
        "Stage 6 (Warp+Blend)": g4["avg_stage6_warping_ms"].mean(),
        "Stage 5 (RANSAC DLT)": g4["avg_stage5_homography_ms"].mean(),
        "Stage 2 (FAST-9)": g4["avg_stage2_fast_ms"].mean(),
        "Stages 1+3+4": (g4["avg_stage1_prep_ms"] + g4["avg_stage3_brief_ms"] + g4["avg_stage4_matching_ms"]).mean(),
    }
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    keys = list(parts.keys())[::-1]
    vals = list(parts.values())[::-1]
    ax.barh(keys, vals, color=["#4C72B0", "#55A868", "#8172B3", "#937860", "#DD8452", "#C44E52"])
    ax.set_xlabel("Thời gian trung bình @ 4K (ms)")
    ax.set_title(f"{cur_label} Bottleneck Breakdown @ 4K ({ctx.gpu_name})")
    tot4 = sum(vals)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.015, i, f"{v:.2f} ms ({100.0 * v / max(tot4, 1e-6):.1f}%)", va="center", fontsize=8.5)
    ax.set_xlim(0, max(vals) * 1.32)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.show()

    nsys_res = run_and_show_nsys(ctx, nsys_versions, timeline_images=timeline_images, runs=runs)
    return bott_df, nsys_res


_NSYS_PROGRESS_RE = re.compile(r"^\s*\[\d+/\d+\]\s*\[")
_NSYS_CUDA_HEADERS = (
    "cuda_api_sum",
    "CUDA API Summary",
    "cuda_gpu_kern_sum",
    "CUDA GPU Kernel Summary",
    "cuda_gpu_mem_time_sum",
    "CUDA GPU Memory",
)


def _extract_nsys_cuda_summary(raw_output: str) -> str:
    """Strip nsys progress-bar spam and keep only CUDA API/kernel/memory summary tables."""
    cleaned = [
        ln for ln in raw_output.splitlines()
        if not _NSYS_PROGRESS_RE.match(ln)
        and not ln.lstrip().startswith("Processing [")
        and not ln.lstrip().startswith("Generating '/tmp/")
    ]
    start_idx = next(
        (i for i, ln in enumerate(cleaned) if any(h in ln for h in _NSYS_CUDA_HEADERS)),
        None,
    )
    if start_idx is not None:
        cleaned = cleaned[start_idx:]
    end_idx = next(
        (i for i, ln in enumerate(cleaned) if ln.lstrip().startswith("SKIPPED:")),
        len(cleaned),
    )
    return "\n".join(cleaned[:end_idx]).strip()


def run_and_show_nsys(
    ctx: T4ExperimentContext,
    versions: list[int],
    timeline_images: list[tuple[str, str]] | None = None,
    runs: int = 2,
) -> dict[int, str]:
    """Run or load cached nsys profile @ 4K for the requested versions and display stats."""
    prof_dir = ctx.raw_dir / "profiling"
    prof_dir.mkdir(parents=True, exist_ok=True)
    left = ctx.work_root / "datasets/processed/large/standard/site_01_pair_01_left_3840x2160.jpg"
    right = ctx.work_root / "datasets/processed/large/standard/site_01_pair_01_right_3840x2160.jpg"

    results: dict[int, str] = {}
    for v in versions:
        stats_file = prof_dir / f"v{v}_4k_stats.txt"
        rep_file = prof_dir / f"v{v}_4k.nsys-rep"
        if ctx.reuse_existing and stats_file.exists():
            txt = _extract_nsys_cuda_summary(stats_file.read_text(encoding="utf-8"))
        elif not ctx.run_nsys:
            txt = "[SKIP] RUN_NSYS=False."
        elif not ctx.has_nsys:
            txt = "[SKIP] nsys không được cài đặt trong môi trường này."
        else:
            out_img = prof_dir / f"v{v}_4k.jpg"
            rep_prefix = prof_dir / f"v{v}_4k"
            rc, out = sh([
                "nsys", "profile", "--force-overwrite=true", "--stats=true",
                "-o", str(rep_prefix),
                str(ctx.stitch_bin), str(left), str(right), str(out_img),
                "--version", str(v), "--runs", str(runs),
            ], cwd=ctx.work_root)
            if rc != 0:
                txt = f"[WARN] nsys exited with code {rc}:\n" + "\n".join(out.splitlines()[-25:])
            else:
                txt = _extract_nsys_cuda_summary(out) or "\n".join(out.splitlines()[-40:])
                stats_file.write_text(txt + "\n", encoding="utf-8")

        results[v] = txt
        print(f"=== NSIGHT SYSTEMS SUMMARY: V{v} (4K, {ctx.gpu_name}) ===")
        print(txt)
        if rep_file.exists():
            print(f"[nsys-rep] {rep_file.relative_to(ctx.work_root)} ({rep_file.stat().st_size / (1024 * 1024):.2f} MB)")
        print()

    for cap, rel in (timeline_images or []):
        p = ctx.work_root / rel
        if p.exists():
            display(Markdown(f"**{cap}**"))
            display(IPyImage(filename=str(p), width=950))
    return results


def show_visual_gallery(
    ctx: T4ExperimentContext,
    df_ref: pd.DataFrame,
    df_cur: pd.DataFrame,
    ref_label: str,
    cur_label: str,
    out_subdir: str,
) -> None:
    """Display 15 standard panoramas contact sheet, |Cur - Ref|x20 visual diff, and all 5 4K vs GT."""
    out_dir = ctx.out_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Contact sheet 15 standard panoramas of cur_label
    cur_std = _std_ok(df_cur)
    fig, axes = plt.subplots(3, 5, figsize=(20, 7.5))
    for r_i, sz in enumerate(SIZE_ORDER):
        sub = cur_std[cur_std["size"] == sz].sort_values("pair_id")
        for c_i in range(5):
            ax = axes[r_i, c_i]
            if c_i < len(sub):
                rec = sub.iloc[c_i]
                im = cv2.imread(str(rec["output_image"]))
                if im is not None:
                    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                ax.set_title(f"{sz}/{rec['site_id']} (MACE={rec['mace_gt']:.2f})", fontsize=8.5)
            ax.axis("off")
    fig.suptitle(f"{cur_label} Contact Sheet — 15 Standard Panoramas ({ctx.gpu_name})", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "contact_sheet_15.jpg", dpi=130)
    plt.show()

    # 2. Visual Diff |Cur - Ref| x 20
    samples = [("medium", "site_01_pair_01"), ("large", "site_04_pair_01")]
    fig, axes = plt.subplots(len(samples), 3, figsize=(16, 3.6 * len(samples)))
    for r_i, (sz, pid) in enumerate(samples):
        rr = df_ref[(df_ref["size"] == sz) & (df_ref["pair_id"] == pid)].iloc[0]
        rc = df_cur[(df_cur["size"] == sz) & (df_cur["pair_id"] == pid)].iloc[0]
        im_r = cv2.imread(str(rr["output_image"]))
        im_c = cv2.imread(str(rc["output_image"]))
        hh, ww = min(im_r.shape[0], im_c.shape[0]), min(im_r.shape[1], im_c.shape[1])
        diff20 = np.clip(np.abs(im_r[:hh, :ww].astype(np.int16) - im_c[:hh, :ww].astype(np.int16)) * 20, 0, 255).astype(np.uint8)
        for c_i, (im, ttl) in enumerate([(im_r, f"{sz}/{pid} {ref_label}"), (im_c, f"{sz}/{pid} {cur_label}"), (diff20, f"|{cur_label} - {ref_label}| × 20")]):
            axes[r_i, c_i].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            axes[r_i, c_i].set_title(ttl, fontsize=9)
            axes[r_i, c_i].axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "visual_diff_samples.png", dpi=130)
    plt.show()

    # 3. All 5 Large 4K Standard pairs vs Ground Truth
    std_large = cur_std[cur_std["size"] == "large"].sort_values("pair_id")
    fig, axes = plt.subplots(len(std_large), 2, figsize=(14, 3.1 * len(std_large)))
    if len(std_large) == 1:
        axes = np.expand_dims(axes, axis=0)
    for r_i, (_, rc) in enumerate(std_large.iterrows()):
        p_meta = next(p for p in ctx.all_pairs if p["size"] == "large" and p["pair_id"] == rc["pair_id"])
        im_c = cv2.imread(str(rc["output_image"]))
        im_gt = cv2.imread(str(p_meta["gt_image_path"]))
        axes[r_i, 0].imshow(cv2.cvtColor(im_c, cv2.COLOR_BGR2RGB))
        axes[r_i, 0].set_title(f"4K {rc['pair_id']} — {cur_label} ({int(rc['pano_w'])}×{int(rc['pano_h'])}, MACE={rc['mace_gt']:.2f} px)", fontsize=9)
        axes[r_i, 0].axis("off")
        axes[r_i, 1].imshow(cv2.cvtColor(im_gt, cv2.COLOR_BGR2RGB))
        axes[r_i, 1].set_title(f"4K {rc['pair_id']} — Ground Truth", fontsize=9)
        axes[r_i, 1].axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "large_4k_vs_gt.jpg", dpi=120)
    plt.show()


def export_and_conclude(
    ctx: T4ExperimentContext,
    version: int,
    prev_version: int,
    dfs: dict[int, pd.DataFrame],
    corr_df: pd.DataFrame,
    overall_std: pd.DataFrame,
    overall_all: pd.DataFrame,
    io_df: pd.DataFrame,
    stage_tables: dict[str, pd.DataFrame],
    bott_df: pd.DataFrame,
    next_bottleneck_note: str,
) -> None:
    """Export all CSVs, build per-version .tar.gz bundle, and render dynamic conclusion."""
    out_dir = ctx.out_root / f"v{version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    overall_std.to_csv(out_dir / "overall_standard.csv", index=False)
    overall_all.to_csv(out_dir / "overall_all.csv", index=False)
    io_df.to_csv(out_dir / "io_e2e.csv", index=False)
    corr_df.to_csv(out_dir / "correctness.csv", index=False)
    bott_df.to_csv(out_dir / "bottleneck.csv", index=False)
    for k, tdf in stage_tables.items():
        tdf.to_csv(out_dir / f"{k}.csv", index=False)

    bundle_path = ctx.out_root / f"v{version}_t4_bundle.tar.gz"
    bundled_nsys: list[str] = []
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(out_dir, arcname=f"v{version}")
        prof_dir = ctx.raw_dir / "profiling"
        if prof_dir.exists():
            for pattern in ("*.nsys-rep", "*_stats.txt"):
                for f in sorted(prof_dir.glob(pattern)):
                    tar.add(f, arcname=f"profiling/{f.name}")
                    if f.suffix == ".nsys-rep":
                        bundled_nsys.append(f.name)

    # Trigger Colab download only when running standalone (not inside run_all_t4_experiments.py)
    if Path("/content").exists() and os.environ.get("T4_EXP_REUSE_CACHE", "0") != "1":
        try:
            from google.colab import files
            files.download(str(bundle_path))
        except Exception:
            pass

    cur_std = _std_ok(dfs[version])
    prev_std = _std_ok(dfs[prev_version])
    v0_std = _std_ok(dfs[0]) if 0 in dfs else None
    std_c = corr_df[(corr_df["Category"] == "standard") & (corr_df["Status"] == "PASS")]

    lines = [
        f"### Kết luận tự động cho V{version} trên `{ctx.gpu_name}` (`sm_{ctx.cuda_arch}`)",
        f"- **Gói kết quả:** `{bundle_path.relative_to(ctx.work_root)}` ({bundle_path.stat().st_size / (1024 * 1024):.2f} MB)"
        + (f" — kèm `profiling/`: `{', '.join(bundled_nsys)}`" if bundled_nsys else ""),
        f"- **Tính đúng đắn (`standard`):** `{len(std_c)}/15` cặp PASS; `MACE vs GT` trung bình = **`{std_c[f'MACE(V{version},GT)'].mean():.2f} px`**, `SSIM` = **`{std_c['SSIM'].mean():.5f}`**, `Overlap NCC` = **`{std_c['Overlap NCC'].mean():.4f}`**, `Mask IoU` = **`{std_c['Mask IoU'].mean():.4f}`**.",
    ]
    for sz in SIZE_ORDER:
        tc = cur_std[cur_std["size"] == sz]["avg_total_kernel_ms"].mean()
        tp = prev_std[prev_std["size"] == sz]["avg_total_kernel_ms"].mean()
        msg = f"- **{SIZE_LABELS[sz]}:** `V{version}` đạt **`{tc:.2f} ms`** (tăng tốc **`{tp / tc:.2f}×`** so với `V{prev_version}` `{tp:.2f} ms`"
        if v0_std is not None and prev_version != 0:
            t0 = v0_std[v0_std["size"] == sz]["avg_total_kernel_ms"].mean()
            msg += f" và **`{t0 / tc:.2f}×`** so với `V0` `{t0:.2f} ms`"
        msg += ")."
        lines.append(msg)
    lines.append(f"- **Định hướng APOD tiếp theo:** {next_bottleneck_note}")
    display(Markdown("\n".join(lines)))
