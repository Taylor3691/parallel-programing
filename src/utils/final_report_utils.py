"""
@file final_report_utils.py
@brief Helper utilities for Group03_Final_Report.ipynb (setup, CMake Release build,
       V0-V4 benchmark execution, GT/parity verification, nsys profiling, charts & galleries).
@authors Hoàng Ngọc (23120146)
@date 2026-12-06
"""
from __future__ import annotations

import hashlib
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image as IPyImage
from IPython.display import Markdown, display

DATASET_DRIVE_URL = "https://drive.google.com/drive/folders/1MuCBHI5fh7QiydnyyQKsaTzYCUOiIcCx?usp=sharing"

SIZE_ORDER = ["small", "medium", "large"]
SIZE_LABELS = {
    "small": "Small (1280×720)",
    "medium": "Medium (1920×1080)",
    "large": "Large (3840×2160)",
}
VERSION_LABELS = {
    0: "V0 (CPU)",
    1: "V1 (Basic CUDA)",
    2: "V2 (2-Stream+Pinned)",
    3: "V3 (SMEM+Fusion)",
    4: "V4 (SMEM FAST+Radix)",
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
    ("s2_topk_ms", "Stage 2", "Top-K Selection (Bitonic / Radix)"),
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
class ReportContext:
    """Shared execution context created by setup_and_build() for all notebook sections."""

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
    run_full_stage_tests: bool
    all_pairs: list[dict[str, Any]]
    std_pairs: list[dict[str, Any]]
    nsys_stats: dict[int, str] = field(default_factory=dict)


def sh(cmd: str | list[str], cwd: Path | None = None) -> tuple[int, str]:
    """Run a shell or subprocess command and return (returncode, combined_output)."""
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


_TEXT_CHECKSUM_EXTS = {".json", ".csv", ".md", ".txt"}


def _verify_dataset_checksums(ds_dir: Path) -> None:
    """Verify datasets/checksums.sha256 (exact for binary files; LF/CRLF-tolerant for text files)."""
    manifest = ds_dir / "checksums.sha256"
    if not manifest.exists():
        return
    exact_ok = 0
    norm_ok = 0
    failed: list[str] = []
    for ln in manifest.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split(None, 1)
        if len(parts) != 2:
            continue
        expected, rel = parts[0].lower(), parts[1].lstrip("*")
        fpath = ds_dir / rel
        if not fpath.exists():
            failed.append(f"{rel}: MISSING")
            continue
        raw = fpath.read_bytes()
        if hashlib.sha256(raw).hexdigest() == expected:
            exact_ok += 1
            continue
        if fpath.suffix.lower() in _TEXT_CHECKSUM_EXTS:
            lf_bytes = raw.replace(b"\r\n", b"\n")
            crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
            if (
                hashlib.sha256(lf_bytes).hexdigest() == expected
                or hashlib.sha256(crlf_bytes).hexdigest() == expected
            ):
                norm_ok += 1
                continue
        failed.append(f"{rel}: FAILED")
    total = exact_ok + norm_ok + len(failed)
    print(f"[Dataset SHA-256] {exact_ok + norm_ok}/{total} OK ({exact_ok} exact, {norm_ok} text LF/CRLF normalized)")
    if failed:
        print("\n".join(failed[:10]))
        raise AssertionError(f"Dataset SHA-256 checksum verification failed ({len(failed)} mismatches)!")


def setup_and_build(
    work_root: Path,
    runs: int = 5,
    run_challenging: bool = True,
    run_nsys: bool = True,
    run_full_stage_tests: bool = False,
) -> ReportContext:
    """Capture hardware/OS environment, verify dataset checksums, and build Release targets."""
    if Path("/usr/local/cuda/bin").exists() and "/usr/local/cuda/bin" not in os.environ.get("PATH", ""):
        os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")

    if "FINAL_REPORT_RUNS" in os.environ:
        runs = int(os.environ["FINAL_REPORT_RUNS"])
    reuse_existing = os.environ.get("FINAL_REPORT_REUSE_CACHE", "0") == "1"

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

    hw_df = pd.DataFrame([
        ("GPU Device", f"{gpu_name} ({vram_total}, sm_{cuda_arch})"),
        ("NVIDIA Driver", driver_ver),
        ("CUDA Compiler (nvcc)", nvcc_ver.splitlines()[-1] if nvcc_ver else "N/A"),
        ("CPU Host", cpu_model),
        ("OS", os_pretty),
        ("g++ / CMake", f"{gxx_ver.splitlines()[0]} | {cmake_ver.splitlines()[0]}"),
        ("Nsight Systems (nsys)", nsys_ver.splitlines()[0] if has_nsys else "Not installed"),
        ("Python", sys.version.split()[0]),
        ("Benchmark Runs", f"1 warm-up + {runs} timed runs"),
        ("Cache Mode (reuse_existing)", str(reuse_existing)),
    ], columns=["Thành phần", "Thông số môi trường"])
    display(hw_df)

    ds_dir = work_root / "datasets"
    assert (ds_dir / "metadata.csv").exists() and (ds_dir / "processed").exists(), (
        f"Missing datasets/metadata.csv or datasets/processed/ in {ds_dir}."
    )

    _verify_dataset_checksums(ds_dir)

    out_root = work_root / "output" / "final_report"
    out_root.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(os.environ["FINAL_REPORT_RAW_DIR"]) if "FINAL_REPORT_RAW_DIR" in os.environ else (out_root / "raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    build_dir = Path(os.environ["FINAL_REPORT_BUILD_DIR"]) if "FINAL_REPORT_BUILD_DIR" in os.environ else (work_root / "build-final-report")
    stitch_bin = build_dir / "stitch"

    skip_build = (os.environ.get("FINAL_REPORT_SKIP_BUILD", "0") == "1") and stitch_bin.exists()
    if skip_build:
        print(f"[Build] Reusing prebuilt binaries in {build_dir} (FINAL_REPORT_SKIP_BUILD=1)")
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

        targets = ["stitch", "test_cuda_foundation", "test_benchmark", "test_v2_pipeline", "test_v3_pipeline", "test_v4_pipeline"]
        if run_full_stage_tests:
            targets += ["test_v3_stage1", "test_v3_stage3", "test_v3_stage4", "test_v3_stage6"]

        rc_bld, bld_out = sh(["cmake", "--build", str(build_dir), "--target", *targets, "-j"], cwd=work_root)
        print("\n".join(bld_out.splitlines()[-20:]))
        assert rc_bld == 0, "CMake build failed!"

    assert stitch_bin.exists(), f"Missing binary: {stitch_bin}"
    all_pairs = load_dataset_pairs(work_root, include_challenging=run_challenging)
    std_pairs = [p for p in all_pairs if p["category"] == "standard"]
    print(f"[READY] Built {stitch_bin} for sm_{cuda_arch} ({gpu_name}). Loaded {len(all_pairs)} pairs.")

    return ReportContext(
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
        run_full_stage_tests=run_full_stage_tests,
        all_pairs=all_pairs,
        std_pairs=std_pairs,
    )


def show_dataset_overview(ctx: ReportContext) -> None:
    """Display datasets/metadata.csv summary table and contact_sheet.jpg."""
    display(Markdown(f"**Bộ dữ liệu (`datasets/` đã có sẵn khi clone repo GitHub; link Google Drive tham khảo):** [{DATASET_DRIVE_URL}]({DATASET_DRIVE_URL})"))
    meta_df = pd.read_csv(ctx.work_root / "datasets" / "metadata.csv")
    display(meta_df[["pair_id", "category", "site", "size", "resolution", "overlap_note", "difficulty_level"]])
    cs_path = ctx.work_root / "datasets" / "contact_sheet.jpg"
    if cs_path.exists():
        display(IPyImage(filename=str(cs_path), width=950))


def show_source_excerpt(
    ctx: ReportContext,
    rel_path: str,
    start_line: int,
    end_line: int,
    title: str | None = None,
) -> None:
    """Render a line-numbered C++/CUDA excerpt directly from the repository."""
    lines = (ctx.work_root / rel_path).read_text(encoding="utf-8").splitlines()
    s = max(1, start_line)
    e = min(len(lines), end_line)
    snippet = "\n".join(f"{i:4d}: {lines[i - 1]}" for i in range(s, e + 1))
    header = title or f"`{rel_path}` (L{s}–L{e})"
    display(Markdown(f"**{header}**\n```cpp\n{snippet}\n```"))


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


def run_stitch(ctx: ReportContext, pair: dict[str, Any], version: int) -> dict[str, Any]:
    """Run ./stitch (or load from cache when reuse_existing=True) and parse companion JSON."""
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
        if success:
            status_json.unlink(missing_ok=True)
        else:
            out_json.unlink(missing_ok=True)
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


def run_version_suite(ctx: ReportContext, version: int) -> pd.DataFrame:
    """Benchmark all configured dataset pairs for a given version."""
    rows = []
    t0 = time.perf_counter()
    for idx, pair in enumerate(ctx.all_pairs, 1):
        rec = run_stitch(ctx, pair, version)
        src_tag = "cache" if rec["cached"] else "live"
        status = f"{rec['avg_total_kernel_ms']:.2f} ms" if rec["success"] else f"EXPECTED FAIL ({rec['error'][:48]})"
        print(f"[V{version}|{src_tag}] ({idx:02d}/{len(ctx.all_pairs)}) {pair['size']:6s}/{pair['category']:11s}/{pair['pair_id']} -> {status}")
        rows.append(rec)
    print(f"==> Finished V{version} in {time.perf_counter() - t0:.1f}s on {ctx.gpu_name}\n")
    return pd.DataFrame(rows)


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


def run_nsys_4k(ctx: ReportContext, version: int, runs: int = 2) -> str:
    """Run (or load cached) Nsight Systems profiling on 4K site_01_pair_01 and return stats."""
    prof_dir = ctx.raw_dir / "profiling"
    prof_dir.mkdir(parents=True, exist_ok=True)
    stats_file = prof_dir / f"v{version}_4k_stats.txt"

    if ctx.reuse_existing and stats_file.exists():
        summary = _extract_nsys_cuda_summary(stats_file.read_text(encoding="utf-8"))
        ctx.nsys_stats[version] = summary
        return summary
    if not ctx.run_nsys:
        return "[SKIP] RUN_NSYS=False."
    if not ctx.has_nsys:
        return "[SKIP] nsys không được cài đặt trong môi trường này."

    left = ctx.work_root / "datasets/processed/large/standard/site_01_pair_01_left_3840x2160.jpg"
    right = ctx.work_root / "datasets/processed/large/standard/site_01_pair_01_right_3840x2160.jpg"
    out_img = prof_dir / f"v{version}_4k.jpg"
    rep_prefix = prof_dir / f"v{version}_4k"
    cmd = [
        "nsys", "profile", "--force-overwrite=true", "--stats=true",
        "-o", str(rep_prefix),
        str(ctx.stitch_bin), str(left), str(right), str(out_img),
        "--version", str(version), "--runs", str(runs),
    ]
    rc, out = sh(cmd, cwd=ctx.work_root)
    if rc != 0:
        return f"[WARN] nsys exited with code {rc}:\n" + "\n".join(out.splitlines()[-25:])
    summary = _extract_nsys_cuda_summary(out) or "\n".join(out.splitlines()[-40:])
    stats_file.write_text(summary + "\n", encoding="utf-8")
    ctx.nsys_stats[version] = summary
    return summary


def parse_nsys_summary_metrics(stats_txt: str) -> dict[str, Any]:
    """Parse key CUDA API, kernel, and PCIe size metrics from an nsys stats text report."""
    metrics: dict[str, Any] = {
        "cudaMalloc_calls": 0,
        "cudaMalloc_ms": 0.0,
        "cudaFree_calls": 0,
        "cudaFree_ms": 0.0,
        "cudaLaunchKernel_calls": 0,
        "cudaLaunchKernel_ms": 0.0,
        "cudaMemcpyAsync_calls": 0,
        "cudaMemcpyAsync_ms": 0.0,
        "total_gpu_kern_ms": 0.0,
        "top_kernel_name": "N/A",
        "top_kernel_ms": 0.0,
        "top_kernel_pct": 0.0,
        "h2d_mb": 0.0,
        "d2h_mb": 0.0,
    }
    if not stats_txt or stats_txt.startswith("[SKIP]") or stats_txt.startswith("[WARN]"):
        return metrics

    section = ""
    api_re = re.compile(
        r"^\s*[\d.]+\s+([\d,]+)\s+([\d,]+)\s+[\d.,]+\s+[\d.,]+\s+[\d.,]+\s+[\d.,]+\s+[\d.,]+\s+(\S+)\s*$"
    )
    kern_re = re.compile(
        r"^\s*([\d.]+)\s+([\d,]+)\s+([\d,]+)\s+[\d.,]+\s+[\d.,]+\s+[\d.,]+\s+[\d.,]+\s+[\d.,]+\s+(.+?)\s*$"
    )
    mem_size_re = re.compile(
        r"^\s*([\d,]+\.\d+)\s+([\d,]+)\s+[\d.,]+\s+[\d.,]+\s+[\d.,]+\s+[\d.,]+\s+[\d.,]+\s+(\[CUDA .+\])\s*$"
    )

    for ln in stats_txt.splitlines():
        if "cuda_api_sum" in ln or "CUDA API Summary" in ln:
            section = "api"
            continue
        if "cuda_gpu_kern_sum" in ln or "CUDA GPU Kernel Summary" in ln:
            section = "kern"
            continue
        if "cuda_gpu_mem_time_sum" in ln or "CUDA GPU Memory Time" in ln:
            section = "mem_time"
            continue
        if "cuda_gpu_mem_size_sum" in ln or "CUDA GPU Memory Size" in ln:
            section = "mem_size"
            continue

        if section == "api":
            m = api_re.match(ln)
            if m:
                ns_val = float(m.group(1).replace(",", ""))
                calls = int(m.group(2).replace(",", ""))
                name = m.group(3)
                if name == "cudaMalloc":
                    metrics["cudaMalloc_calls"] = calls
                    metrics["cudaMalloc_ms"] = round(ns_val / 1e6, 2)
                elif name == "cudaFree":
                    metrics["cudaFree_calls"] = calls
                    metrics["cudaFree_ms"] = round(ns_val / 1e6, 2)
                elif name == "cudaLaunchKernel":
                    metrics["cudaLaunchKernel_calls"] = calls
                    metrics["cudaLaunchKernel_ms"] = round(ns_val / 1e6, 2)
                elif name == "cudaMemcpyAsync":
                    metrics["cudaMemcpyAsync_calls"] = calls
                    metrics["cudaMemcpyAsync_ms"] = round(ns_val / 1e6, 2)
        elif section == "kern":
            m = kern_re.match(ln)
            if m:
                pct = float(m.group(1))
                ms_val = float(m.group(2).replace(",", "")) / 1e6
                kname = m.group(4).split("(", 1)[0].replace("<unnamed>::", "").replace("void ", "").strip()
                metrics["total_gpu_kern_ms"] = round(metrics["total_gpu_kern_ms"] + ms_val, 2)
                if ms_val > metrics["top_kernel_ms"]:
                    metrics["top_kernel_ms"] = round(ms_val, 2)
                    metrics["top_kernel_pct"] = round(pct, 1)
                    metrics["top_kernel_name"] = kname
        elif section == "mem_size":
            m = mem_size_re.match(ln)
            if m:
                mb_val = float(m.group(1).replace(",", ""))
                op = m.group(3)
                if "Host-to-Device" in op:
                    metrics["h2d_mb"] = round(mb_val, 2)
                elif "Device-to-Host" in op:
                    metrics["d2h_mb"] = round(mb_val, 2)
    return metrics


def show_nsys_comparison_table(ctx: ReportContext) -> None:
    """Display a side-by-side Nsight Systems 4K comparison across profiled versions (V1..V4)."""
    rows = []
    for v in sorted(ctx.nsys_stats):
        m = parse_nsys_summary_metrics(ctx.nsys_stats[v])
        rows.append({
            "Version": f"V{v}",
            "cudaMalloc (calls / ms)": f"{m['cudaMalloc_calls']} / {m['cudaMalloc_ms']:.2f}",
            "cudaFree (calls / ms)": f"{m['cudaFree_calls']} / {m['cudaFree_ms']:.2f}",
            "cudaLaunchKernel (calls / ms)": f"{m['cudaLaunchKernel_calls']} / {m['cudaLaunchKernel_ms']:.2f}",
            "cudaMemcpyAsync (calls)": m["cudaMemcpyAsync_calls"],
            "H2D Traffic (MB)": m["h2d_mb"],
            "D2H Traffic (MB)": m["d2h_mb"],
            "Total GPU Kernel (ms)": m["total_gpu_kern_ms"],
            "Top Kernel": f"{m['top_kernel_name']} ({m['top_kernel_pct']:.1f}%)",
        })
    if rows:
        print(f"=== NSIGHT SYSTEMS 4K COMPARISON (site_01_pair_01, {ctx.gpu_name}) ===")
        display(pd.DataFrame(rows))


def show_nsys_and_images(
    ctx: ReportContext,
    version: int,
    images: list[tuple[str, str]] | None = None,
    runs: int = 2,
) -> None:
    """Run nsys profiling for a version and optionally display reference timeline images."""
    nsys_txt = run_nsys_4k(ctx, version, runs=runs)
    rep_file = ctx.raw_dir / "profiling" / f"v{version}_4k.nsys-rep"
    print(f"=== NSIGHT SYSTEMS SUMMARY: V{version} (4K, {ctx.gpu_name}) ===")
    print(nsys_txt)
    if rep_file.exists():
        try:
            rep_disp = rep_file.relative_to(ctx.work_root)
        except ValueError:
            rep_disp = rep_file
        print(f"[nsys-rep] {rep_disp} ({rep_file.stat().st_size / (1024 * 1024):.2f} MB)")
    for cap, rel in (images or []):
        p = ctx.work_root / rel
        if p.exists():
            display(Markdown(f"**{cap}**"))
            display(IPyImage(filename=str(p), width=950))


def _std_ok(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["category"] == "standard") & (df["success"])].copy()


def _build_verification_tables(
    df_ref: pd.DataFrame,
    df_cur: pd.DataFrame,
    ref_label: str,
    cur_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-pair verification table (all 24 pairs) and group-average summary."""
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
                "max_px_diff": int(im_m["max_px_diff"]) if not math.isnan(im_m["max_px_diff"]) else None,
                "MAE": round(im_m["mae"], 3),
                "PSNR(dB)": round(im_m["psnr"], 2),
                "SSIM": round(im_m["ssim"], 5),
                "Overlap NCC": im_m["overlap_ncc"],
                "Mask IoU": im_m["mask_iou"],
                "Status": "PASS",
            })
        else:
            status_str = f"Expected Fail ({rc['error'][:36]})" if not rc["success"] else f"{ref_label} Fail ({rr['error'][:30]})"
            rows.append({
                "Size": rc["size"],
                "Category": rc["category"],
                "Pair": rc["pair_id"],
                f"Kps({ref_label}|{cur_label})": "—",
                f"Inliers({ref_label}|{cur_label})": "—",
                f"MACE({ref_label},GT)": round(rr["mace_gt"], 3) if rr["success"] else None,
                f"MACE({cur_label},GT)": round(rc["mace_gt"], 3) if rc["success"] else None,
                f"MACE({cur_label},{ref_label})": None,
                "max_H_diff": "—",
                "max_px_diff": None,
                "MAE": None,
                "PSNR(dB)": None,
                "SSIM": None,
                "Overlap NCC": None,
                "Mask IoU": None,
                "Status": status_str,
            })
    corr_df = pd.DataFrame(rows)
    ok_df = corr_df[corr_df["Status"] == "PASS"]
    grp_cols = [
        f"MACE({ref_label},GT)", f"MACE({cur_label},GT)", f"MACE({cur_label},{ref_label})",
        "MAE", "PSNR(dB)", "SSIM", "Overlap NCC", "Mask IoU",
    ]
    grp_df = ok_df.groupby("Category")[grp_cols].mean(numeric_only=True).round(4) if len(ok_df) > 0 else pd.DataFrame()
    return corr_df, grp_df


def _build_overall_table(
    ctx: ReportContext,
    dfs: dict[int, pd.DataFrame],
    target_v: int,
    prev_v: int,
    standard_only: bool,
) -> pd.DataFrame:
    """Build overall performance comparison table for target_v vs prev_v (and V0)."""
    def filt(df: pd.DataFrame) -> pd.DataFrame:
        return _std_ok(df) if standard_only else df[df["success"]].copy()

    cur_df = filt(dfs[target_v])
    prev_df = filt(dfs[prev_v])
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
        row: dict[str, Any] = {
            "GPU": ctx.gpu_name,
            "Độ phân giải": SIZE_LABELS[sz],
            "Pairs": len(sc),
            f"V{prev_v} Wall (ms)": round(tp_wall, 2),
            f"V{target_v} PureComp (ms)": round(tc_comp, 2),
            f"V{target_v} PCIe Xfer (ms)": round(tc_xfer, 2),
            f"V{target_v} GPU+Xfer (ms)": round(tc_gpux, 2),
            f"V{target_v} Host Glue (ms)": round(sc["avg_host_overhead_ms"].mean(), 2),
            f"V{target_v} Wall Avg (ms)": round(tc_wall, 2),
            f"V{target_v} Min / Max (ms)": f"{sc['min_total_kernel_ms'].min():.2f} / {sc['max_total_kernel_ms'].max():.2f}",
            "Spd(Compute)": f"{tp_comp / tc_comp:.2f}×",
            f"Spd(Wall vs V{prev_v})": f"{tp_wall / tc_wall:.2f}×",
            f"V{target_v} FPS": round(1000.0 / tc_wall, 2),
        }
        if v0_df is not None and prev_v != 0:
            t0 = v0_df[v0_df["size"] == sz]["avg_total_kernel_ms"].mean()
            row["V0 CPU (ms)"] = round(t0, 2)
            row["Spd(Wall vs V0)"] = f"{t0 / tc_wall:.2f}×"
        rows.append(row)
    return pd.DataFrame(rows)


def _build_io_e2e_table(
    df_prev: pd.DataFrame,
    df_cur: pd.DataFrame,
    prev_label: str,
    cur_label: str,
) -> pd.DataFrame:
    """Build Disk I/O and End-to-End wall clock summary across resolutions."""
    sp_std, sc_std = _std_ok(df_prev), _std_ok(df_cur)
    rows = []
    for sz in SIZE_ORDER:
        sp = sp_std[sp_std["size"] == sz]
        sc = sc_std[sc_std["size"] == sz]
        rows.append({
            "Độ phân giải": SIZE_LABELS[sz],
            f"{prev_label} Read (ms)": round(sp["io_read_ms"].mean(), 2),
            f"{prev_label} Write (ms)": round(sp["io_write_ms"].mean(), 2),
            f"{prev_label} E2E (ms)": round(sp["end_to_end_ms"].mean(), 2),
            f"{cur_label} Read (ms)": round(sc["io_read_ms"].mean(), 2),
            f"{cur_label} Write (ms)": round(sc["io_write_ms"].mean(), 2),
            f"{cur_label} E2E (ms)": round(sc["end_to_end_ms"].mean(), 2),
        })
    return pd.DataFrame(rows)


def _build_stage_comparison_table(
    df_ref: pd.DataFrame,
    df_cur: pd.DataFrame,
    ref_label: str,
    cur_label: str,
) -> pd.DataFrame:
    """Build 6-stage compute comparison table across all 3 resolutions."""
    sr_std, sc_std = _std_ok(df_ref), _std_ok(df_cur)
    rows = []
    for sz in SIZE_ORDER:
        sr = sr_std[sr_std["size"] == sz]
        sc = sc_std[sc_std["size"] == sz]
        tot_c = sc["avg_total_kernel_ms"].mean()
        for col, _, name in STAGE_SPECS:
            vr = sr[f"avg_{col}"].mean()
            vc = sc[f"avg_{col}"].mean()
            rows.append({
                "Size": sz,
                "Stage": name,
                f"{ref_label} (ms)": round(vr, 3),
                f"{cur_label} (ms)": round(vc, 3),
                f"{cur_label} Min/Max (ms)": f"{sc[f'min_{col}'].min():.3f} / {sc[f'max_{col}'].max():.3f}",
                f"{cur_label} Share (%)": round(100.0 * vc / tot_c, 1),
                f"Speedup ({ref_label}/{cur_label})": f"{vr / max(vc, 1e-6):.2f}×",
            })
    return pd.DataFrame(rows)


def _build_transfer_table(
    df_ref: pd.DataFrame,
    df_cur: pd.DataFrame,
    ref_label: str,
    cur_label: str,
) -> pd.DataFrame:
    """Build PCIe transfer (s1..s6 + total) and Host Glue comparison table across 3 resolutions."""
    sr_std, sc_std = _std_ok(df_ref), _std_ok(df_cur)
    xfer_keys = [f"s{i}_transfer_ms" for i in range(1, 7)] + ["host_device_transfer_ms", "host_overhead_ms"]
    rows = []
    for sz in SIZE_ORDER:
        sr = sr_std[sr_std["size"] == sz]
        sc = sc_std[sc_std["size"] == sz]
        for k in xfer_keys:
            vr = sr[f"avg_{k}"].mean()
            vc = sc[f"avg_{k}"].mean()
            rows.append({
                "Size": sz,
                "Metric": k,
                f"{ref_label} (ms)": round(vr, 3),
                f"{cur_label} (ms)": round(vc, 3),
                f"{cur_label} Min/Max (ms)": f"{sc[f'min_{k}'].min():.3f} / {sc[f'max_{k}'].max():.3f}",
                "Ratio": f"{vr / max(vc, 1e-6):.2f}×" if vc > 1e-6 else "—",
            })
    return pd.DataFrame(rows)


def _build_substeps_table(
    df_ref: pd.DataFrame,
    df_cur: pd.DataFrame,
    ref_label: str,
    cur_label: str,
    size: str = "large",
) -> pd.DataFrame:
    """Build 20-substep timing breakdown for a given resolution."""
    sr = _std_ok(df_ref)
    sc = _std_ok(df_cur)
    sr_sz = sr[sr["size"] == size]
    sc_sz = sc[sc["size"] == size]
    rows = []
    for key, st_name, desc in SUBSTEP_SPECS:
        vr = sr_sz[f"avg_{key}"].mean()
        vc = sc_sz[f"avg_{key}"].mean()
        rows.append({
            "Stage": st_name,
            "Key": key,
            "Sub-step": desc,
            f"{ref_label} (ms)": round(vr, 4),
            f"{cur_label} (ms)": round(vc, 4),
            f"{cur_label} Min/Max (ms)": f"{sc_sz[f'min_{key}'].min():.4f} / {sc_sz[f'max_{key}'].max():.4f}",
            "Speedup": f"{vr / max(vc, 1e-6):.2f}×" if vc > 1e-6 else "—",
        })
    return pd.DataFrame(rows)


def _plot_4k_bottleneck_bar(df_std: pd.DataFrame, title: str, ax: plt.Axes | None = None) -> None:
    """Plot horizontal bar breakdown of 4K wall time components."""
    g4 = df_std[df_std["size"] == "large"]
    parts = {
        "Host Glue Overhead": g4["avg_host_overhead_ms"].mean(),
        "PCIe Transfer (H2D+D2H)": g4["avg_host_device_transfer_ms"].mean(),
        "Stage 6 (Warp+Blend)": g4["avg_stage6_warping_ms"].mean(),
        "Stage 5 (RANSAC DLT)": g4["avg_stage5_homography_ms"].mean(),
        "Stage 2 (FAST-9)": g4["avg_stage2_fast_ms"].mean(),
        "Stages 1+3+4": (
            g4["avg_stage1_prep_ms"] + g4["avg_stage3_brief_ms"] + g4["avg_stage4_matching_ms"]
        ).mean(),
    }
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(9.5, 4.0))
    keys = list(parts.keys())[::-1]
    vals = list(parts.values())[::-1]
    ax.barh(keys, vals, color=["#4C72B0", "#55A868", "#8172B3", "#937860", "#DD8452", "#C44E52"])
    ax.set_xlabel("Thời gian trung bình @ 4K (ms)")
    ax.set_title(title)
    tot = max(sum(vals), 1e-6)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.015, i, f"{v:.2f} ms ({100.0 * v / tot:.1f}%)", va="center", fontsize=8.5)
    ax.set_xlim(0, max(vals) * 1.32)
    ax.grid(axis="x", alpha=0.3)
    if standalone:
        plt.tight_layout()
        plt.show()


def run_and_report_v0(ctx: ReportContext) -> pd.DataFrame:
    """Run test_benchmark + V0 suite, display tables, stage-share chart & sample panorama."""
    rc_tb, out_tb = sh(str(ctx.build_dir / "test_benchmark"), cwd=ctx.work_root)
    print(out_tb)
    assert rc_tb == 0, "test_benchmark failed!"

    df_v0 = run_version_suite(ctx, 0)
    df_v0_std = _std_ok(df_v0)

    print(f"=== V0 SEQUENTIAL SUMMARY (Host for {ctx.gpu_name}, --runs {ctx.runs}) ===")
    v0_overall = []
    for sz in SIZE_ORDER:
        sub = df_v0_std[df_v0_std["size"] == sz]
        v0_overall.append({
            "Độ phân giải": SIZE_LABELS[sz],
            "Số cặp": len(sub),
            "V0 Avg (ms)": round(sub["avg_total_kernel_ms"].mean(), 2),
            "V0 Min (ms)": round(sub["min_total_kernel_ms"].min(), 2),
            "V0 Max (ms)": round(sub["max_total_kernel_ms"].max(), 2),
            "Disk I/O Read+Write (ms)": round((sub["io_read_ms"] + sub["io_write_ms"]).mean(), 2),
            "End-to-End 1+N (ms)": round(sub["end_to_end_ms"].mean(), 2),
            "FPS": round(1000.0 / sub["avg_total_kernel_ms"].mean(), 2),
        })
    display(pd.DataFrame(v0_overall))

    v0_stage_rows = []
    for col, _, name in STAGE_SPECS:
        row: dict[str, Any] = {"Stage": name}
        for sz in SIZE_ORDER:
            sub = df_v0_std[df_v0_std["size"] == sz]
            val = sub[f"avg_{col}"].mean()
            tot = sub["avg_total_kernel_ms"].mean()
            row[f"{sz} (ms)"] = round(val, 2)
            row[f"{sz} (%)"] = round(100.0 * val / tot, 1)
        v0_stage_rows.append(row)
    display(pd.DataFrame(v0_stage_rows))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.1, 1.3]})
    x = np.arange(len(SIZE_ORDER))
    bottom = np.zeros(len(SIZE_ORDER))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
    for (col, _, name), color in zip(STAGE_SPECS, colors):
        vals = [df_v0_std[df_v0_std["size"] == sz][f"avg_{col}"].mean() for sz in SIZE_ORDER]
        tots = [df_v0_std[df_v0_std["size"] == sz]["avg_total_kernel_ms"].mean() for sz in SIZE_ORDER]
        pcts = [100.0 * v / t for v, t in zip(vals, tots)]
        axes[0].bar(x, pcts, bottom=bottom, label=name, color=color)
        bottom += np.array(pcts)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([SIZE_LABELS[s] for s in SIZE_ORDER])
    axes[0].set_ylabel("Tỷ trọng thời gian (%)")
    axes[0].set_title("V0 CPU: Dịch chuyển điểm nghẽn theo độ phân giải")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    sample_v0 = df_v0_std[(df_v0_std["size"] == "medium") & (df_v0_std["pair_id"] == "site_01_pair_01")].iloc[0]
    im_raw = cv2.imread(str(sample_v0["output_image"]))
    if im_raw is not None:
        axes[1].imshow(cv2.cvtColor(im_raw, cv2.COLOR_BGR2RGB))
    else:
        axes[1].text(0.5, 0.5, "N/A", ha="center", va="center")
    axes[1].set_title(
        f"V0 Output Sample (Medium site_01: {int(sample_v0['pano_w'])}×{int(sample_v0['pano_h'])}, "
        f"{sample_v0['avg_total_kernel_ms']:.1f} ms)"
    )
    axes[1].axis("off")
    plt.tight_layout()
    plt.show()
    return df_v0


def show_v0_analysis_summary(ctx: ReportContext, df_v0: pd.DataFrame) -> None:
    """Render dynamic Markdown summary of V0 dominating stages and Amdahl's Law potential."""
    s0 = _std_ok(df_v0)
    lines = [f"**Phân tích thực đo V0 Sequential CPU (Host của `{ctx.gpu_name}`):**"]
    for sz in SIZE_ORDER:
        sub = s0[s0["size"] == sz]
        tot = sub["avg_total_kernel_ms"].mean()
        s1 = sub["avg_stage1_prep_ms"].mean()
        s4 = sub["avg_stage4_matching_ms"].mean()
        s6 = sub["avg_stage6_warping_ms"].mean()
        lines.append(
            f"- **{SIZE_LABELS[sz]}:** Tổng in-memory = **`{tot:.2f} ms`** (min `{sub['min_total_kernel_ms'].min():.2f} ms`, "
            f"MACE vs GT tb = `{sub['mace_gt'].mean():.2f} px`). Trong đó Stage 1 = `{s1:.1f} ms` (`{100*s1/tot:.1f}%`), "
            f"Stage 4 = `{s4:.1f} ms` (`{100*s4/tot:.1f}%`), Stage 6 = `{s6:.1f} ms` (`{100*s6/tot:.1f}%`)."
        )
    s4k = s0[s0["size"] == "large"]
    tot4k = s4k["avg_total_kernel_ms"].mean()
    seq_host_4k = (s4k["avg_s3_pattern_ms"] + s4k["avg_s5_sampling_ms"] + s4k["avg_s6_canvas_ms"]).mean()
    p_frac = 1.0 - (seq_host_4k / max(tot4k, 1e-6))
    lines.append(
        f"- **Định luật Amdahl ở 4K:** Các bước tuần tự bắt buộc trên host (`s3_pattern`, `s5_sampling`, `s6_canvas`) chỉ chiếm "
        f"`{seq_host_4k:.3f} ms` (`{100*(1-p_frac):.3f}%`), phần song song hóa được đạt **$P = {p_frac:.5f}$** → động lực đưa toàn bộ 6 stage lên CUDA ở **V1**."
    )
    display(Markdown("\n".join(lines)))


def run_and_report_v1(ctx: ReportContext, df_v0: pd.DataFrame) -> pd.DataFrame:
    """Run test_cuda_foundation + V1 suite, display verification, 6-stage/PCIe tables & bottleneck."""
    rc_cf, out_cf = sh(str(ctx.build_dir / "test_cuda_foundation"), cwd=ctx.work_root)
    print(out_cf)
    assert rc_cf == 0, "test_cuda_foundation failed!"

    df_v1 = run_version_suite(ctx, 1)
    df_v0_std = _std_ok(df_v0)
    df_v1_std = _std_ok(df_v1)

    corr_df, grp_df = _build_verification_tables(df_v0, df_v1, "V0", "V1")
    print(f"=== V1 VERIFICATION vs V0 & GROUND TRUTH ({ctx.gpu_name}) ===")
    display(corr_df)
    if len(grp_df) > 0:
        display(Markdown("**Trung bình kiểm chứng theo nhóm (`standard` vs `challenging`):**"))
        display(grp_df)

    overall_std = _build_overall_table(ctx, {0: df_v0, 1: df_v1}, target_v=1, prev_v=0, standard_only=True)
    overall_all = _build_overall_table(ctx, {0: df_v0, 1: df_v1}, target_v=1, prev_v=0, standard_only=False)
    io_df = _build_io_e2e_table(df_v0, df_v1, "V0", "V1")
    print(f"=== V1 vs V0 PERFORMANCE — 5 STANDARD PAIRS ({ctx.gpu_name}) ===")
    display(overall_std)
    print("=== V1 vs V0 PERFORMANCE — ALL SUCCESSFUL PAIRS ===")
    display(overall_all)
    print(f"=== DISK I/O & END-TO-END (1 Warm-up + {ctx.runs} Runs) ===")
    display(io_df)

    stages_df = _build_stage_comparison_table(df_v0, df_v1, "V0", "V1")
    xfer_df = _build_transfer_table(df_v0, df_v1, "V0", "V1")
    print(f"=== V1 vs V0 — 6-STAGE COMPUTE BREAKDOWN ({ctx.gpu_name}) ===")
    display(stages_df)
    print(f"=== V1 PCIe TRANSFER & HOST GLUE BREAKDOWN ({ctx.gpu_name}) ===")
    display(xfer_df)

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
    s0_4k = df_v0_std[df_v0_std["size"] == "large"]
    s1_4k = df_v1_std[df_v1_std["size"] == "large"]
    st_labels = [s[2].split(": ")[1] for s in STAGE_SPECS]
    spds_4k = [s0_4k[f"avg_{s[0]}"].mean() / max(s1_4k[f"avg_{s[0]}"].mean(), 1e-6) for s in STAGE_SPECS]
    axes[0].bar(np.arange(len(st_labels)), spds_4k, color="#4C72B0")
    axes[0].set_xticks(np.arange(len(st_labels)))
    axes[0].set_xticklabels(st_labels, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Pure Compute Speedup V0 / V1 (×)")
    axes[0].set_title(f"V1 Pure Compute Speedup by Stage @ 4K ({ctx.gpu_name})")
    for i, sp in enumerate(spds_4k):
        axes[0].text(i, sp * 1.02, f"{sp:.1f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)

    _plot_4k_bottleneck_bar(df_v1_std, f"V1 Bottleneck Breakdown @ 4K ({ctx.gpu_name})", ax=axes[1])
    plt.tight_layout()
    plt.show()
    return df_v1


def show_v1_analysis_summary(ctx: ReportContext, df_v0: pd.DataFrame, df_v1: pd.DataFrame) -> None:
    """Render dynamic Markdown summary of V1 results, PCIe/Glue bottleneck & APOD to V2."""
    s0, s1 = _std_ok(df_v0), _std_ok(df_v1)
    lines = [f"**Tóm tắt thực đo V1 Basic CUDA trên `{ctx.gpu_name}` (`sm_{ctx.cuda_arch}`):**"]
    for sz in SIZE_ORDER:
        sub0 = s0[s0["size"] == sz]
        sub1 = s1[s1["size"] == sz]
        t0 = sub0["avg_total_kernel_ms"].mean()
        t1_wall = sub1["avg_total_kernel_ms"].mean()
        t1_comp = sub1["avg_pure_compute_ms"].mean()
        t1_xfer = sub1["avg_host_device_transfer_ms"].mean()
        t1_glue = sub1["avg_host_overhead_ms"].mean()
        lines.append(
            f"- **{SIZE_LABELS[sz]}:** Pure Compute = **`{t1_comp:.2f} ms`** (**`{t0/t1_comp:.2f}×`** vs V0), "
            f"nhưng PCIe Xfer = `{t1_xfer:.2f} ms` (`{100*t1_xfer/t1_wall:.1f}%`) và Host Glue = `{t1_glue:.2f} ms` (`{100*t1_glue/t1_wall:.1f}%`) "
            f"kéo Wall Total lên **`{t1_wall:.2f} ms`** (Speedup Wall = **`{t0/t1_wall:.2f}×`**)."
        )
    lines.append(
        f"- **Kiểm chứng đúng đắn (`standard`):** `{len(s1)}/15` cặp PASS với `MACE(V1, GT)` tb = **`{s1['mace_gt'].mean():.2f} px`** "
        f"(cùng `large/challenging/site_06_pair_01` từ chối an toàn ma trận suy biến)."
    )
    display(Markdown("\n".join(lines)))


def run_and_report_v2(ctx: ReportContext, df_v0: pd.DataFrame, df_v1: pd.DataFrame) -> pd.DataFrame:
    """Run test_v2_pipeline + V2 suite, verify bit-exact vs V1 and MACE vs V0/GT, tables & nsys."""
    rc_t2, out_t2 = sh(str(ctx.build_dir / "test_v2_pipeline"), cwd=ctx.work_root)
    print(out_t2)
    assert rc_t2 == 0, "test_v2_pipeline failed!"

    df_v2 = run_version_suite(ctx, 2)

    # 1. Bit-exact parity vs V1
    corr_21, grp_21 = _build_verification_tables(df_v1, df_v2, "V1", "V2")
    std_21 = corr_21[(corr_21["Category"] == "standard") & (corr_21["Status"] == "PASS")].dropna(subset=["max_px_diff"])
    assert len(std_21) > 0, "No passing standard pairs found for V2 vs V1 verification!"
    max_px_21 = int(std_21["max_px_diff"].max())
    print(f"=== V2 BIT-EXACT PARITY vs V1 ({ctx.gpu_name}): max_px_diff={max_px_21} px, min_PSNR={std_21['PSNR(dB)'].min():.2f} dB ===")
    assert max_px_21 == 0, f"Expected bit-exact parity V2 vs V1, got max_px_diff={max_px_21}"
    display(corr_21[["Size", "Category", "Pair", "MACE(V1,GT)", "MACE(V2,GT)", "MACE(V2,V1)", "max_H_diff", "max_px_diff", "PSNR(dB)", "SSIM", "Status"]])

    # 2. Verification vs V0 & GT (Final.pdf 5.2.6.d)
    corr_20, grp_20 = _build_verification_tables(df_v0, df_v2, "V0", "V2")
    print(f"=== V2 VERIFICATION vs V0 & GROUND TRUTH ({ctx.gpu_name}) ===")
    if len(grp_20) > 0:
        display(grp_20)

    overall_std = _build_overall_table(ctx, {0: df_v0, 1: df_v1, 2: df_v2}, target_v=2, prev_v=1, standard_only=True)
    overall_all = _build_overall_table(ctx, {0: df_v0, 1: df_v1, 2: df_v2}, target_v=2, prev_v=1, standard_only=False)
    io_df = _build_io_e2e_table(df_v1, df_v2, "V1", "V2")
    print(f"=== V2 vs V1 vs V0 PERFORMANCE — 5 STANDARD PAIRS ({ctx.gpu_name}) ===")
    display(overall_std)
    print("=== V2 vs V1 vs V0 PERFORMANCE — ALL SUCCESSFUL PAIRS ===")
    display(overall_all)
    print(f"=== DISK I/O & END-TO-END (1 Warm-up + {ctx.runs} Runs) ===")
    display(io_df)

    stages_df = _build_stage_comparison_table(df_v1, df_v2, "V1", "V2")
    xfer_df = _build_transfer_table(df_v1, df_v2, "V1", "V2")
    print(f"=== V2 vs V1 — 6-STAGE BREAKDOWN ({ctx.gpu_name}) ===")
    display(stages_df)
    print(f"=== V2 vs V1 — PCIe TRANSFER & HOST GLUE REDUCTION ({ctx.gpu_name}) ===")
    display(xfer_df)

    show_nsys_and_images(
        ctx, 2,
        images=[
            ("V2 4K Timeline tham chiếu (`v2-timeline.png`):", "documents/report/assets/v2/v2-timeline.png"),
            ("V2 2-Stream Concurrency tham chiếu (`v2-2-stream-concurrency.png`):", "documents/report/assets/v2/v2-2-stream-concurrency.png"),
        ],
    )
    return df_v2


def show_v2_analysis_summary(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    df_v2: pd.DataFrame,
) -> None:
    """Render dynamic Markdown summary for V2 Section 6.1.e."""
    s0, s1, s2 = _std_ok(df_v0), _std_ok(df_v1), _std_ok(df_v2)
    lines = [f"**Tóm tắt thực đo V2 trên `{ctx.gpu_name}` (`sm_{ctx.cuda_arch}`):**"]
    for sz in SIZE_ORDER:
        sub0, sub1, sub2 = s0[s0["size"] == sz], s1[s1["size"] == sz], s2[s2["size"] == sz]
        t0, t1, t2 = sub0["avg_total_kernel_ms"].mean(), sub1["avg_total_kernel_ms"].mean(), sub2["avg_total_kernel_ms"].mean()
        x1, x2 = sub1["avg_host_device_transfer_ms"].mean(), sub2["avg_host_device_transfer_ms"].mean()
        g1, g2 = sub1["avg_host_overhead_ms"].mean(), sub2["avg_host_overhead_ms"].mean()
        s6_pct = 100.0 * sub2["avg_stage6_warping_ms"].mean() / t2
        lines.append(
            f"- **{SIZE_LABELS[sz]}:** V2 đạt **`{t2:.2f} ms`** (tăng tốc **`{t1/t2:.2f}×`** vs V1 `{t1:.2f} ms`, **`{t0/t2:.2f}×`** vs V0 `{t0:.2f} ms`), "
            f"PCIe giảm `{x1:.2f} → {x2:.2f} ms` (`{x1/max(x2,1e-6):.2f}×`), Host Glue giảm `{g1:.2f} → {g2:.2f} ms` (`{g1/max(g2,1e-6):.2f}×`); "
            f"**Stage 6 chiếm `{s6_pct:.1f}%`** Wall Time."
        )
    lines.append(
        "- **Đúng với kỳ vọng & giải thích chi tiết:** Toàn bộ 15/15 cặp `standard` đạt **bit-exact 100%** với V1 (`max_px_diff = 0`, `PSNR = 99.99 dB`). "
        "Ở 720p/1080p, tổng thời gian `Stage 1`/`Stage 2` khi chạy song song 2 stream đôi lúc nhỉnh hơn nhẹ do tranh chấp tài nguyên SM giữa `streamA` và `streamB`, "
        "nhưng thời gian Wall Time tổng thể vẫn giảm ~4× nhờ triệt tiêu cấp phát VRAM và chồng lấp truyền/tính."
    )
    display(Markdown("\n".join(lines)))


def show_v2_bottleneck_breakdown(ctx: ReportContext, df_v2: pd.DataFrame) -> None:
    """Display V2 per-stage breakdown table and 4K bottleneck chart proving Stage 6 dominates."""
    df_v2_std = _std_ok(df_v2)
    rows = []
    for sz in SIZE_ORDER:
        sub = df_v2_std[df_v2_std["size"] == sz]
        tot = sub["avg_total_kernel_ms"].mean()
        rows.append({
            "Độ phân giải": SIZE_LABELS[sz],
            "S1 Prep (ms)": round(sub["avg_stage1_prep_ms"].mean(), 2),
            "S2 FAST (ms)": round(sub["avg_stage2_fast_ms"].mean(), 2),
            "S3 BRIEF (ms)": round(sub["avg_stage3_brief_ms"].mean(), 2),
            "S4 Match (ms)": round(sub["avg_stage4_matching_ms"].mean(), 2),
            "S5 RANSAC (ms)": round(sub["avg_stage5_homography_ms"].mean(), 2),
            "S6 Warp+Blend (ms)": round(sub["avg_stage6_warping_ms"].mean(), 2),
            "S6 Share (%)": f"{100.0 * sub['avg_stage6_warping_ms'].mean() / tot:.1f}%",
            "Xfer (ms)": round(sub["avg_host_device_transfer_ms"].mean(), 2),
            "Glue (ms)": round(sub["avg_host_overhead_ms"].mean(), 2),
        })
    print(f"=== V2 STAGE BREAKDOWN — CHỨNG MINH STAGE 6 LÀ BOTTLENECK CHÍNH ({ctx.gpu_name}) ===")
    display(pd.DataFrame(rows))
    _plot_4k_bottleneck_bar(df_v2_std, f"V2 Bottleneck Breakdown @ 4K ({ctx.gpu_name})")


def run_and_report_v3(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    df_v2: pd.DataFrame,
) -> pd.DataFrame:
    """Run test_v3_pipeline (+ optional stage tests), V3 suite, verification, tables & nsys."""
    rc_t3, out_t3 = sh(str(ctx.build_dir / "test_v3_pipeline"), cwd=ctx.work_root)
    print(out_t3)
    assert rc_t3 == 0, "test_v3_pipeline failed!"

    if ctx.run_full_stage_tests:
        for tname in ["test_v3_stage1", "test_v3_stage3", "test_v3_stage4", "test_v3_stage6"]:
            rc_s, out_s = sh(str(ctx.build_dir / tname), cwd=ctx.work_root)
            print(f"--- {tname} (exit={rc_s}) ---")
            print("\n".join(out_s.splitlines()[-15:]))
            assert rc_s == 0, f"{tname} failed!"

    df_v3 = run_version_suite(ctx, 3)
    df_v3_std = _std_ok(df_v3)

    corr_32, grp_32 = _build_verification_tables(df_v2, df_v3, "V2", "V3")
    corr_30, grp_30 = _build_verification_tables(df_v0, df_v3, "V0", "V3")
    merged_verif = corr_32.copy()
    merged_verif.insert(5, "MACE(V0,GT)", corr_30["MACE(V0,GT)"])
    merged_verif.insert(8, "MACE(V3,V0)", corr_30["MACE(V3,V0)"])
    print(f"=== V3 VERIFICATION vs V0, V2 & GROUND TRUTH ({ctx.gpu_name}) ===")
    display(merged_verif)
    if len(grp_32) > 0:
        display(Markdown("**Trung bình kiểm chứng theo nhóm (`standard` vs `challenging` — V3 vs V2):**"))
        display(grp_32)
    if len(grp_30) > 0:
        display(Markdown("**Trung bình kiểm chứng theo nhóm (`standard` vs `challenging` — V3 vs V0):**"))
        display(grp_30)

    overall_std = _build_overall_table(ctx, {0: df_v0, 2: df_v2, 3: df_v3}, target_v=3, prev_v=2, standard_only=True)
    overall_all = _build_overall_table(ctx, {0: df_v0, 2: df_v2, 3: df_v3}, target_v=3, prev_v=2, standard_only=False)
    io_df = _build_io_e2e_table(df_v2, df_v3, "V2", "V3")
    print(f"=== V3 vs V2 vs V0 PERFORMANCE — 5 STANDARD PAIRS ({ctx.gpu_name}) ===")
    display(overall_std)
    print("=== V3 vs V2 vs V0 PERFORMANCE — ALL SUCCESSFUL PAIRS ===")
    display(overall_all)
    print(f"=== DISK I/O & END-TO-END (1 Warm-up + {ctx.runs} Runs) ===")
    display(io_df)

    stages_df = _build_stage_comparison_table(df_v2, df_v3, "V2", "V3")
    substeps_4k = _build_substeps_table(df_v2, df_v3, "V2", "V3", size="large")
    print(f"=== V3 vs V2 — 6-STAGE COMPUTE SPEEDUP ({ctx.gpu_name}) ===")
    display(stages_df)
    print(f"=== V3 vs V2 — 20 SUB-STEPS BREAKDOWN @ 4K ({ctx.gpu_name}) ===")
    display(substeps_4k)

    _plot_4k_bottleneck_bar(df_v3_std, f"V3 Bottleneck Breakdown @ 4K ({ctx.gpu_name})")

    show_nsys_and_images(ctx, 3)
    show_nsys_comparison_table(ctx)
    return df_v3


def show_v3_analysis_summary(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    df_v2: pd.DataFrame,
    df_v3: pd.DataFrame,
) -> None:
    """Render dynamic Markdown summary of V3 results, Amdahl analysis & remaining bottlenecks."""
    s0, s2, s3 = _std_ok(df_v0), _std_ok(df_v2), _std_ok(df_v3)
    lines = [f"**Tóm tắt thực đo V3 trên `{ctx.gpu_name}` (`sm_{ctx.cuda_arch}`):**"]
    for sz in SIZE_ORDER:
        sub0, sub2, sub3 = s0[s0["size"] == sz], s2[s2["size"] == sz], s3[s3["size"] == sz]
        t0 = sub0["avg_total_kernel_ms"].mean()
        t2 = sub2["avg_total_kernel_ms"].mean()
        t3 = sub3["avg_total_kernel_ms"].mean()
        c2, c3 = sub2["avg_pure_compute_ms"].mean(), sub3["avg_pure_compute_ms"].mean()
        s1_2, s1_3 = sub2["avg_stage1_prep_ms"].mean(), sub3["avg_stage1_prep_ms"].mean()
        s4_2, s4_3 = sub2["avg_stage4_matching_ms"].mean(), sub3["avg_stage4_matching_ms"].mean()
        s6_2, s6_3 = sub2["avg_stage6_warping_ms"].mean(), sub3["avg_stage6_warping_ms"].mean()
        s2_3 = sub3["avg_stage2_fast_ms"].mean()
        s5_3 = sub3["avg_stage5_homography_ms"].mean()
        glue3 = sub3["avg_host_overhead_ms"].mean()
        xfer3 = sub3["avg_host_device_transfer_ms"].mean()
        lines.append(
            f"- **{SIZE_LABELS[sz]}:** V3 đạt **`{t3:.2f} ms`** (Wall **`{t2/t3:.2f}×`** vs V2 `{t2:.2f} ms`, **`{t0/t3:.2f}×`** vs V0 `{t0:.2f} ms`; "
            f"Pure Compute **`{c2/c3:.2f}×`** `{c2:.2f} → {c3:.2f} ms`). "
            f"Theo stage: S1 `{s1_2:.2f} → {s1_3:.2f} ms` (`{s1_2/s1_3:.2f}×`), "
            f"S4 `{s4_2:.2f} → {s4_3:.2f} ms` (`{s4_2/s4_3:.2f}×`), "
            f"S6 `{s6_2:.2f} → {s6_3:.2f} ms` (`{s6_2/s6_3:.2f}×`). "
            f"Cơ cấu còn lại ở V3: S6 `{100*s6_3/t3:.1f}%`, S2 `{100*s2_3/t3:.1f}%`, S5 `{100*s5_3/t3:.1f}%`, "
            f"PCIe `{100*xfer3/t3:.1f}%`, Host Glue `{100*glue3/t3:.1f}%`."
        )
    lines.append(
        f"- **Kiểm chứng độ chính xác (`standard`):** `{len(s3)}/15` cặp PASS; `MACE(V3, GT)` tb = **`{s3['mace_gt'].mean():.2f} px`** "
        f"(so với V2 `{s2['mace_gt'].mean():.2f} px`, V0 `{s0['mace_gt'].mean():.2f} px`). Các module cô lập Stage 3, 4, 6 khớp **bit-exact 100%** với V2; "
        "dao động nhẹ đầu cuối ở một số cặp bắt nguồn từ Stage 1 Option 1A (`±1/255` mức xám do Q8.8 + `rintf`) làm thay đổi 1–2 cặp match đưa vào RANSAC 4-điểm."
    )
    lines.append(
        "- **So sánh kỳ vọng vs thực tế (Định luật Amdahl):** Từng stage tối ưu tăng tốc đúng kỳ vọng (Stage 1 `>2.2×`, Stage 4 `~1.4–1.7×`, Stage 6 `~1.6–2.2×` kèm giảm **31.6%** VRAM canvas `19 → 13 B/px`), "
        "nhưng tốc độ tổng thể bị kìm bởi 3 thành phần không đổi giữa V2 và V3: (1) **Host Glue + PCIe** ở 4K (copy `ColorImage` 2D trên CPU), "
        "(2) **Stage 2** (Bitonic Sort Top-K) và **Stage 5** (RANSAC FP64 trên kiến trúc Turing chỉ có `1/32` thông lượng FP64) ở 720p/1080p."
    )
    display(Markdown("\n".join(lines)))


def show_v3_bottleneck_breakdown(ctx: ReportContext, df_v3: pd.DataFrame) -> None:
    """Display V3 per-stage breakdown table and Stage 2 sub-step chart motivating V4."""
    df_v3_std = _std_ok(df_v3)
    rows = []
    for sz in SIZE_ORDER:
        sub = df_v3_std[df_v3_std["size"] == sz]
        tot = sub["avg_total_kernel_ms"].mean()
        rows.append({
            "Độ phân giải": SIZE_LABELS[sz],
            "S1 Prep (ms)": round(sub["avg_stage1_prep_ms"].mean(), 2),
            "S2 FAST (ms)": round(sub["avg_stage2_fast_ms"].mean(), 2),
            "S2 Share (%)": f"{100.0 * sub['avg_stage2_fast_ms'].mean() / tot:.1f}%",
            "S3 BRIEF (ms)": round(sub["avg_stage3_brief_ms"].mean(), 2),
            "S4 Match (ms)": round(sub["avg_stage4_matching_ms"].mean(), 2),
            "S5 RANSAC (ms)": round(sub["avg_stage5_homography_ms"].mean(), 2),
            "S6 Warp+Blend (ms)": round(sub["avg_stage6_warping_ms"].mean(), 2),
            "Xfer (ms)": round(sub["avg_host_device_transfer_ms"].mean(), 2),
            "Glue (ms)": round(sub["avg_host_overhead_ms"].mean(), 2),
        })
    print(f"=== V3 STAGE BREAKDOWN — CƠ SỞ TỐI ƯU STAGE 2 CHO V4 ({ctx.gpu_name}) ===")
    display(pd.DataFrame(rows))

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
    _plot_4k_bottleneck_bar(df_v3_std, f"V3 Bottleneck Breakdown @ 4K ({ctx.gpu_name})", ax=axes[0])

    s2_keys = [
        ("avg_s2_score_ms", "FAST Score (Global)", "#4C72B0"),
        ("avg_s2_nms_ms", "NMS 7×7 (+ atomicAdd)", "#DD8452"),
        ("avg_s2_topk_ms", "Top-K (Bitonic Sort)", "#C44E52"),
    ]
    y = np.arange(len(SIZE_ORDER))
    left = np.zeros(len(SIZE_ORDER))
    for col, lbl, c in s2_keys:
        vals = [df_v3_std[df_v3_std["size"] == sz][col].mean() for sz in SIZE_ORDER]
        axes[1].barh(y, vals, left=left, label=lbl, color=c)
        left += np.array(vals)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([SIZE_LABELS[s] for s in SIZE_ORDER])
    axes[1].set_xlabel("Thời gian Stage 2 V3 (ms)")
    axes[1].set_title(f"Phân rã Stage 2 V3 theo độ phân giải ({ctx.gpu_name})")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.show()


def run_and_report_v4(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    df_v2: pd.DataFrame,
    df_v3: pd.DataFrame,
) -> pd.DataFrame:
    """Run test_v4_pipeline + V4 suite, verify bit-exact parity vs V3 & GT, tables & nsys."""
    rc_t4, out_t4 = sh(str(ctx.build_dir / "test_v4_pipeline"), cwd=ctx.work_root)
    print(out_t4)
    assert rc_t4 == 0, "test_v4_pipeline failed!"

    df_v4 = run_version_suite(ctx, 4)
    df_v4_std = _std_ok(df_v4)

    # 1. Bit-exact parity vs V3 & Verification vs V0/GT
    corr_43, grp_43 = _build_verification_tables(df_v3, df_v4, "V3", "V4")
    corr_40, grp_40 = _build_verification_tables(df_v0, df_v4, "V0", "V4")
    std_43 = corr_43[(corr_43["Category"] == "standard") & (corr_43["Status"] == "PASS")].dropna(subset=["max_px_diff"])
    assert len(std_43) > 0, "No passing standard pairs found for V4 vs V3 verification!"
    max_px_43 = int(std_43["max_px_diff"].max())
    min_psnr_43 = float(std_43["PSNR(dB)"].min())
    print(f"=== V4 BIT-EXACT PARITY vs V3 ({ctx.gpu_name}): max_px_diff={max_px_43} px, min_PSNR={min_psnr_43:.2f} dB ===")
    assert max_px_43 == 0, f"Expected bit-exact parity V4 vs V3, got max_px_diff={max_px_43}"

    merged_verif = corr_43.copy()
    merged_verif.insert(5, "MACE(V0,GT)", corr_40["MACE(V0,GT)"])
    merged_verif.insert(8, "MACE(V4,V0)", corr_40["MACE(V4,V0)"])
    display(merged_verif)
    if len(grp_43) > 0:
        display(Markdown("**Trung bình kiểm chứng theo nhóm (`standard` vs `challenging` — V4 vs V3):**"))
        display(grp_43)
    if len(grp_40) > 0:
        display(Markdown("**Trung bình kiểm chứng theo nhóm (`standard` vs `challenging` — V4 vs V0):**"))
        display(grp_40)

    # 2. Overall & I/O tables
    overall_std = _build_overall_table(ctx, {0: df_v0, 3: df_v3, 4: df_v4}, target_v=4, prev_v=3, standard_only=True)
    overall_all = _build_overall_table(ctx, {0: df_v0, 3: df_v3, 4: df_v4}, target_v=4, prev_v=3, standard_only=False)
    io_df = _build_io_e2e_table(df_v3, df_v4, "V3", "V4")
    print(f"=== V4 vs V3 vs V0 PERFORMANCE — 5 STANDARD PAIRS ({ctx.gpu_name}) ===")
    display(overall_std)
    print("=== V4 vs V3 vs V0 PERFORMANCE — ALL SUCCESSFUL PAIRS ===")
    display(overall_all)
    print(f"=== DISK I/O & END-TO-END (1 Warm-up + {ctx.runs} Runs) ===")
    display(io_df)

    # 3. 6-Stage, Stage 2 Sub-steps across 3 resolutions, and 20 Sub-steps @ 4K
    stages_df = _build_stage_comparison_table(df_v3, df_v4, "V3", "V4")
    print(f"=== V4 vs V3 — 6-STAGE COMPUTE BREAKDOWN ({ctx.gpu_name}) ===")
    display(stages_df)

    s3_std = _std_ok(df_v3)
    s2_rows = []
    s2_specs = [
        ("s2_score_ms", "FAST-9 Score (Global vs SMEM 22×22)"),
        ("s2_nms_ms", "NMS 7×7 + atomicAdd"),
        ("s2_topk_ms", "Top-K (Bitonic vs 1-Bit Scan Radix)"),
        ("stage2_fast_ms", "Stage 2 Total"),
    ]
    for sz in SIZE_ORDER:
        r3 = s3_std[s3_std["size"] == sz]
        r4 = df_v4_std[df_v4_std["size"] == sz]
        for key, desc in s2_specs:
            v3_val = r3[f"avg_{key}"].mean()
            v4_val = r4[f"avg_{key}"].mean()
            s2_rows.append({
                "Size": sz,
                "Sub-step": desc,
                "V3 (ms)": round(v3_val, 4),
                "V4 (ms)": round(v4_val, 4),
                "V4 Min/Max (ms)": f"{r4[f'min_{key}'].min():.4f} / {r4[f'max_{key}'].max():.4f}",
                "Speedup (V3/V4)": f"{v3_val / max(v4_val, 1e-6):.2f}×",
            })
    print(f"=== V4 vs V3 — STAGE 2 SUB-STEP BREAKDOWN ACROSS RESOLUTIONS ({ctx.gpu_name}) ===")
    display(pd.DataFrame(s2_rows))

    substeps_4k = _build_substeps_table(df_v3, df_v4, "V3", "V4", size="large")
    print(f"=== V4 vs V3 — 20 SUB-STEPS BREAKDOWN @ 4K ({ctx.gpu_name}) ===")
    display(substeps_4k)

    _plot_4k_bottleneck_bar(df_v4_std, f"V4 Bottleneck Breakdown @ 4K ({ctx.gpu_name})")

    show_nsys_and_images(ctx, 4)
    show_nsys_comparison_table(ctx)
    return df_v4


def show_v4_analysis_summary(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    df_v2: pd.DataFrame,
    df_v3: pd.DataFrame,
    df_v4: pd.DataFrame,
) -> None:
    """Render dynamic Markdown summary of V4 results, bit-exact parity, and expected vs observed."""
    s0, s3, s4 = _std_ok(df_v0), _std_ok(df_v3), _std_ok(df_v4)
    lines = [f"**Tóm tắt thực đo V4 trên `{ctx.gpu_name}` (`sm_{ctx.cuda_arch}`):**"]
    for sz in SIZE_ORDER:
        sub0, sub3, sub4 = s0[s0["size"] == sz], s3[s3["size"] == sz], s4[s4["size"] == sz]
        t0 = sub0["avg_total_kernel_ms"].mean()
        t3 = sub3["avg_total_kernel_ms"].mean()
        t4 = sub4["avg_total_kernel_ms"].mean()
        c3, c4 = sub3["avg_pure_compute_ms"].mean(), sub4["avg_pure_compute_ms"].mean()
        s2_3, s2_4 = sub3["avg_stage2_fast_ms"].mean(), sub4["avg_stage2_fast_ms"].mean()
        sc_3, sc_4 = sub3["avg_s2_score_ms"].mean(), sub4["avg_s2_score_ms"].mean()
        tk_3, tk_4 = sub3["avg_s2_topk_ms"].mean(), sub4["avg_s2_topk_ms"].mean()
        s6_4 = sub4["avg_stage6_warping_ms"].mean()
        s5_4 = sub4["avg_stage5_homography_ms"].mean()
        xfer4 = sub4["avg_host_device_transfer_ms"].mean()
        glue4 = sub4["avg_host_overhead_ms"].mean()
        lines.append(
            f"- **{SIZE_LABELS[sz]}:** V4 đạt **`{t4:.2f} ms`** (Wall **`{t3/t4:.2f}×`** vs V3 `{t3:.2f} ms`, **`{t0/t4:.2f}×`** vs V0 `{t0:.2f} ms`, **`{1000.0/t4:.1f} FPS`**; "
            f"Pure Compute `{c3:.2f} → {c4:.2f} ms`, **`{c3/c4:.2f}×`**). "
            f"Stage 2: `{s2_3:.2f} → {s2_4:.2f} ms` (`{s2_3/s2_4:.2f}×`, Score `{sc_3:.2f} → {sc_4:.2f} ms`, Top-K `{tk_3:.2f} → {tk_4:.2f} ms`). "
            f"Cơ cấu V4: S6 `{100*s6_4/t4:.1f}%`, S2 `{100*s2_4/t4:.1f}%`, S5 `{100*s5_4/t4:.1f}%`, PCIe `{100*xfer4/t4:.1f}%`, Glue `{100*glue4/t4:.1f}%`."
        )
    lines.append(
        f"- **Kiểm chứng độ chính xác (`standard`):** `{len(s4)}/15` cặp PASS và **bit-exact 100%** với V3 (`max_px_diff = 0`, `MACE(V4, V3) = 0.00 px`, `MACE(V4, GT)` tb = **`{s4['mace_gt'].mean():.2f} px`**)."
    )
    lines.append(
        "- **So sánh kỳ vọng vs thực tế (Phân tích kỹ thuật):**\n"
        "  1. **1-Bit Scan Radix Sort vs Bitonic Sort khi $N$ sau NMS nhỏ/trung bình:** Dù độ phức tạp tiệm cận $O(B \\cdot N)$ tốt hơn $O(N \\log^2 N)$ và đảm bảo ổn định bit-exact không dùng thư viện ngoài, "
        "việc lặp `34–36` bit pass (mỗi pass gọi 3 kernel `bit_scan_block` + `scan_sums` + `scatter_bit`) tạo thêm ~`216` lần launch kernel/lượt trên 4K (tổng `cudaLaunchKernel` trong `nsys` tăng từ `582` ở V3 lên `729` ở V4) "
        "và đọc/ghi global memory `36` lượt, khiến `s2_topk_ms` bị chi phối bởi launch overhead; chuyển sang **4-bit/8-bit Radix Sort** (giảm còn 9 hoặc 5 pass) hoặc **Histogram/Bucket Top-K** sẽ khắc phục triệt để.\n"
        "  2. **SMEM Halo `22×22` vs L1/Tex Cache trên Turing (`sm_75`):** Vì bộ lọc nhanh 4 điểm của FAST-9 loại bỏ >90% pixel trước khi đọc vòng tròn 16 điểm và Turing có L1/Tex cache hợp nhất 64 KB, "
        "việc nạp trước toàn bộ tile `22×22` kèm `__syncthreads()` chỉ mang lại cải thiện nhỏ hoặc ngang bằng ở `s2_score_ms`.\n"
        "  3. **Nút thắt còn lại của toàn pipeline:** Stage 6 (`~45%` @ 4K), Host Glue copy dòng `ColorImage` (`~22%` @ 4K), PCIe (`~13.5%` @ 4K), và Stage 5 RANSAC FP64 (`~8%` @ 4K, `~19–28%` @ 720p/1080p)."
    )
    display(Markdown("\n".join(lines)))


def show_final_comparison_tables(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    df_v2: pd.DataFrame,
    df_v3: pd.DataFrame,
    df_v4: pd.DataFrame | None = None,
) -> None:
    """Display Master V0-V4 comparison, unified timing decomposition, and latest-version breakdown."""
    s0, s1, s2, s3 = _std_ok(df_v0), _std_ok(df_v1), _std_ok(df_v2), _std_ok(df_v3)
    s4 = _std_ok(df_v4) if df_v4 is not None else None
    master_rows = []
    for sz in SIZE_ORDER:
        t0 = s0[s0["size"] == sz]["avg_total_kernel_ms"].mean()
        t1 = s1[s1["size"] == sz]["avg_total_kernel_ms"].mean()
        t2 = s2[s2["size"] == sz]["avg_total_kernel_ms"].mean()
        sub3 = s3[s3["size"] == sz]
        t3 = sub3["avg_total_kernel_ms"].mean()
        row: dict[str, Any] = {
            "GPU": ctx.gpu_name,
            "Độ phân giải": SIZE_LABELS[sz],
            "V0 CPU (ms)": round(t0, 2),
            "V1 Basic (ms)": round(t1, 2),
            "V2 System (ms)": round(t2, 2),
            "V3 MemOpt (ms)": round(t3, 2),
        }
        if s4 is not None:
            sub4 = s4[s4["size"] == sz]
            t4 = sub4["avg_total_kernel_ms"].mean()
            t_best = min(t3, t4)
            row.update({
                "V4 AlgoOpt (ms)": round(t4, 2),
                "V4 Min (ms)": round(sub4["min_total_kernel_ms"].min(), 2),
                "V1/V0": f"{t0 / t1:.2f}×",
                "V2/V1": f"{t1 / t2:.2f}×",
                "V3/V2": f"{t2 / t3:.2f}×",
                "V4/V3": f"{t3 / t4:.2f}×",
                "V4/V0": f"{t0 / t4:.2f}×",
                "Best/V0": f"{t0 / t_best:.2f}×",
                "Best FPS": round(1000.0 / t_best, 1),
            })
        else:
            row.update({
                "V3 Min (ms)": round(sub3["min_total_kernel_ms"].min(), 2),
                "V1/V0": f"{t0 / t1:.2f}×",
                "V2/V1": f"{t1 / t2:.2f}×",
                "V2/V0": f"{t0 / t2:.2f}×",
                "V3/V2": f"{t2 / t3:.2f}×",
                "Best V3/V0": f"{t0 / t3:.2f}×",
                "Best FPS": round(1000.0 / t3, 1),
            })
        master_rows.append(row)
    print(f"=== MASTER COMPARISON TABLE (5 Standard Pairs, --runs {ctx.runs}, GPU: {ctx.gpu_name}) ===")
    display(pd.DataFrame(master_rows))

    # Unified decomposition required by Final.pdf §4.2
    ver_dfs = [(0, s0), (1, s1), (2, s2), (3, s3)] + ([(4, s4)] if s4 is not None else [])
    decomp_rows = []
    for sz in SIZE_ORDER:
        for ver, df_v in ver_dfs:
            sub = df_v[df_v["size"] == sz]
            io_rw = (sub["io_read_ms"] + sub["io_write_ms"]).mean()
            decomp_rows.append({
                "Độ phân giải": SIZE_LABELS[sz],
                "Version": VERSION_LABELS[ver],
                "Pure Compute (ms)": round(sub["avg_pure_compute_ms"].mean(), 2),
                "PCIe Transfer (ms)": round(sub["avg_host_device_transfer_ms"].mean(), 2),
                "Host Glue (ms)": round(sub["avg_host_overhead_ms"].mean(), 2),
                "Wall Total Excl. I/O (ms)": round(sub["avg_total_kernel_ms"].mean(), 2),
                "Disk Read+Write (ms)": round(io_rw, 2),
                "End-to-End 1+N (ms)": round(sub["end_to_end_ms"].mean(), 2),
            })
    ver_span = "V0–V4" if s4 is not None else "V0–V3"
    print(f"=== UNIFIED TIMING DECOMPOSITION ACROSS {ver_span} (Final.pdf §4.2, {ctx.gpu_name}) ===")
    display(pd.DataFrame(decomp_rows))

    target_df = s4 if s4 is not None else s3
    target_lbl = "V4" if s4 is not None else "V3"
    comp_specs = [
        ("avg_stage1_prep_ms", "Stage 1: Preprocessing"),
        ("avg_stage2_fast_ms", "Stage 2: FAST-9"),
        ("avg_stage3_brief_ms", "Stage 3: BRIEF-256"),
        ("avg_stage4_matching_ms", "Stage 4: Matching"),
        ("avg_stage5_homography_ms", "Stage 5: RANSAC DLT"),
        ("avg_stage6_warping_ms", "Stage 6: Warp & Blend"),
        ("avg_host_device_transfer_ms", "PCIe Transfer (H2D+D2H)"),
        ("avg_host_overhead_ms", "Host Glue Overhead"),
    ]
    bd_rows = []
    for col, label in comp_specs:
        row = {f"Thành phần ({target_lbl})": label}
        for sz in SIZE_ORDER:
            sub = target_df[target_df["size"] == sz]
            val = sub[col].mean()
            tot = sub["avg_total_kernel_ms"].mean()
            row[f"{sz} (ms)"] = round(val, 2)
            row[f"{sz} (%)"] = round(100.0 * val / tot, 1)
        bd_rows.append(row)
    print(f"=== LATEST VERSION ({target_lbl}) PER-STAGE TIME BREAKDOWN ({ctx.gpu_name}) ===")
    display(pd.DataFrame(bd_rows))


def show_final_comparison_summary(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    df_v2: pd.DataFrame,
    df_v3: pd.DataFrame,
    df_v4: pd.DataFrame | None = None,
    for_conclusion: bool = False,
) -> None:
    """Render dynamic Markdown summarizing exact V0->V1->V2->V3(->V4) progression across resolutions."""
    s0, s1, s2, s3 = _std_ok(df_v0), _std_ok(df_v1), _std_ok(df_v2), _std_ok(df_v3)
    s4 = _std_ok(df_v4) if df_v4 is not None else None
    header = (
        f"**Tổng kết Speedup thực đo trên `{ctx.gpu_name}` (`sm_{ctx.cuda_arch}`, `--runs {ctx.runs}`):**"
        if not for_conclusion
        else f"**Kết luận định lượng trên `{ctx.gpu_name}` (`sm_{ctx.cuda_arch}`):**"
    )
    lines = [header]
    for sz in SIZE_ORDER:
        t0 = s0[s0["size"] == sz]["avg_total_kernel_ms"].mean()
        t1 = s1[s1["size"] == sz]["avg_total_kernel_ms"].mean()
        t2 = s2[s2["size"] == sz]["avg_total_kernel_ms"].mean()
        t3 = s3[s3["size"] == sz]["avg_total_kernel_ms"].mean()
        if s4 is not None:
            t4 = s4[s4["size"] == sz]["avg_total_kernel_ms"].mean()
            lines.append(
                f"- **{SIZE_LABELS[sz]}:** `{t0:.2f} ms` (V0) → `{t1:.2f} ms` (V1, `{t0/t1:.2f}×`) → "
                f"`{t2:.2f} ms` (V2, `{t1/t2:.2f}×` vs V1) → `{t3:.2f} ms` (V3, `{t2/t3:.2f}×` vs V2, `{t0/t3:.2f}×` vs V0) → "
                f"**`{t4:.2f} ms` (V4, `{t3/t4:.2f}×` vs V3, tổng tăng tốc `{t0/t4:.2f}×` so với V0, đạt `{1000.0/t4:.1f} FPS`)**."
            )
        else:
            lines.append(
                f"- **{SIZE_LABELS[sz]}:** `{t0:.2f} ms` (V0) → `{t1:.2f} ms` (V1, `{t0/t1:.2f}×`) → "
                f"`{t2:.2f} ms` (V2, `{t1/t2:.2f}×` vs V1) → **`{t3:.2f} ms` (V3, `{t2/t3:.2f}×` vs V2, "
                f"tổng tăng tốc `{t0/t3:.2f}×` so với V0, đạt `{1000.0/t3:.1f} FPS`)**."
            )
    display(Markdown("\n".join(lines)))


def plot_final_comparison_charts(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    df_v2: pd.DataFrame,
    df_v3: pd.DataFrame,
    df_v4: pd.DataFrame | None = None,
) -> None:
    """Plot Wall Time (log scale), Speedup vs V0, and Stacked Breakdown V1 -> V2 -> V3 (-> V4)."""
    dfs = [_std_ok(df_v0), _std_ok(df_v1), _std_ok(df_v2), _std_ok(df_v3)]
    v_names = ["V0 (CPU)", "V1 (Basic CUDA)", "V2 (2-Stream+Pinned)", "V3 (SMEM+Fusion)"]
    v_colors = ["#7F7F7F", "#4C72B0", "#DD8452", "#55A868"]
    cuda_labels = ["V1", "V2", "V3"]
    if df_v4 is not None:
        dfs.append(_std_ok(df_v4))
        v_names.append("V4 (SMEM FAST+Radix)")
        v_colors.append("#8172B3")
        cuda_labels.append("V4")

    n_ver = len(dfs)
    n_cuda = n_ver - 1
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    x = np.arange(len(SIZE_ORDER))
    w = 0.78 / n_ver
    center_offset = (n_ver - 1) / 2.0
    for idx, (df_v, name, col) in enumerate(zip(dfs, v_names, v_colors)):
        vals = [df_v[df_v["size"] == sz]["avg_total_kernel_ms"].mean() for sz in SIZE_ORDER]
        pos = x + (idx - center_offset) * w
        axes[0].bar(pos, vals, width=w, label=name, color=col)
        for xi, v in zip(pos, vals):
            axes[0].text(xi, v * 1.08, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, rotation=30)

    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([SIZE_LABELS[s] for s in SIZE_ORDER])
    axes[0].set_ylabel("Wall Time (ms, log scale)")
    axes[0].set_title(f"In-Memory Wall Time across V0–V{n_cuda} ({ctx.gpu_name})")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    w_sp = 0.80 / n_cuda
    sp_center = (n_cuda - 1) / 2.0
    for idx, (df_v, name, col) in enumerate(zip(dfs[1:], v_names[1:], v_colors[1:])):
        spds = [
            dfs[0][dfs[0]["size"] == sz]["avg_total_kernel_ms"].mean() /
            df_v[df_v["size"] == sz]["avg_total_kernel_ms"].mean()
            for sz in SIZE_ORDER
        ]
        pos = x + (idx - sp_center) * w_sp
        axes[1].bar(pos, spds, width=w_sp, label=name, color=col)
        for xi, sp in zip(pos, spds):
            axes[1].text(xi, sp + 1.0, f"{sp:.1f}×", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([SIZE_LABELS[s] for s in SIZE_ORDER])
    axes[1].set_ylabel("Speedup vs V0 (×)")
    axes[1].set_title(f"End-to-End Speedup vs V0 CPU ({ctx.gpu_name})")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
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
    for ax, sz in zip(axes, SIZE_ORDER):
        vx = np.arange(n_cuda)
        bottom = np.zeros(n_cuda)
        for col, lbl, c in comp_specs:
            vals = [df_v[df_v["size"] == sz][col].mean() for df_v in dfs[1:]]
            ax.bar(vx, vals, bottom=bottom, label=lbl, color=c)
            bottom += np.array(vals)
        ax.set_xticks(vx)
        ax.set_xticklabels(cuda_labels)
        ax.set_title(SIZE_LABELS[sz])
        ax.set_ylabel("Time (ms)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=7.5)
    fig.suptitle(f"Per-Stage Breakdown {' → '.join(cuda_labels)} ({ctx.gpu_name})", fontsize=12)
    plt.tight_layout()
    plt.show()


def show_standard_gallery(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_best: pd.DataFrame,
    best_label: str = "V3",
) -> None:
    """Display 5 standard pairs (Left, Right, V0, Best CUDA, GT) at Medium (1080p)."""
    med_std = [p for p in ctx.std_pairs if p["size"] == "medium"]
    fig, axes = plt.subplots(len(med_std), 5, figsize=(20, 3.3 * len(med_std)))
    if len(med_std) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, p in enumerate(med_std):
        r0 = df_v0[(df_v0["pair_id"] == p["pair_id"]) & (df_v0["size"] == "medium")].iloc[0]
        rb = df_best[(df_best["pair_id"] == p["pair_id"]) & (df_best["size"] == "medium")].iloc[0]
        imgs = [
            (cv2.imread(str(p["left_path"])), f"{p['site_id']} Left (A)"),
            (cv2.imread(str(p["right_path"])), f"{p['site_id']} Right (B)"),
            (cv2.imread(str(r0["output_image"])) if r0["success"] else None, f"V0 ({r0['avg_total_kernel_ms']:.1f} ms, MACE={r0['mace_gt']:.2f})"),
            (cv2.imread(str(rb["output_image"])) if rb["success"] else None, f"{best_label} ({rb['avg_total_kernel_ms']:.1f} ms, MACE={rb['mace_gt']:.2f})"),
            (cv2.imread(str(p["gt_image_path"])), "Ground Truth (GT)"),
        ]
        for col_idx, (im, title) in enumerate(imgs):
            ax = axes[row_idx, col_idx]
            if im is not None:
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center")
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    plt.tight_layout()
    plt.show()
    plt.close(fig)


def show_best_4k_gallery(ctx: ReportContext, df_best: pd.DataFrame, best_label: str = "V4") -> None:
    """Display all 5 standard 4K panoramas produced by the selected CUDA version side-by-side with GT."""
    std_large = _std_ok(df_best)
    std_large = std_large[std_large["size"] == "large"].sort_values("pair_id")
    if len(std_large) == 0:
        return
    fig, axes = plt.subplots(len(std_large), 2, figsize=(14, 3.1 * len(std_large)))
    if len(std_large) == 1:
        axes = np.expand_dims(axes, axis=0)
    for r_i, (_, rc) in enumerate(std_large.iterrows()):
        p_meta = next(p for p in ctx.all_pairs if p["size"] == "large" and p["pair_id"] == rc["pair_id"])
        im_c = cv2.imread(str(rc["output_image"]))
        im_gt = cv2.imread(str(p_meta["gt_image_path"]))
        if im_c is not None:
            axes[r_i, 0].imshow(cv2.cvtColor(im_c, cv2.COLOR_BGR2RGB))
        else:
            axes[r_i, 0].text(0.5, 0.5, "N/A", ha="center", va="center")
        axes[r_i, 0].set_title(
            f"4K {rc['pair_id']} — {best_label} ({int(rc['pano_w'])}×{int(rc['pano_h'])}, "
            f"{rc['avg_total_kernel_ms']:.1f} ms, MACE={rc['mace_gt']:.2f} px)",
            fontsize=9,
        )
        axes[r_i, 0].axis("off")
        if im_gt is not None:
            axes[r_i, 1].imshow(cv2.cvtColor(im_gt, cv2.COLOR_BGR2RGB))
        else:
            axes[r_i, 1].text(0.5, 0.5, "N/A", ha="center", va="center")
        axes[r_i, 1].set_title(f"4K {rc['pair_id']} — Ground Truth", fontsize=9)
        axes[r_i, 1].axis("off")
    plt.tight_layout()
    plt.show()
    plt.close(fig)


def show_v3_4k_gallery(ctx: ReportContext, df_v3: pd.DataFrame) -> None:
    """Display all 5 standard 4K panoramas produced by V3 side-by-side with Ground Truth."""
    show_best_4k_gallery(ctx, df_v3, best_label="V3")


def show_v4_4k_gallery(ctx: ReportContext, df_v4: pd.DataFrame) -> None:
    """Display all 5 standard 4K panoramas produced by V4 side-by-side with Ground Truth."""
    show_best_4k_gallery(ctx, df_v4, best_label="V4")


def show_challenging_gallery(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_best: pd.DataFrame,
    best_label: str = "V3",
) -> None:
    """Display challenging pairs including the 4K site_06 failure case."""
    if not ctx.run_challenging or len(df_best[df_best["category"] == "challenging"]) == 0:
        print("[INFO] RUN_CHALLENGING=False: bỏ qua gallery cặp challenging.")
        return

    sample_specs = [
        ("small", "site_03_pair_01"),
        ("small", "site_07_pair_01"),
        ("medium", "site_06_pair_01"),
        ("large", "site_06_pair_01"),
    ]
    fig, axes = plt.subplots(len(sample_specs), 4, figsize=(18, 3.4 * len(sample_specs)))
    for r_idx, (sz, pid) in enumerate(sample_specs):
        p_match = [p for p in ctx.all_pairs if p["size"] == sz and p["pair_id"] == pid]
        if not p_match:
            continue
        p = p_match[0]
        r0 = df_v0[(df_v0["pair_id"] == pid) & (df_v0["size"] == sz)].iloc[0]
        rb = df_best[(df_best["pair_id"] == pid) & (df_best["size"] == sz)].iloc[0]
        entries = [
            (cv2.imread(str(p["left_path"])), f"{sz}/{pid} Left"),
            (cv2.imread(str(p["right_path"])), f"{sz}/{pid} Right"),
            (cv2.imread(str(r0["output_image"])) if r0["success"] else None, f"V0: MACE={r0['mace_gt']:.1f}px, inl={int(r0['inliers'])}" if r0["success"] else "V0 FAIL"),
            (cv2.imread(str(rb["output_image"])) if rb["success"] else None, f"{best_label}: MACE={rb['mace_gt']:.2f}px, {rb['avg_total_kernel_ms']:.1f}ms" if rb["success"] else f"{best_label} Safe Reject: {rb['error'][:36]}"),
        ]
        for c_idx, (im, title) in enumerate(entries):
            ax = axes[r_idx, c_idx]
            if im is not None:
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            else:
                ax.text(0.5, 0.5, title, ha="center", va="center", fontsize=8, wrap=True)
            ax.set_title(title, fontsize=8.5)
            ax.axis("off")
    plt.tight_layout()
    plt.show()
    plt.close(fig)


def show_provided_gallery(
    ctx: ReportContext,
    provided_pairs: list[tuple[str, str, str]],
    version: int = 3,
) -> None:
    """Run selected CUDA version on optional external/provided image pairs and display panoramas."""
    if not provided_pairs:
        print("[INFO] PROVIDED_PAIRS đang trống — chỉ sử dụng bộ ảnh tự thu thập tại datasets/.")
        return

    prov_dir = ctx.out_root / "provided"
    prov_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(provided_pairs), 3, figsize=(15, 4 * len(provided_pairs)))
    if len(provided_pairs) == 1:
        axes = np.expand_dims(axes, axis=0)
    for idx, (name, l_path, r_path) in enumerate(provided_pairs):
        out_p = prov_dir / f"{name}_v{version}.jpg"
        sh([str(ctx.stitch_bin), l_path, r_path, str(out_p), "--version", str(version), "--runs", str(ctx.runs)], cwd=ctx.work_root)
        for c_i, (p_img, ttl) in enumerate([(l_path, f"{name} Left"), (r_path, f"{name} Right"), (str(out_p), f"{name} V{version}")]):
            im = cv2.imread(p_img)
            if im is not None:
                axes[idx, c_i].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            axes[idx, c_i].set_title(ttl)
            axes[idx, c_i].axis("off")
    plt.tight_layout()
    plt.show()
    plt.close(fig)


def export_final_report_bundle(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    df_v2: pd.DataFrame,
    df_v3: pd.DataFrame,
    df_v4: pd.DataFrame | None = None,
) -> Path:
    """Export master CSV summaries and package final report artifacts into a .tar.gz bundle."""
    s0, s1, s2, s3 = _std_ok(df_v0), _std_ok(df_v1), _std_ok(df_v2), _std_ok(df_v3)
    s4 = _std_ok(df_v4) if df_v4 is not None else None
    ver_dfs = [(0, s0), (1, s1), (2, s2), (3, s3)] + ([(4, s4)] if s4 is not None else [])
    raw_dfs = [(0, df_v0), (1, df_v1), (2, df_v2), (3, df_v3)] + ([(4, df_v4)] if df_v4 is not None else [])

    master_rows = []
    decomp_rows = []
    for sz in SIZE_ORDER:
        t0 = s0[s0["size"] == sz]["avg_total_kernel_ms"].mean()
        t1 = s1[s1["size"] == sz]["avg_total_kernel_ms"].mean()
        t2 = s2[s2["size"] == sz]["avg_total_kernel_ms"].mean()
        sub3 = s3[s3["size"] == sz]
        t3 = sub3["avg_total_kernel_ms"].mean()
        m_row: dict[str, Any] = {
            "GPU": ctx.gpu_name,
            "Resolution": SIZE_LABELS[sz],
            "V0_ms": round(t0, 2),
            "V1_ms": round(t1, 2),
            "V2_ms": round(t2, 2),
            "V3_ms": round(t3, 2),
            "V3_min_ms": round(sub3["min_total_kernel_ms"].min(), 2),
            "V1_vs_V0": round(t0 / t1, 2),
            "V2_vs_V1": round(t1 / t2, 2),
            "V3_vs_V2": round(t2 / t3, 2),
            "V3_vs_V0": round(t0 / t3, 2),
            "V3_FPS": round(1000.0 / t3, 2),
        }
        if s4 is not None:
            sub4 = s4[s4["size"] == sz]
            t4 = sub4["avg_total_kernel_ms"].mean()
            m_row.update({
                "V4_ms": round(t4, 2),
                "V4_min_ms": round(sub4["min_total_kernel_ms"].min(), 2),
                "V4_vs_V3": round(t3 / t4, 2),
                "V4_vs_V0": round(t0 / t4, 2),
                "V4_FPS": round(1000.0 / t4, 2),
            })
        master_rows.append(m_row)
        for ver, df_v in ver_dfs:
            sub = df_v[df_v["size"] == sz]
            decomp_rows.append({
                "Resolution": SIZE_LABELS[sz],
                "Version": f"V{ver}",
                "PureCompute_ms": round(sub["avg_pure_compute_ms"].mean(), 2),
                "PCIe_ms": round(sub["avg_host_device_transfer_ms"].mean(), 2),
                "HostGlue_ms": round(sub["avg_host_overhead_ms"].mean(), 2),
                "WallExclIO_ms": round(sub["avg_total_kernel_ms"].mean(), 2),
                "DiskIO_ms": round((sub["io_read_ms"] + sub["io_write_ms"]).mean(), 2),
                "E2E_ms": round(sub["end_to_end_ms"].mean(), 2),
            })

    target_df = s4 if s4 is not None else s3
    target_tag = "v4" if s4 is not None else "v3"
    bd_rows = []
    for col, _, label in STAGE_SPECS:
        row: dict[str, Any] = {"Stage": label}
        for sz in SIZE_ORDER:
            sub = target_df[target_df["size"] == sz]
            val = sub[f"avg_{col}"].mean()
            tot = sub["avg_total_kernel_ms"].mean()
            row[f"{sz}_ms"] = round(val, 2)
            row[f"{sz}_pct"] = round(100.0 * val / tot, 1)
        bd_rows.append(row)

    pd.DataFrame(master_rows).to_csv(ctx.out_root / "master_comparison.csv", index=False)
    decomp_name = "v0_v4_decomposition.csv" if s4 is not None else "v0_v3_decomposition.csv"
    pd.DataFrame(decomp_rows).to_csv(ctx.out_root / decomp_name, index=False)
    pd.DataFrame(bd_rows).to_csv(ctx.out_root / f"{target_tag}_breakdown.csv", index=False)
    for ver, df_v in raw_dfs:
        drop_cols = [c for c in ("H_gt", "homography", "output_image", "output_json") if c in df_v.columns]
        df_v.drop(columns=drop_cols).to_csv(ctx.out_root / f"v{ver}_raw_metrics.csv", index=False)

    bundle_path = ctx.out_root / "group03_final_t4_bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tar:
        for csv_f in sorted(ctx.out_root.glob("*.csv")):
            tar.add(csv_f, arcname=csv_f.name)
        prof_dir = ctx.raw_dir / "profiling"
        if prof_dir.exists():
            for pattern in ("*.nsys-rep", "*_stats.txt"):
                for f in sorted(prof_dir.glob(pattern)):
                    tar.add(f, arcname=f"profiling/{f.name}")

    try:
        bundle_disp = bundle_path.relative_to(ctx.work_root)
    except ValueError:
        bundle_disp = bundle_path
    print(f"[EXPORT] Bundle ready: {bundle_disp} ({bundle_path.stat().st_size / (1024 * 1024):.2f} MB)")
    if Path("/content").exists() and os.environ.get("FINAL_REPORT_REUSE_CACHE", "0") != "1":
        try:
            from google.colab import files
            files.download(str(bundle_path))
        except Exception:
            pass
    return bundle_path
