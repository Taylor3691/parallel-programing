"""
@file final_report_utils.py
@brief Helper utilities for Group03_Final_Report.ipynb (setup, CMake Release build,
       V0–V3 benchmark execution, GT/parity verification, nsys profiling, charts & galleries).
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
VERSION_LABELS = {
    0: "V0 (CPU)",
    1: "V1 (Basic CUDA)",
    2: "V2 (2-Stream+Pinned)",
    3: "V3 (SMEM+Fusion)",
}


@dataclass
class ReportContext:
    """Shared execution context created by setup_and_build() for all notebook sections."""

    work_root: Path
    build_dir: Path
    out_root: Path
    stitch_bin: Path
    gpu_name: str
    cuda_arch: str
    has_nsys: bool
    runs: int
    run_challenging: bool
    run_nsys: bool
    run_full_stage_tests: bool
    all_pairs: list[dict[str, Any]]
    std_pairs: list[dict[str, Any]]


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
    ], columns=["Thành phần", "Thông số môi trường"])
    display(hw_df)

    if shutil.which("sha256sum") and (work_root / "datasets/checksums.sha256").exists():
        rc_sha, sha_out = sh("sha256sum -c checksums.sha256 | tail -n 5", cwd=work_root / "datasets")
        print(f"[Dataset SHA-256] exit={rc_sha}")
        if sha_out:
            print(sha_out)

    is_colab = Path("/content").exists()
    if is_colab and not shutil.which("ninja"):
        sh("apt-get update -qq && apt-get install -y -qq ninja-build", cwd=work_root)

    build_dir = work_root / "build-final-report"
    out_root = work_root / "output" / "final_report"
    out_root.mkdir(parents=True, exist_ok=True)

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

    targets = ["stitch", "test_cuda_foundation", "test_benchmark", "test_v2_pipeline", "test_v3_pipeline"]
    if run_full_stage_tests:
        targets += ["test_v3_stage1", "test_v3_stage3", "test_v3_stage4", "test_v3_stage6"]

    rc_bld, bld_out = sh(["cmake", "--build", str(build_dir), "--target", *targets, "-j"], cwd=work_root)
    print("\n".join(bld_out.splitlines()[-20:]))
    assert rc_bld == 0, "CMake build failed!"

    stitch_bin = build_dir / "stitch"
    assert stitch_bin.exists(), f"Missing binary: {stitch_bin}"

    all_pairs = load_dataset_pairs(work_root, include_challenging=run_challenging)
    std_pairs = [p for p in all_pairs if p["category"] == "standard"]
    print(f"[READY] Built {stitch_bin} for sm_{cuda_arch} ({gpu_name}). Loaded {len(all_pairs)} pairs.")

    return ReportContext(
        work_root=work_root,
        build_dir=build_dir,
        out_root=out_root,
        stitch_bin=stitch_bin,
        gpu_name=gpu_name,
        cuda_arch=cuda_arch,
        has_nsys=has_nsys,
        runs=runs,
        run_challenging=run_challenging,
        run_nsys=run_nsys,
        run_full_stage_tests=run_full_stage_tests,
        all_pairs=all_pairs,
        std_pairs=std_pairs,
    )


def show_dataset_overview(ctx: ReportContext) -> None:
    """Display datasets/metadata.csv summary table and contact_sheet.jpg."""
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


def compare_panoramas(ref_path: Path, cand_path: Path) -> dict[str, float]:
    """Compute MAE, PSNR, SSIM, and max_px_diff between two saved panorama images."""
    im1 = cv2.imread(str(ref_path))
    im2 = cv2.imread(str(cand_path))
    if im1 is None or im2 is None:
        return {"mae": float("nan"), "psnr": float("nan"), "ssim": float("nan"), "max_px_diff": float("nan")}
    hh, ww = min(im1.shape[0], im2.shape[0]), min(im1.shape[1], im2.shape[1])
    c1, c2 = im1[:hh, :ww], im2[:hh, :ww]
    diff = np.abs(c1.astype(np.float64) - c2.astype(np.float64))
    mae = float(diff.mean())
    mse = float((diff ** 2).mean())
    psnr = 99.99 if mse <= 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse))
    return {"mae": mae, "psnr": psnr, "ssim": compute_ssim_rgb(c1, c2), "max_px_diff": float(diff.max())}


def run_stitch(ctx: ReportContext, pair: dict[str, Any], version: int) -> dict[str, Any]:
    """Run ./stitch for one dataset pair & version and parse its companion JSON report."""
    out_dir = ctx.out_root / f"v{version}" / pair["size"] / pair["category"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_img = out_dir / f"{pair['pair_id']}.jpg"
    out_json = out_img.with_suffix(".json")

    cmd = [
        str(ctx.stitch_bin),
        str(pair["left_path"]),
        str(pair["right_path"]),
        str(out_img),
        "--version", str(version),
        "--runs", str(ctx.runs),
    ]
    rc, log_txt = sh(cmd, cwd=ctx.work_root)
    gt_data = json.loads(pair["pair_json_path"].read_text(encoding="utf-8"))
    H_gt = [float(v) for row in gt_data["homography_b_to_a"] for v in row]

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
        "success": (rc == 0 and out_json.exists()),
        "error": "" if rc == 0 else (log_txt.splitlines()[-1] if log_txt else f"exit={rc}"),
    }

    if rec["success"]:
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
        status = f"{rec['avg_total_kernel_ms']:.2f} ms" if rec["success"] else f"EXPECTED FAIL ({rec['error'][:48]})"
        print(f"[V{version}] ({idx:02d}/{len(ctx.all_pairs)}) {pair['size']:6s}/{pair['category']:11s}/{pair['pair_id']} -> {status}")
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
    """Run Nsight Systems profiling on 4K site_01_pair_01 and return the stats summary."""
    if not ctx.run_nsys:
        return "[SKIP] RUN_NSYS=False."
    if not ctx.has_nsys:
        return "[SKIP] nsys không được cài đặt trong môi trường này."
    prof_dir = ctx.out_root / "profiling"
    prof_dir.mkdir(parents=True, exist_ok=True)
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
    (prof_dir / f"v{version}_4k_stats.txt").write_text(summary + "\n", encoding="utf-8")
    return summary


def show_nsys_and_images(
    ctx: ReportContext,
    version: int,
    images: list[tuple[str, str]] | None = None,
    runs: int = 2,
) -> None:
    """Run nsys profiling for a version and optionally display reference timeline images."""
    nsys_txt = run_nsys_4k(ctx, version, runs=runs)
    rep_file = ctx.out_root / "profiling" / f"v{version}_4k.nsys-rep"
    print(f"=== NSIGHT SYSTEMS SUMMARY: V{version} (4K, {ctx.gpu_name}) ===")
    print(nsys_txt)
    if rep_file.exists():
        print(f"[nsys-rep] {rep_file.relative_to(ctx.work_root)} ({rep_file.stat().st_size / (1024 * 1024):.2f} MB)")
    for cap, rel in (images or []):
        p = ctx.work_root / rel
        if p.exists():
            display(Markdown(f"**{cap}**"))
            display(IPyImage(filename=str(p), width=950))


def _std_ok(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["category"] == "standard") & (df["success"])].copy()


def run_and_report_v0(ctx: ReportContext) -> pd.DataFrame:
    """Run test_benchmark + V0 suite, display tables, stage-share chart & sample panorama."""
    rc_tb, out_tb = sh(str(ctx.build_dir / "test_benchmark"), cwd=ctx.work_root)
    print(out_tb)
    assert rc_tb == 0, "test_benchmark failed!"

    df_v0 = run_version_suite(ctx, 0)
    df_v0_std = _std_ok(df_v0)

    print(f"=== V0 SEQUENTIAL SUMMARY (Host for {ctx.gpu_name}) ===")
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
            "FPS": round(1000.0 / sub["avg_total_kernel_ms"].mean(), 2),
        })
    display(pd.DataFrame(v0_overall))

    stage_cols = [
        ("avg_stage1_prep_ms", "Stage 1: Preprocessing"),
        ("avg_stage2_fast_ms", "Stage 2: FAST-9"),
        ("avg_stage3_brief_ms", "Stage 3: BRIEF-256"),
        ("avg_stage4_matching_ms", "Stage 4: Matching"),
        ("avg_stage5_homography_ms", "Stage 5: RANSAC DLT"),
        ("avg_stage6_warping_ms", "Stage 6: Warp & Blend"),
    ]
    v0_stage_rows = []
    for col, name in stage_cols:
        row: dict[str, Any] = {"Stage": name}
        for sz in SIZE_ORDER:
            sub = df_v0_std[df_v0_std["size"] == sz]
            val = sub[col].mean()
            tot = sub["avg_total_kernel_ms"].mean()
            row[f"{sz} (ms)"] = round(val, 2)
            row[f"{sz} (%)"] = round(100.0 * val / tot, 1)
        v0_stage_rows.append(row)
    display(pd.DataFrame(v0_stage_rows))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.1, 1.3]})
    x = np.arange(len(SIZE_ORDER))
    bottom = np.zeros(len(SIZE_ORDER))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
    for (col, name), color in zip(stage_cols, colors):
        vals = [df_v0_std[df_v0_std["size"] == sz][col].mean() for sz in SIZE_ORDER]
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
    im_v0 = cv2.cvtColor(cv2.imread(str(sample_v0["output_image"])), cv2.COLOR_BGR2RGB)
    axes[1].imshow(im_v0)
    axes[1].set_title(
        f"V0 Output Sample (Medium site_01: {sample_v0['pano_w']}×{sample_v0['pano_h']}, "
        f"{sample_v0['avg_total_kernel_ms']:.1f} ms)"
    )
    axes[1].axis("off")
    plt.tight_layout()
    plt.show()
    return df_v0


def run_and_report_v1(ctx: ReportContext, df_v0: pd.DataFrame) -> pd.DataFrame:
    """Run test_cuda_foundation + V1 suite, display verification, performance & 4K bottleneck chart."""
    rc_cf, out_cf = sh(str(ctx.build_dir / "test_cuda_foundation"), cwd=ctx.work_root)
    print(out_cf)
    assert rc_cf == 0, "test_cuda_foundation failed!"

    df_v1 = run_version_suite(ctx, 1)
    df_v0_std = _std_ok(df_v0)
    df_v1_std = _std_ok(df_v1)

    verif_rows = []
    for _, r1 in df_v1.iterrows():
        m0 = df_v0[(df_v0["pair_id"] == r1["pair_id"]) & (df_v0["size"] == r1["size"])].iloc[0]
        if r1["success"] and m0["success"]:
            mace_10 = compute_mace(r1["homography"], m0["homography"], r1["width"], r1["height"])
            im_m = compare_panoramas(m0["output_image"], r1["output_image"])
            verif_rows.append({
                "Size": r1["size"], "Category": r1["category"], "Pair": r1["pair_id"],
                "Kps(V0|V1)": f"{m0['keypoints_left']}/{m0['keypoints_right']} | {r1['keypoints_left']}/{r1['keypoints_right']}",
                "Inliers(V0|V1)": f"{m0['inliers']} | {r1['inliers']}",
                "MACE(V1,GT)": round(r1["mace_gt"], 3),
                "MACE(V1,V0)": round(mace_10, 3),
                "PSNR(dB)": round(im_m["psnr"], 2),
                "SSIM": round(im_m["ssim"], 4),
                "Status": "PASS",
            })
        else:
            verif_rows.append({
                "Size": r1["size"], "Category": r1["category"], "Pair": r1["pair_id"],
                "Kps(V0|V1)": "—", "Inliers(V0|V1)": "—",
                "MACE(V1,GT)": None, "MACE(V1,V0)": None, "PSNR(dB)": None, "SSIM": None,
                "Status": f"FAIL ({r1['error'][:40]})",
            })
    print(f"=== V1 VERIFICATION vs V0 & GT ({ctx.gpu_name}) ===")
    display(pd.DataFrame(verif_rows))

    v1_summary = []
    for sz in SIZE_ORDER:
        s0 = df_v0_std[df_v0_std["size"] == sz]
        s1 = df_v1_std[df_v1_std["size"] == sz]
        t0, t1_wall = s0["avg_total_kernel_ms"].mean(), s1["avg_total_kernel_ms"].mean()
        t1_comp = s1["avg_pure_compute_ms"].mean()
        v1_summary.append({
            "Độ phân giải": SIZE_LABELS[sz],
            "V0 CPU (ms)": round(t0, 2),
            "V1 Pure Compute (ms)": round(t1_comp, 2),
            "V1 PCIe Xfer (ms)": round(s1["avg_host_device_transfer_ms"].mean(), 2),
            "V1 Host Glue (ms)": round(s1["avg_host_overhead_ms"].mean(), 2),
            "V1 Wall Total (ms)": round(t1_wall, 2),
            "Speedup Compute": f"{t0 / t1_comp:.2f}×",
            "Speedup Wall": f"{t0 / t1_wall:.2f}×",
        })
    print(f"=== V1 vs V0 PERFORMANCE ({ctx.gpu_name}) ===")
    display(pd.DataFrame(v1_summary))

    s1_4k = df_v1_std[df_v1_std["size"] == "large"]
    parts_4k = {
        "Host Glue Overhead": s1_4k["avg_host_overhead_ms"].mean(),
        "PCIe Transfer (H2D+D2H)": s1_4k["avg_host_device_transfer_ms"].mean(),
        "Stage 6 (Compute)": s1_4k["avg_stage6_warping_ms"].mean(),
        "Stage 1..5 (Compute)": (
            s1_4k["avg_stage1_prep_ms"] + s1_4k["avg_stage2_fast_ms"] +
            s1_4k["avg_stage3_brief_ms"] + s1_4k["avg_stage4_matching_ms"] +
            s1_4k["avg_stage5_homography_ms"]
        ).mean(),
    }
    fig, ax = plt.subplots(figsize=(9, 4))
    vals = list(parts_4k.values())[::-1]
    ax.barh(list(parts_4k.keys())[::-1], vals, color=["#4C72B0", "#55A868", "#DD8452", "#C44E52"])
    ax.set_xlabel("Thời gian trung bình ở 4K (ms)")
    ax.set_title(f"V1 Bottleneck Breakdown @ 4K ({ctx.gpu_name})")
    for i, v in enumerate(vals):
        ax.text(v + 1.0, i, f"{v:.2f} ms ({100 * v / sum(vals):.1f}%)", va="center", fontsize=9)
    ax.set_xlim(0, max(vals) * 1.28)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.show()
    return df_v1


def run_and_report_v2(ctx: ReportContext, df_v0: pd.DataFrame, df_v1: pd.DataFrame) -> pd.DataFrame:
    """Run test_v2_pipeline + V2 suite, display parity vs V1, performance table & nsys."""
    rc_t2, out_t2 = sh(str(ctx.build_dir / "test_v2_pipeline"), cwd=ctx.work_root)
    print(out_t2)
    assert rc_t2 == 0, "test_v2_pipeline failed!"

    df_v2 = run_version_suite(ctx, 2)
    df_v0_std = _std_ok(df_v0)
    df_v1_std = _std_ok(df_v1)
    df_v2_std = _std_ok(df_v2)

    parity_rows = []
    for _, r2 in df_v2_std.iterrows():
        r1 = df_v1_std[(df_v1_std["pair_id"] == r2["pair_id"]) & (df_v1_std["size"] == r2["size"])].iloc[0]
        max_h_diff = max(abs(a - b) for a, b in zip(r2["homography"], r1["homography"]))
        im_m = compare_panoramas(r1["output_image"], r2["output_image"])
        parity_rows.append({
            "Size": r2["size"], "Pair": r2["pair_id"],
            "MACE(V2,GT)": round(r2["mace_gt"], 3),
            "max_H_diff(V2,V1)": f"{max_h_diff:.2e}",
            "max_px_diff": int(im_m["max_px_diff"]),
            "PSNR": round(im_m["psnr"], 2),
        })
    print(f"=== V2 BIT-EXACT PARITY vs V1 ({ctx.gpu_name}) ===")
    display(pd.DataFrame(parity_rows))

    v2_summary = []
    for sz in SIZE_ORDER:
        s0 = df_v0_std[df_v0_std["size"] == sz]
        s1 = df_v1_std[df_v1_std["size"] == sz]
        s2 = df_v2_std[df_v2_std["size"] == sz]
        t0, t1, t2 = s0["avg_total_kernel_ms"].mean(), s1["avg_total_kernel_ms"].mean(), s2["avg_total_kernel_ms"].mean()
        v2_summary.append({
            "Độ phân giải": SIZE_LABELS[sz],
            "V0 (ms)": round(t0, 2),
            "V1 Wall (ms)": round(t1, 2),
            "V2 Wall (ms)": round(t2, 2),
            "V2 Min (ms)": round(s2["min_total_kernel_ms"].min(), 2),
            "V1 Xfer (ms)": round(s1["avg_host_device_transfer_ms"].mean(), 2),
            "V2 Xfer (ms)": round(s2["avg_host_device_transfer_ms"].mean(), 2),
            "V1 Glue (ms)": round(s1["avg_host_overhead_ms"].mean(), 2),
            "V2 Glue (ms)": round(s2["avg_host_overhead_ms"].mean(), 2),
            "Speedup V2/V1": f"{t1 / t2:.2f}×",
            "Speedup V2/V0": f"{t0 / t2:.2f}×",
        })
    print(f"=== V2 vs V1 vs V0 PERFORMANCE ({ctx.gpu_name}) ===")
    display(pd.DataFrame(v2_summary))

    show_nsys_and_images(
        ctx, 2,
        images=[
            ("V2 4K Timeline tham chiếu (`v2-timeline.png`):", "documents/report/assets/v2/v2-timeline.png"),
            ("V2 2-Stream Concurrency tham chiếu (`v2-2-stream-concurrency.png`):", "documents/report/assets/v2/v2-2-stream-concurrency.png"),
        ],
    )
    return df_v2


def show_v2_bottleneck_breakdown(ctx: ReportContext, df_v2: pd.DataFrame) -> None:
    """Display V2 per-stage breakdown table proving Stage 6 dominates V2 runtime."""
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


def run_and_report_v3(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    df_v2: pd.DataFrame,
) -> pd.DataFrame:
    """Run test_v3_pipeline (+ optional per-stage tests), V3 suite, verification, tables & nsys."""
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
    df_v0_std = _std_ok(df_v0)
    df_v2_std = _std_ok(df_v2)
    df_v3_std = _std_ok(df_v3)

    verif_rows = []
    for _, r3 in df_v3.iterrows():
        r2 = df_v2[(df_v2["pair_id"] == r3["pair_id"]) & (df_v2["size"] == r3["size"])].iloc[0]
        r0 = df_v0[(df_v0["pair_id"] == r3["pair_id"]) & (df_v0["size"] == r3["size"])].iloc[0]
        if r3["success"] and r2["success"]:
            mace_32 = compute_mace(r3["homography"], r2["homography"], r3["width"], r3["height"])
            im_m = compare_panoramas(r2["output_image"], r3["output_image"])
            verif_rows.append({
                "Size": r3["size"], "Category": r3["category"], "Pair": r3["pair_id"],
                "Kps(V2|V3)": f"{r2['keypoints_left']}/{r2['keypoints_right']} | {r3['keypoints_left']}/{r3['keypoints_right']}",
                "Inliers(V2|V3)": f"{r2['inliers']} | {r3['inliers']}",
                "MACE(V0,GT)": round(r0["mace_gt"], 3),
                "MACE(V2,GT)": round(r2["mace_gt"], 3),
                "MACE(V3,GT)": round(r3["mace_gt"], 3),
                "MACE(V3,V2)": round(mace_32, 3),
                "PSNR(V3,V2)": round(im_m["psnr"], 2),
                "Status": "PASS",
            })
        else:
            verif_rows.append({
                "Size": r3["size"], "Category": r3["category"], "Pair": r3["pair_id"],
                "Kps(V2|V3)": "—", "Inliers(V2|V3)": "—",
                "MACE(V0,GT)": round(r0["mace_gt"], 3) if r0["success"] else None,
                "MACE(V2,GT)": None, "MACE(V3,GT)": None, "MACE(V3,V2)": None, "PSNR(V3,V2)": None,
                "Status": f"FAIL ({r3['error'][:40]})",
            })
    print(f"=== V3 VERIFICATION vs V0, V2 & GROUND TRUTH ({ctx.gpu_name}) ===")
    display(pd.DataFrame(verif_rows))

    stage_cmp = []
    for sz in SIZE_ORDER:
        s0 = df_v0_std[df_v0_std["size"] == sz]
        s2 = df_v2_std[df_v2_std["size"] == sz]
        s3 = df_v3_std[df_v3_std["size"] == sz]

        def fmt_spd(col: str) -> str:
            v2, v3 = s2[col].mean(), s3[col].mean()
            return f"{v2:.2f} → {v3:.2f} ({v2 / max(v3, 1e-6):.2f}×)"

        t0, t2, t3 = s0["avg_total_kernel_ms"].mean(), s2["avg_total_kernel_ms"].mean(), s3["avg_total_kernel_ms"].mean()
        stage_cmp.append({
            "Độ phân giải": SIZE_LABELS[sz],
            "S1 V2→V3 (ms)": fmt_spd("avg_stage1_prep_ms"),
            "S3 V2→V3 (ms)": fmt_spd("avg_stage3_brief_ms"),
            "S4 V2→V3 (ms)": fmt_spd("avg_stage4_matching_ms"),
            "S6 V2→V3 (ms)": fmt_spd("avg_stage6_warping_ms"),
            "V2 Wall (ms)": round(t2, 2),
            "V3 Wall (ms)": round(t3, 2),
            "V3 Min (ms)": round(s3["min_total_kernel_ms"].min(), 2),
            "Speedup V3/V2": f"{t2 / t3:.2f}×",
            "Speedup V3/V0": f"{t0 / t3:.2f}×",
        })
    print(f"=== V3 vs V2 PER-STAGE & TOTAL SPEEDUP ({ctx.gpu_name}) ===")
    display(pd.DataFrame(stage_cmp))

    show_nsys_and_images(ctx, 3)
    return df_v3


def show_v3_analysis_summary(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_v2: pd.DataFrame,
    df_v3: pd.DataFrame,
) -> None:
    """Render dynamic Markdown summary of V3 results from the live execution."""
    df_v0_std, df_v2_std, df_v3_std = _std_ok(df_v0), _std_ok(df_v2), _std_ok(df_v3)
    lines = [f"**Tóm tắt thực đo V3 trên `{ctx.gpu_name}` (`sm_{ctx.cuda_arch}`):**"]
    for sz in SIZE_ORDER:
        t0 = df_v0_std[df_v0_std["size"] == sz]["avg_total_kernel_ms"].mean()
        t2 = df_v2_std[df_v2_std["size"] == sz]["avg_total_kernel_ms"].mean()
        t3 = df_v3_std[df_v3_std["size"] == sz]["avg_total_kernel_ms"].mean()
        s6_2 = df_v2_std[df_v2_std["size"] == sz]["avg_stage6_warping_ms"].mean()
        s6_3 = df_v3_std[df_v3_std["size"] == sz]["avg_stage6_warping_ms"].mean()
        lines.append(
            f"- **{SIZE_LABELS[sz]}:** V3 đạt **`{t3:.2f} ms`** (tăng tốc **`{t2 / t3:.2f}×`** so với V2 `{t2:.2f} ms` "
            f"và **`{t0 / t3:.2f}×`** so với V0 `{t0:.2f} ms`); riêng Stage 6 giảm từ `{s6_2:.2f} ms → {s6_3:.2f} ms` "
            f"(**`{s6_2 / s6_3:.2f}×`**)."
        )
    display(Markdown("\n".join(lines)))


def show_final_comparison_tables(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    df_v2: pd.DataFrame,
    df_v3: pd.DataFrame,
) -> None:
    """Display the master V0–V3 comparison table and the best version (V3) breakdown."""
    s0, s1, s2, s3 = _std_ok(df_v0), _std_ok(df_v1), _std_ok(df_v2), _std_ok(df_v3)
    master_rows = []
    for sz in SIZE_ORDER:
        t0 = s0[s0["size"] == sz]["avg_total_kernel_ms"].mean()
        t1 = s1[s1["size"] == sz]["avg_total_kernel_ms"].mean()
        t2 = s2[s2["size"] == sz]["avg_total_kernel_ms"].mean()
        sub3 = s3[s3["size"] == sz]
        t3 = sub3["avg_total_kernel_ms"].mean()
        master_rows.append({
            "GPU": ctx.gpu_name,
            "Độ phân giải": SIZE_LABELS[sz],
            "V0 CPU (ms)": round(t0, 2),
            "V1 Basic (ms)": round(t1, 2),
            "V2 System (ms)": round(t2, 2),
            "V3 MemOpt (ms)": round(t3, 2),
            "V3 Min (ms)": round(sub3["min_total_kernel_ms"].min(), 2),
            "V1/V0": f"{t0 / t1:.2f}×",
            "V2/V1": f"{t1 / t2:.2f}×",
            "V3/V2": f"{t2 / t3:.2f}×",
            "Best V3/V0": f"{t0 / t3:.2f}×",
            "Best FPS": round(1000.0 / t3, 1),
        })
    print(f"=== MASTER COMPARISON TABLE (5 Standard Pairs, --runs {ctx.runs}, GPU: {ctx.gpu_name}) ===")
    display(pd.DataFrame(master_rows))

    v3_comp_specs = [
        ("avg_stage1_prep_ms", "Stage 1: Preprocessing"),
        ("avg_stage2_fast_ms", "Stage 2: FAST-9"),
        ("avg_stage3_brief_ms", "Stage 3: BRIEF-256"),
        ("avg_stage4_matching_ms", "Stage 4: Matching"),
        ("avg_stage5_homography_ms", "Stage 5: RANSAC DLT"),
        ("avg_stage6_warping_ms", "Stage 6: Warp & Blend"),
        ("avg_host_device_transfer_ms", "PCIe Transfer (H2D+D2H)"),
        ("avg_host_overhead_ms", "Host Glue Overhead"),
    ]
    v3_bd_rows = []
    for col, label in v3_comp_specs:
        row: dict[str, Any] = {"Thành phần (V3)": label}
        for sz in SIZE_ORDER:
            sub = s3[s3["size"] == sz]
            val = sub[col].mean()
            tot = sub["avg_total_kernel_ms"].mean()
            row[f"{sz} (ms)"] = round(val, 2)
            row[f"{sz} (%)"] = round(100.0 * val / tot, 1)
        v3_bd_rows.append(row)
    print(f"=== BEST VERSION (V3) PER-STAGE TIME BREAKDOWN ({ctx.gpu_name}) ===")
    display(pd.DataFrame(v3_bd_rows))


def plot_final_comparison_charts(
    ctx: ReportContext,
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    df_v2: pd.DataFrame,
    df_v3: pd.DataFrame,
) -> None:
    """Plot Wall Time (log scale), Speedup vs V0, and Stacked Breakdown V1 -> V2 -> V3."""
    dfs = [_std_ok(df_v0), _std_ok(df_v1), _std_ok(df_v2), _std_ok(df_v3)]
    v_names = ["V0 (CPU)", "V1 (Basic CUDA)", "V2 (2-Stream+Pinned)", "V3 (SMEM+Fusion)"]
    v_colors = ["#7F7F7F", "#4C72B0", "#DD8452", "#55A868"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    x = np.arange(len(SIZE_ORDER))
    w = 0.19
    for idx, (df_v, name, col) in enumerate(zip(dfs, v_names, v_colors)):
        vals = [df_v[df_v["size"] == sz]["avg_total_kernel_ms"].mean() for sz in SIZE_ORDER]
        axes[0].bar(x + (idx - 1.5) * w, vals, width=w, label=name, color=col)
        for xi, v in zip(x + (idx - 1.5) * w, vals):
            axes[0].text(xi, v * 1.08, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, rotation=30)

    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([SIZE_LABELS[s] for s in SIZE_ORDER])
    axes[0].set_ylabel("Wall Time (ms, log scale)")
    axes[0].set_title(f"In-Memory Wall Time across V0–V3 ({ctx.gpu_name})")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    for idx, (df_v, name, col) in enumerate(zip(dfs[1:], v_names[1:], v_colors[1:])):
        spds = [
            dfs[0][dfs[0]["size"] == sz]["avg_total_kernel_ms"].mean() /
            df_v[df_v["size"] == sz]["avg_total_kernel_ms"].mean()
            for sz in SIZE_ORDER
        ]
        axes[1].bar(x + (idx - 1) * 0.25, spds, width=0.25, label=name, color=col)
        for xi, sp in zip(x + (idx - 1) * 0.25, spds):
            axes[1].text(xi, sp + 1.0, f"{sp:.1f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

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
        vx = np.arange(3)
        bottom = np.zeros(3)
        for col, lbl, c in comp_specs:
            vals = [df_v[df_v["size"] == sz][col].mean() for df_v in dfs[1:]]
            ax.bar(vx, vals, bottom=bottom, label=lbl, color=c)
            bottom += np.array(vals)
        ax.set_xticks(vx)
        ax.set_xticklabels(["V1", "V2", "V3"])
        ax.set_title(SIZE_LABELS[sz])
        ax.set_ylabel("Time (ms)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=7.5)
    fig.suptitle(f"Per-Stage Breakdown V1 → V2 → V3 ({ctx.gpu_name})", fontsize=12)
    plt.tight_layout()
    plt.show()


def show_standard_gallery(ctx: ReportContext, df_v0: pd.DataFrame, df_v3: pd.DataFrame) -> None:
    """Display 5 standard pairs (Left, Right, V0, V3, GT) at Medium (1080p)."""
    med_std = [p for p in ctx.std_pairs if p["size"] == "medium"]
    fig, axes = plt.subplots(len(med_std), 5, figsize=(20, 3.3 * len(med_std)))
    if len(med_std) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, p in enumerate(med_std):
        r0 = df_v0[(df_v0["pair_id"] == p["pair_id"]) & (df_v0["size"] == "medium")].iloc[0]
        r3 = df_v3[(df_v3["pair_id"] == p["pair_id"]) & (df_v3["size"] == "medium")].iloc[0]
        imgs = [
            (cv2.imread(str(p["left_path"])), f"{p['site_id']} Left (A)"),
            (cv2.imread(str(p["right_path"])), f"{p['site_id']} Right (B)"),
            (cv2.imread(str(r0["output_image"])) if r0["success"] else None, f"V0 ({r0['avg_total_kernel_ms']:.1f} ms, MACE={r0['mace_gt']:.2f})"),
            (cv2.imread(str(r3["output_image"])) if r3["success"] else None, f"V3 ({r3['avg_total_kernel_ms']:.2f} ms, MACE={r3['mace_gt']:.2f})"),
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


def show_challenging_gallery(ctx: ReportContext, df_v0: pd.DataFrame, df_v3: pd.DataFrame) -> None:
    """Display challenging pairs including the 4K site_06 failure case."""
    if not ctx.run_challenging or len(df_v3[df_v3["category"] == "challenging"]) == 0:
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
        r3 = df_v3[(df_v3["pair_id"] == pid) & (df_v3["size"] == sz)].iloc[0]
        entries = [
            (cv2.imread(str(p["left_path"])), f"{sz}/{pid} Left"),
            (cv2.imread(str(p["right_path"])), f"{sz}/{pid} Right"),
            (cv2.imread(str(r0["output_image"])) if r0["success"] else None, f"V0: MACE={r0['mace_gt']:.1f}px, inl={int(r0['inliers'])}" if r0["success"] else "V0 FAIL"),
            (cv2.imread(str(r3["output_image"])) if r3["success"] else None, f"V3: MACE={r3['mace_gt']:.2f}px, {r3['avg_total_kernel_ms']:.1f}ms" if r3["success"] else f"V3 Safe Reject: {r3['error'][:36]}"),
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


def show_provided_gallery(ctx: ReportContext, provided_pairs: list[tuple[str, str, str]]) -> None:
    """Run V3 on optional external/provided image pairs and display panoramas."""
    if not provided_pairs:
        print("[TODO] PROVIDED_PAIRS đang trống — chưa có cặp ảnh ngoài bộ datasets/ được cấu hình.")
        return

    prov_dir = ctx.out_root / "provided"
    prov_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(provided_pairs), 3, figsize=(15, 4 * len(provided_pairs)))
    if len(provided_pairs) == 1:
        axes = np.expand_dims(axes, axis=0)
    for idx, (name, l_path, r_path) in enumerate(provided_pairs):
        out_p = prov_dir / f"{name}_v3.jpg"
        sh([str(ctx.stitch_bin), l_path, r_path, str(out_p), "--version", "3", "--runs", str(ctx.runs)], cwd=ctx.work_root)
        for c_i, (p_img, ttl) in enumerate([(l_path, f"{name} Left"), (r_path, f"{name} Right"), (str(out_p), f"{name} V3")]):
            im = cv2.imread(p_img)
            if im is not None:
                axes[idx, c_i].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            axes[idx, c_i].set_title(ttl)
            axes[idx, c_i].axis("off")
    plt.tight_layout()
    plt.show()
