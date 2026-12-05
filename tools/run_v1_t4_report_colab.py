#!/usr/bin/env python3
"""
End-to-end automated execution, verification, benchmarking, and analysis script
for Issue #24 ([Report][V1] on Google Colab NVIDIA Tesla T4 sm_75).

Designed to be executed on a Google Colab T4 VM via:
    colab exec -s v1-t4-report -f tools/run_v1_t4_report_colab.py --timeout 0
"""
from __future__ import annotations

import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

REPO_URL = "https://github.com/Taylor3691/parallel-programing.git"
REPO_BRANCH = "main"
WORK_ROOT = Path("/content/parallel-programing")
BUILD_DIR_NAME = "build-t4"
OUT_REL = Path("output/report_t4_v1")
BUNDLE_PATH = Path("/content/report_t4_v1_bundle.tar.gz")
RUNS = 5


def log(msg: str) -> None:
    print(msg, flush=True)


def run_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    log(f"$ {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        for line in proc.stdout.rstrip().splitlines():
            log(f"  {line}")
    if proc.stderr:
        for line in proc.stderr.rstrip().splitlines():
            log(f"  [stderr] {line}")
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit={proc.returncode}): {' '.join(cmd)}")
    return proc


def capture_out(cmd: list[str], cwd: Path | None = None) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, out.strip()


def step1_hardware_check() -> tuple[dict[str, Any], str]:
    log("\n=== STEP 1: HARDWARE CHECK & CAPTURE ===")

    rc_q, gpu_csv = capture_out([
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,compute_cap,pci.bus_id",
        "--format=csv,noheader",
    ])
    if rc_q != 0 or not gpu_csv:
        raise RuntimeError(f"nvidia-smi failed: {gpu_csv}")

    first_gpu = gpu_csv.splitlines()[0]
    parts = [p.strip() for p in first_gpu.split(",")]
    gpu_name = parts[0] if len(parts) > 0 else ""
    driver_ver = parts[1] if len(parts) > 1 else ""
    vram_total = parts[2] if len(parts) > 2 else ""
    compute_cap = parts[3] if len(parts) > 3 else ""
    pci_bus = parts[4] if len(parts) > 4 else ""

    if "T4" not in gpu_name:
        raise RuntimeError(f"Expected NVIDIA Tesla T4, got: '{gpu_name}' (compute_cap={compute_cap})")

    _, nvsmi_full = capture_out(["nvidia-smi"])
    _, nvcc_out = capture_out(["nvcc", "--version"])
    _, lscpu_out = capture_out(["lscpu"])
    _, os_rel = capture_out(["cat", "/etc/os-release"])
    _, cmake_out = capture_out(["cmake", "--version"])
    _, gxx_out = capture_out(["g++", "--version"])

    hw_txt = (
        f"=== nvidia-smi --query-gpu ===\n{gpu_csv}\n\n"
        f"=== nvidia-smi ===\n{nvsmi_full}\n\n"
        f"=== nvcc --version ===\n{nvcc_out}\n\n"
        f"=== lscpu ===\n{lscpu_out}\n\n"
        f"=== /etc/os-release ===\n{os_rel}\n\n"
        f"=== cmake --version ===\n{cmake_out}\n\n"
        f"=== g++ --version ===\n{gxx_out}\n"
    )

    hw_json = {
        "gpu_name": gpu_name,
        "driver_version": driver_ver,
        "vram_total": vram_total,
        "compute_cap": compute_cap,
        "pci_bus_id": pci_bus,
        "nvcc_version": nvcc_out,
        "lscpu": lscpu_out,
        "os_release": os_rel,
        "cmake_version": cmake_out.splitlines()[0] if cmake_out else "",
        "gxx_version": gxx_out.splitlines()[0] if gxx_out else "",
        "python_version": platform.python_version(),
    }
    log(f"Verified GPU: {gpu_name} | VRAM: {vram_total} | CC: {compute_cap} | Driver: {driver_ver}")
    return hw_json, hw_txt


def step2_repo_and_dataset(out_root: Path, hw_json: dict[str, Any], hw_txt: str) -> str:
    log("\n=== STEP 2: REPO SETUP & DATASET CHECKSUM VERIFICATION ===")
    if (WORK_ROOT / ".git").is_dir():
        run_cmd(["git", "-C", str(WORK_ROOT), "fetch", "origin", REPO_BRANCH])
        run_cmd(["git", "-C", str(WORK_ROOT), "checkout", REPO_BRANCH])
        run_cmd(["git", "-C", str(WORK_ROOT), "pull", "origin", REPO_BRANCH])
    else:
        if WORK_ROOT.exists():
            shutil.rmtree(WORK_ROOT)
        run_cmd(["git", "clone", "--branch", REPO_BRANCH, REPO_URL, str(WORK_ROOT)])

    out_root.mkdir(parents=True, exist_ok=True)
    _, commit_sha = capture_out(["git", "-C", str(WORK_ROOT), "rev-parse", "HEAD"])
    log(f"Repo HEAD: {commit_sha}")

    if shutil.which("ninja") is None:
        run_cmd(["apt-get", "update", "-qq"])
        run_cmd(["apt-get", "install", "-y", "-qq", "ninja-build"])

    # Verify binary image checksums (.jpg) strictly; JSON/text files may have LF/CRLF normalized by git
    chk_proc = run_cmd(["sha256sum", "-c", "checksums.sha256"], cwd=WORK_ROOT / "datasets", check=False)
    failed_non_json = [
        line for line in (chk_proc.stdout or "").splitlines()
        if line.endswith(": FAILED") and not line.split(":")[0].endswith((".json", ".csv", ".md"))
    ]
    if failed_non_json:
        raise RuntimeError(f"Image checksum verification failed: {failed_non_json}")
    log("All binary image checksums in datasets/checksums.sha256 verified OK.")

    # Save hardware & commit info into out_root
    (out_root / "hardware_info.txt").write_text(hw_txt, encoding="utf-8")
    hw_json["git_branch"] = REPO_BRANCH
    hw_json["git_commit"] = commit_sha
    (out_root / "hardware_info.json").write_text(
        json.dumps(hw_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return commit_sha


def step3_build_sm75() -> Path:
    log("\n=== STEP 3: CMAKE CONFIGURE & RELEASE BUILD (sm_75) ===")
    build_dir = WORK_ROOT / BUILD_DIR_NAME
    run_cmd(
        [
            "cmake", "-S", ".", "-B", BUILD_DIR_NAME,
            "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CUDA_ARCHITECTURES=75",
        ],
        cwd=WORK_ROOT,
    )
    targets = [
        "stitch",
        "test_cuda_foundation",
        "test_benchmark",
        "test_v1_stage1",
        "test_v1_stage2",
        "test_v1_stage3",
        "test_v1_stage4",
        "test_v1_stage5",
        "test_v1_stage6",
    ]
    run_cmd(["cmake", "--build", BUILD_DIR_NAME, "--target", *targets, "-j"], cwd=WORK_ROOT)
    return build_dir


def step4_run_tests(build_dir: Path, out_root: Path) -> list[dict[str, Any]]:
    log("\n=== STEP 4: RUN ALL 8 CUDA & PIPELINE TESTS ===")
    test_names = [
        "test_cuda_foundation",
        "test_benchmark",
        "test_v1_stage1",
        "test_v1_stage2",
        "test_v1_stage3",
        "test_v1_stage4",
        "test_v1_stage5",
        "test_v1_stage6",
    ]
    results: list[dict[str, Any]] = []
    log_chunks: list[str] = []

    for name in test_names:
        exe = build_dir / name
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(exe)],
            cwd=str(WORK_ROOT),
            capture_output=True,
            text=True,
        )
        elapsed_s = time.perf_counter() - t0
        passed = proc.returncode == 0
        results.append({
            "name": name,
            "returncode": proc.returncode,
            "passed": passed,
            "elapsed_s": round(elapsed_s, 3),
        })
        log_chunks.append(
            f"==================== {name} (exit={proc.returncode}, {elapsed_s:.2f}s) ====================\n"
            f"{proc.stdout}\n{proc.stderr}\n"
        )
        log(f"  [{'PASS' if passed else 'FAIL'}] {name} ({elapsed_s:.2f}s, exit={proc.returncode})")

    (out_root / "test_results.log").write_text("\n".join(log_chunks), encoding="utf-8")
    (out_root / "test_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    failed = [r["name"] for r in results if not r["passed"]]
    if failed:
        raise RuntimeError(f"Unit tests failed on Tesla T4: {failed}")
    return results


def step5_benchmark_v0_v1(build_dir: Path, out_root: Path) -> None:
    log("\n=== STEP 5: SYNCHRONIZED BENCHMARK V0 vs V1 (--runs 5) ===")
    stitch_bin = build_dir / "stitch"
    datasets_dir = WORK_ROOT / "datasets"
    meta_path = datasets_dir / "metadata.csv"

    with meta_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    size_order = {"small": 0, "medium": 1, "large": 2}
    cat_order = {"standard": 0, "challenging": 1}
    rows.sort(key=lambda r: (size_order.get(r["size"], 9), cat_order.get(r["category"], 9), r["pair_id"]))

    t0_all = time.perf_counter()
    for version in (0, 1):
        vtag = f"v{version}"
        log(f"\n--- Running {vtag.upper()} ({len(rows)} pairs, --runs {RUNS}) ---")
        for idx, row in enumerate(rows, start=1):
            size = row["size"]
            category = row["category"]
            pair_id = row["pair_id"]
            res_str = row["resolution"]
            left_path = datasets_dir / row["left_image"]
            right_path = datasets_dir / row["right_image"]

            out_dir = out_root / vtag / size / category
            out_dir.mkdir(parents=True, exist_ok=True)
            out_img = out_dir / f"{pair_id}_{vtag}_{res_str}.jpg"
            out_json = out_img.with_suffix(".json")

            cmd = [
                str(stitch_bin),
                str(left_path),
                str(right_path),
                str(out_img),
                "--version",
                str(version),
                "--runs",
                str(RUNS),
            ]
            t_start = time.perf_counter()
            proc = subprocess.run(cmd, cwd=str(WORK_ROOT), capture_output=True, text=True)
            elapsed_s = time.perf_counter() - t_start

            if proc.returncode != 0 or not out_json.is_file():
                err_tail = (proc.stderr or proc.stdout).strip()[-400:]
                log(f"[{idx:02d}/{len(rows)}] FAILED {vtag.upper()} {size:6s} {category:11s} {pair_id}: {err_tail}")
                fail_rec = {
                    "version": version,
                    "status": "failed",
                    "pair_id": pair_id,
                    "size": size,
                    "category": category,
                    "resolution": res_str,
                    "returncode": proc.returncode,
                    "error": err_tail,
                }
                out_json.with_name(f"{pair_id}_{vtag}_{res_str}_FAILED.json").write_text(
                    json.dumps(fail_rec, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                if category == "standard":
                    raise RuntimeError(f"Standard pair failed: {vtag} {size} {pair_id}: {err_tail}")
                continue

            data = json.loads(out_json.read_text(encoding="utf-8"))
            avg = data["avg"]
            comp = sum(
                avg[k] for k in (
                    "stage1_prep_ms", "stage2_fast_ms", "stage3_brief_ms",
                    "stage4_matching_ms", "stage5_homography_ms", "stage6_warping_ms",
                )
            )
            xfer = avg.get("host_device_transfer_ms", 0.0)
            oh = avg.get("host_overhead_ms", 0.0)
            wall = avg["total_kernel_ms"]
            log(
                f"[{idx:02d}/{len(rows)}] {vtag.upper()} {size:6s} {category:11s} {pair_id} "
                f"comp={comp:7.2f}ms xfer={xfer:5.2f}ms oh={oh:6.2f}ms wall={wall:7.2f}ms "
                f"inliers={data['inliers']}/{data['raw_matches']} ({elapsed_s:.1f}s)"
            )

    log(f"All benchmark runs finished in {time.perf_counter() - t0_all:.1f}s.")


def step6_nsys_profile(build_dir: Path, out_root: Path) -> None:
    log("\n=== STEP 6: NSIGHT SYSTEMS PROFILING (4K V1) ===")
    nsys_bin = shutil.which("nsys") or ("/usr/local/cuda/bin/nsys" if Path("/usr/local/cuda/bin/nsys").is_file() else None)
    summary_path = out_root / "nsys_v1_4k_summary.txt"
    if nsys_bin is None:
        summary_path.write_text("nsys not found on this VM.\n", encoding="utf-8")
        log("nsys not found; skipping profiling.")
        return

    stitch_bin = build_dir / "stitch"
    left_img = WORK_ROOT / "datasets/processed/large/standard/site_01_pair_01_left_3840x2160.jpg"
    right_img = WORK_ROOT / "datasets/processed/large/standard/site_01_pair_01_right_3840x2160.jpg"
    tmp_out = out_root / "nsys_tmp.jpg"
    rep_prefix = out_root / "nsys_v1_4k"

    proc = subprocess.run(
        [
            nsys_bin, "profile", "--stats=true", "--force-overwrite=true",
            "-o", str(rep_prefix),
            str(stitch_bin), str(left_img), str(right_img), str(tmp_out),
            "--version", "1", "--runs", "2",
        ],
        cwd=str(WORK_ROOT),
        capture_output=True,
        text=True,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    summary_path.write_text(combined, encoding="utf-8")
    log(f"nsys exited with code {proc.returncode}; saved summary to {summary_path}")


def _load_records_with_minmax(
    bench_root: Path,
    version_tag: str,
    datasets_dir: Path,
    vb: Any,
) -> pd.DataFrame:
    meta = pd.read_csv(datasets_dir / "metadata.csv", encoding="utf-8-sig")
    meta_map = {(str(r["pair_id"]), str(r["size"])): r for _, r in meta.iterrows()}

    ver_dir = bench_root / version_tag
    rows: list[dict[str, Any]] = []
    for json_path in sorted(ver_dir.rglob("*.json")):
        if json_path.name.endswith("_FAILED.json"):
            continue
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if data.get("status") == "failed":
            continue

        size = json_path.parent.parent.name
        category = json_path.parent.name
        pair_id = json_path.stem.split(f"_{version_tag}_")[0]
        mrow = meta_map.get((pair_id, size))

        avg = data.get("avg", {})
        mn = data.get("min", {})
        mx = data.get("max", {})

        pure_compute_avg = sum(float(avg.get(k, 0.0)) for k, _, _, _ in vb.STAGE_SPECS)
        pure_compute_min = sum(float(mn.get(k, 0.0)) for k, _, _, _ in vb.STAGE_SPECS)
        pure_compute_max = sum(float(mx.get(k, 0.0)) for k, _, _, _ in vb.STAGE_SPECS)
        xfer_avg = float(avg.get("host_device_transfer_ms", 0.0))
        host_oh_avg = float(avg.get("host_overhead_ms", 0.0))
        wall_avg = float(avg.get("total_kernel_ms", pure_compute_avg + xfer_avg + host_oh_avg))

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
            "pure_compute_ms": pure_compute_avg,
            "min_pure_compute_ms": pure_compute_min,
            "max_pure_compute_ms": pure_compute_max,
            "gpu_plus_xfer_ms": pure_compute_avg + xfer_avg,
            "wall_pipeline_ms": wall_avg,
            "output_image": str(json_path.with_suffix(".jpg")),
            "output_json": str(json_path),
        }
        for key in vb.ALL_TIMING_KEYS:
            rec[key] = float(avg.get(key, 0.0))
            rec[f"min_{key}"] = float(mn.get(key, 0.0))
            rec[f"max_{key}"] = float(mx.get(key, 0.0))
        rows.append(rec)

    df = pd.DataFrame(rows)
    if not df.empty:
        size_rank = {"small": 0, "medium": 1, "large": 2}
        cat_rank = {"standard": 0, "challenging": 1}
        df["_sr"] = df["size"].map(size_rank)
        df["_cr"] = df["category"].map(cat_rank)
        df = df.sort_values(["_sr", "_cr", "pair_id"]).drop(columns=["_sr", "_cr"]).reset_index(drop=True)
    return df


def _compute_correctness_with_maxdiff(
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    datasets_dir: Path,
    vb: Any,
) -> pd.DataFrame:
    corr_df = vb.verify_v1_against_v0(df_v0, df_v1, datasets_dir=datasets_dir)
    merged = df_v0.merge(
        df_v1,
        on=["pair_id", "size", "category", "resolution", "width", "height"],
        suffixes=("_v0", "_v1"),
    )
    extra_map: dict[tuple[str, str], dict[str, Any]] = {}
    for _, r in merged.iterrows():
        w = int(r["width"])
        h = int(r["height"])
        h0 = np.array(r["homography_v0"], dtype=np.float64).reshape(3, 3)
        h1 = np.array(r["homography_v1"], dtype=np.float64).reshape(3, 3)
        max_px_diff = np.nan
        img0 = Path(r["output_image_v0"])
        img1 = Path(r["output_image_v1"])
        if img0.is_file() and img1.is_file():
            with Image.open(img0) as im0, Image.open(img1) as im1:
                arr0 = np.array(im0.convert("RGB"))
                arr1 = np.array(im1.convert("RGB"))
            c0, c1 = vb._align_panoramas_in_frame_a(arr0, arr1, h0, h1, w, h)
            max_px_diff = int(np.max(np.abs(c0.astype(np.int16) - c1.astype(np.int16))))
        extra_map[(str(r["pair_id"]), str(r["size"]))] = {
            "avg_err_v0": round(float(r["avg_inlier_error_v0"]), 4),
            "avg_err_v1": round(float(r["avg_inlier_error_v1"]), 4),
            "pano_w_v0": int(r["panorama_w_v0"]),
            "pano_h_v0": int(r["panorama_h_v0"]),
            "pano_w_v1": int(r["panorama_w_v1"]),
            "pano_h_v1": int(r["panorama_h_v1"]),
            "max_px_diff": max_px_diff,
        }

    for col in ("avg_err_v0", "avg_err_v1", "pano_w_v0", "pano_h_v0", "pano_w_v1", "pano_h_v1", "max_px_diff"):
        corr_df[col] = [extra_map[(str(r["pair_id"]), str(r["size"]))][col] for _, r in corr_df.iterrows()]
    return corr_df


def _build_overall_minmax_table(
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    category: str | None,
    vb: Any,
) -> pd.DataFrame:
    sub0 = df_v0 if category is None else df_v0[df_v0["category"] == category]
    sub1 = df_v1 if category is None else df_v1[df_v1["category"] == category]
    rows: list[dict[str, Any]] = []
    for sz in vb.SIZE_ORDER:
        g0 = sub0[sub0["size"] == sz]
        g1 = sub1[sub1["size"] == sz]
        if g0.empty or g1.empty:
            continue
        v0_avg = float(g0["wall_pipeline_ms"].mean())
        v0_min = float(g0["min_total_kernel_ms"].mean())
        v0_max = float(g0["max_total_kernel_ms"].mean())
        v1_comp = float(g1["pure_compute_ms"].mean())
        v1_comp_min = float(g1["min_pure_compute_ms"].mean())
        v1_comp_max = float(g1["max_pure_compute_ms"].mean())
        v1_xfer = float(g1["host_device_transfer_ms"].mean())
        v1_xfer_min = float(g1["min_host_device_transfer_ms"].mean())
        v1_xfer_max = float(g1["max_host_device_transfer_ms"].mean())
        v1_gpu_xfer = float(g1["gpu_plus_xfer_ms"].mean())
        v1_oh = float(g1["host_overhead_ms"].mean())
        v1_oh_min = float(g1["min_host_overhead_ms"].mean())
        v1_oh_max = float(g1["max_host_overhead_ms"].mean())
        v1_wall = float(g1["wall_pipeline_ms"].mean())
        v1_wall_min = float(g1["min_total_kernel_ms"].mean())
        v1_wall_max = float(g1["max_total_kernel_ms"].mean())

        rows.append({
            "size": sz,
            "label": vb.SIZE_LABELS[sz],
            "pairs": len(g1),
            "v0_avg_ms": round(v0_avg, 2),
            "v0_min_ms": round(v0_min, 2),
            "v0_max_ms": round(v0_max, 2),
            "v1_pure_compute_avg_ms": round(v1_comp, 2),
            "v1_pure_compute_min_ms": round(v1_comp_min, 2),
            "v1_pure_compute_max_ms": round(v1_comp_max, 2),
            "v1_xfer_avg_ms": round(v1_xfer, 2),
            "v1_xfer_min_ms": round(v1_xfer_min, 2),
            "v1_xfer_max_ms": round(v1_xfer_max, 2),
            "v1_gpu_plus_xfer_ms": round(v1_gpu_xfer, 2),
            "v1_host_glue_avg_ms": round(v1_oh, 2),
            "v1_host_glue_min_ms": round(v1_oh_min, 2),
            "v1_host_glue_max_ms": round(v1_oh_max, 2),
            "v1_wall_avg_ms": round(v1_wall, 2),
            "v1_wall_min_ms": round(v1_wall_min, 2),
            "v1_wall_max_ms": round(v1_wall_max, 2),
            "speedup_compute": round(v0_avg / max(v1_comp, 1e-9), 2),
            "speedup_gpu_xfer": round(v0_avg / max(v1_gpu_xfer, 1e-9), 2),
            "speedup_wall": round(v0_avg / max(v1_wall, 1e-9), 2),
        })
    return pd.DataFrame(rows)


def _build_stage_minmax_table(
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    size: str,
    vb: Any,
) -> pd.DataFrame:
    sub0 = df_v0[(df_v0["size"] == size) & (df_v0["category"] == "standard")]
    sub1 = df_v1[(df_v1["size"] == size) & (df_v1["category"] == "standard")]
    v0_total = float(sub0["wall_pipeline_ms"].mean())
    v1_wall = float(sub1["wall_pipeline_ms"].mean())

    rows: list[dict[str, Any]] = []
    for st_key, xf_key, short_name, full_name in vb.STAGE_SPECS:
        t0 = float(sub0[st_key].mean())
        t0_min = float(sub0[f"min_{st_key}"].mean())
        t0_max = float(sub0[f"max_{st_key}"].mean())
        t1_c = float(sub1[st_key].mean())
        t1_c_min = float(sub1[f"min_{st_key}"].mean())
        t1_c_max = float(sub1[f"max_{st_key}"].mean())
        t1_xf = float(sub1[xf_key].mean())
        t1_xf_min = float(sub1[f"min_{xf_key}"].mean())
        t1_xf_max = float(sub1[f"max_{xf_key}"].mean())
        t1_tot = t1_c + t1_xf
        rows.append({
            "stage": full_name,
            "v0_avg_ms": round(t0, 2),
            "v0_min_ms": round(t0_min, 2),
            "v0_max_ms": round(t0_max, 2),
            "v1_compute_avg_ms": round(t1_c, 2),
            "v1_compute_min_ms": round(t1_c_min, 2),
            "v1_compute_max_ms": round(t1_c_max, 2),
            "v1_xfer_avg_ms": round(t1_xf, 2),
            "v1_xfer_min_ms": round(t1_xf_min, 2),
            "v1_xfer_max_ms": round(t1_xf_max, 2),
            "v1_compute_xfer_ms": round(t1_tot, 2),
            "speedup_compute": round(t0 / max(t1_c, 1e-9), 2),
            "speedup_compute_xfer": round(t0 / max(t1_tot, 1e-9), 2),
            "share_wall_pct": round(100.0 * t1_tot / max(v1_wall, 1e-9), 1),
        })

    oh = float(sub1["host_overhead_ms"].mean())
    rows.append({
        "stage": "Host Glue Overhead",
        "v0_avg_ms": 0.0, "v0_min_ms": 0.0, "v0_max_ms": 0.0,
        "v1_compute_avg_ms": 0.0, "v1_compute_min_ms": 0.0, "v1_compute_max_ms": 0.0,
        "v1_xfer_avg_ms": 0.0, "v1_xfer_min_ms": 0.0, "v1_xfer_max_ms": 0.0,
        "v1_compute_xfer_ms": round(oh, 2),
        "speedup_compute": np.nan, "speedup_compute_xfer": np.nan,
        "share_wall_pct": round(100.0 * oh / max(v1_wall, 1e-9), 1),
    })
    rows.append({
        "stage": "Total Pipeline (In-Memory)",
        "v0_avg_ms": round(v0_total, 2),
        "v0_min_ms": round(float(sub0["min_total_kernel_ms"].mean()), 2),
        "v0_max_ms": round(float(sub0["max_total_kernel_ms"].mean()), 2),
        "v1_compute_avg_ms": round(float(sub1["pure_compute_ms"].mean()), 2),
        "v1_compute_min_ms": round(float(sub1["min_pure_compute_ms"].mean()), 2),
        "v1_compute_max_ms": round(float(sub1["max_pure_compute_ms"].mean()), 2),
        "v1_xfer_avg_ms": round(float(sub1["host_device_transfer_ms"].mean()), 2),
        "v1_xfer_min_ms": round(float(sub1["min_host_device_transfer_ms"].mean()), 2),
        "v1_xfer_max_ms": round(float(sub1["max_host_device_transfer_ms"].mean()), 2),
        "v1_compute_xfer_ms": round(v1_wall, 2),
        "speedup_compute": round(v0_total / max(float(sub1["pure_compute_ms"].mean()), 1e-9), 2),
        "speedup_compute_xfer": round(v0_total / max(v1_wall, 1e-9), 2),
        "share_wall_pct": 100.0,
    })
    return pd.DataFrame(rows)


def _build_substep_minmax_table(
    df_v0: pd.DataFrame,
    df_v1: pd.DataFrame,
    size: str,
    vb: Any,
) -> pd.DataFrame:
    sub0 = df_v0[(df_v0["size"] == size) & (df_v0["category"] == "standard")]
    sub1 = df_v1[(df_v1["size"] == size) & (df_v1["category"] == "standard")]
    rows: list[dict[str, Any]] = []
    for key, stage, label in vb.SUBSTEP_SPECS:
        v0_avg = float(sub0[key].mean())
        v0_min = float(sub0[f"min_{key}"].mean())
        v0_max = float(sub0[f"max_{key}"].mean())
        v1_avg = float(sub1[key].mean())
        v1_min = float(sub1[f"min_{key}"].mean())
        v1_max = float(sub1[f"max_{key}"].mean())
        sp = round(v0_avg / v1_avg, 2) if (v0_avg > 0.0005 and v1_avg > 0.0005) else np.nan
        rows.append({
            "key": key,
            "stage": stage,
            "substep": label,
            "v0_avg_ms": round(v0_avg, 4),
            "v0_min_ms": round(v0_min, 4),
            "v0_max_ms": round(v0_max, 4),
            "v1_avg_ms": round(v1_avg, 4),
            "v1_min_ms": round(v1_min, 4),
            "v1_max_ms": round(v1_max, 4),
            "speedup": sp,
        })
    return pd.DataFrame(rows)


def _generate_contact_sheet(df_v1: pd.DataFrame, corr_df: pd.DataFrame, out_path: Path, vb: Any) -> None:
    std_v1 = df_v1[df_v1["category"] == "standard"].copy()
    corr_map = {(str(r["pair_id"]), str(r["size"])): r for _, r in corr_df.iterrows()}

    sizes = vb.SIZE_ORDER
    pair_ids = sorted(std_v1["pair_id"].unique())
    tile_w, tile_h = 640, 360
    pad = 16
    cols, rows_n = len(sizes), len(pair_ids)
    canvas = Image.new("RGB", (cols * tile_w + (cols + 1) * pad, rows_n * tile_h + (rows_n + 1) * pad), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for r_idx, pid in enumerate(pair_ids):
        for c_idx, sz in enumerate(sizes):
            x0 = pad + c_idx * (tile_w + pad)
            y0 = pad + r_idx * (tile_h + pad)
            sub = std_v1[(std_v1["pair_id"] == pid) & (std_v1["size"] == sz)]
            if sub.empty:
                continue
            rec = sub.iloc[0]
            img_path = Path(rec["output_image"])
            if img_path.is_file():
                with Image.open(img_path) as im:
                    im_rgb = im.convert("RGB")
                    im_rgb.thumbnail((tile_w, tile_h - 38), Image.Resampling.LANCZOS)
                    paste_x = x0 + (tile_w - im_rgb.width) // 2
                    paste_y = y0 + 34 + (tile_h - 38 - im_rgb.height) // 2
                    canvas.paste(im_rgb, (paste_x, paste_y))

            cr = corr_map.get((pid, sz))
            mace_str = f"MACE={cr['mace_v1_vs_gt_px']:.2f}px" if cr is not None else ""
            psnr_str = f"PSNR={cr['pano_psnr_db']:.1f}dB" if cr is not None else ""
            header = f"{pid} [{sz}] | {rec['panorama_w']}x{rec['panorama_h']} | {rec['wall_pipeline_ms']:.1f}ms | {mace_str} {psnr_str}"
            draw.rectangle([x0, y0, x0 + tile_w, y0 + 30], fill=(30, 41, 59))
            draw.text((x0 + 8, y0 + 8), header, fill=(255, 255, 255), font=font)

    canvas.save(out_path, quality=92)
    log(f"Saved contact sheet: {out_path}")


def step7_analyze_and_bundle(out_root: Path) -> None:
    log("\n=== STEP 7: AGGREGATING CSVs, CHARTS & CREATING BUNDLE ===")
    sys.path.insert(0, str(WORK_ROOT / "src"))
    from utils import v0_v1_benchmark_utils as vb  # noqa: E402

    datasets_dir = WORK_ROOT / "datasets"
    summary_dir = out_root / "summary"
    charts_dir = out_root / "charts"
    summary_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    df_v0 = _load_records_with_minmax(out_root, "v0", datasets_dir, vb)
    df_v1 = _load_records_with_minmax(out_root, "v1", datasets_dir, vb)
    if df_v0.empty or df_v1.empty:
        raise RuntimeError("Missing V0 or V1 benchmark records.")

    # Overall & IO tables
    overall_std = _build_overall_minmax_table(df_v0, df_v1, "standard", vb)
    overall_all = _build_overall_minmax_table(df_v0, df_v1, None, vb)
    overall_std.to_csv(summary_dir / "v0_v1_overall_standard_t4.csv", index=False, encoding="utf-8-sig")
    overall_all.to_csv(summary_dir / "v0_v1_overall_all_t4.csv", index=False, encoding="utf-8-sig")

    io_rows: list[dict[str, Any]] = []
    for vtag, df in (("v0", df_v0), ("v1", df_v1)):
        for sz in vb.SIZE_ORDER:
            sub = df[(df["size"] == sz) & (df["category"] == "standard")]
            if sub.empty:
                continue
            io_rows.append({
                "version": vtag,
                "size": sz,
                "io_read_ms": round(float(sub["io_read_ms"].mean()), 2),
                "io_write_ms": round(float(sub["io_write_ms"].mean()), 2),
                "end_to_end_ms": round(float(sub["end_to_end_ms"].mean()), 2),
            })
    pd.DataFrame(io_rows).to_csv(summary_dir / "v0_v1_io_e2e_t4.csv", index=False, encoding="utf-8-sig")

    # Stage & Substep tables
    for sz in vb.SIZE_ORDER:
        st_tbl = _build_stage_minmax_table(df_v0, df_v1, sz, vb)
        st_tbl.to_csv(summary_dir / f"v0_v1_stages_{sz}_t4.csv", index=False, encoding="utf-8-sig")
        sub_tbl = _build_substep_minmax_table(df_v0, df_v1, sz, vb)
        sub_tbl.to_csv(summary_dir / f"v0_v1_substeps_{sz}_t4.csv", index=False, encoding="utf-8-sig")

    # Correctness table
    corr_df = _compute_correctness_with_maxdiff(df_v0, df_v1, datasets_dir, vb)
    corr_df.to_csv(summary_dir / "v0_v1_correctness_t4.csv", index=False, encoding="utf-8-sig")

    # Failed pairs (if any challenging pairs failed)
    failed_files = sorted((out_root / "v0").rglob("*_FAILED.json")) + sorted((out_root / "v1").rglob("*_FAILED.json"))
    if failed_files:
        fail_rows = [json.loads(p.read_text(encoding="utf-8")) for p in failed_files]
        pd.DataFrame(fail_rows).to_csv(summary_dir / "v0_v1_failed_pairs_t4.csv", index=False, encoding="utf-8-sig")

    # Charts (suppress plt.show and save directly)
    plt.show = lambda: None
    vb.plot_v0_vs_v1_stage_bars(df_v0, df_v1, category="standard", gpu_label="Tesla T4")
    plt.savefig(charts_dir / "chart_stage_comparison_t4.png", dpi=160, bbox_inches="tight")
    plt.close("all")

    vb.plot_speedup_by_stage(df_v0, df_v1, category="standard", gpu_label="Tesla T4")
    plt.savefig(charts_dir / "chart_speedup_by_stage_t4.png", dpi=160, bbox_inches="tight")
    plt.close("all")

    vb.plot_v1_bottleneck_and_v2_roadmap(df_v1, category="standard", gpu_label="Tesla T4")
    plt.savefig(charts_dir / "chart_v1_bottleneck_t4.png", dpi=160, bbox_inches="tight")
    plt.close("all")

    # Visual diff samples (2 standard pairs)
    fig, _ = plt.subplots(2, 3, figsize=(18, 8.6))
    plt.close(fig)
    # Render 2 individual diff plots and stack vertically via PIL
    diff_parts: list[Path] = []
    for idx_t, (pid, sz) in enumerate([("site_01_pair_01", "medium"), ("site_04_pair_01", "large")]):
        vb.plot_panorama_v0_vs_v1_diff(df_v0, df_v1, corr_df, pair_id=pid, size=sz)
        part_p = charts_dir / f"_diff_part_{idx_t}.png"
        plt.savefig(part_p, dpi=150, bbox_inches="tight")
        plt.close("all")
        if part_p.is_file():
            diff_parts.append(part_p)
    if diff_parts:
        imgs = [Image.open(p).convert("RGB") for p in diff_parts]
        max_w = max(im.width for im in imgs)
        tot_h = sum(im.height for im in imgs)
        combined = Image.new("RGB", (max_w, tot_h), (255, 255, 255))
        y_off = 0
        for im in imgs:
            combined.paste(im, (0, y_off))
            y_off += im.height
            im.close()
        combined.save(charts_dir / "visual_diff_standard_samples.png")
        for p in diff_parts:
            p.unlink(missing_ok=True)

    _generate_contact_sheet(df_v1, corr_df, charts_dir / "contact_sheet_standard_15.jpg", vb)

    # Create tar.gz bundle excluding large nsys raw binaries
    if BUNDLE_PATH.is_file():
        BUNDLE_PATH.unlink()
    with tarfile.open(BUNDLE_PATH, "w:gz") as tf:
        for p in sorted(out_root.rglob("*")):
            if p.suffix in {".nsys-rep", ".sqlite"} or p.name == "nsys_tmp.jpg":
                continue
            tf.add(p, arcname=str(p.relative_to(out_root)))

    log(f"Created bundle: {BUNDLE_PATH} ({BUNDLE_PATH.stat().st_size / (1024 * 1024):.2f} MB)")


def main() -> int:
    out_root = WORK_ROOT / OUT_REL
    hw_json, hw_txt = step1_hardware_check()
    step2_repo_and_dataset(out_root, hw_json, hw_txt)
    build_dir = step3_build_sm75()
    step4_run_tests(build_dir, out_root)
    step5_benchmark_v0_v1(build_dir, out_root)
    step6_nsys_profile(build_dir, out_root)
    step7_analyze_and_bundle(out_root)
    log("\n=== ALL COLAB T4 TASKS COMPLETED SUCCESSFULLY ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
