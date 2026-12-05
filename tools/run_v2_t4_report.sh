#!/usr/bin/env bash
# ==============================================================================
# @file run_v2_t4_report.sh
# @brief Self-contained Colab T4 (sm_75) verification, benchmark (--version 2),
#        Nsight Systems (nsys) profiling, and Markdown report generator.
#        Assumes repo and dataset (datasets/processed or data/processed) exist.
# ==============================================================================
set -euo pipefail

# Ensure standard CUDA toolkit path (e.g. Google Colab /usr/local/cuda/bin) is on PATH
if [[ -d "/usr/local/cuda/bin" && ":$PATH:" != *":/usr/local/cuda/bin:"* ]]; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi
NVCC_PATH="$(command -v nvcc || true)"
if [[ -z "$NVCC_PATH" ]]; then
    echo "[ERROR] nvcc not found in PATH or /usr/local/cuda/bin." >&2
    exit 1
fi

# Configurable defaults (override via environment variables if needed)
BUILD_DIR="${BUILD_DIR:-build-t4}"
CUDA_ARCH="${CUDA_ARCH:-75}"
OUT_DIR="${OUT_DIR:-output/report_t4_v2}"
PROF_DIR="${PROF_DIR:-output/profiling_t4}"
RUNS="${RUNS:-5}"
RUN_V0="${RUN_V0:-0}"
RUN_CHALLENGING="${RUN_CHALLENGING:-1}"
RUN_NSYS="${RUN_NSYS:-1}"
DATASET_ROOT="${DATASET_ROOT:-}"

# Auto-detect dataset root if not explicitly provided
if [[ -z "$DATASET_ROOT" ]]; then
    if [[ -d "datasets/processed/small/standard" ]]; then
        DATASET_ROOT="datasets/processed"
    elif [[ -d "data/processed/small/standard" ]]; then
        DATASET_ROOT="data/processed"
    else
        echo "[ERROR] Could not find datasets/processed/small/standard or data/processed/small/standard." >&2
        echo "        Set DATASET_ROOT=/path/to/processed or ensure datasets/ is downloaded." >&2
        exit 1
    fi
fi

mkdir -p "$OUT_DIR" "$PROF_DIR"

echo "========================================================================"
echo " Stage V2 T4 Report Runner"
echo "------------------------------------------------------------------------"
echo " BUILD_DIR       : $BUILD_DIR (CUDA_ARCH=$CUDA_ARCH)"
echo " DATASET_ROOT    : $DATASET_ROOT"
echo " OUT_DIR         : $OUT_DIR"
echo " PROF_DIR        : $PROF_DIR"
echo " RUNS            : $RUNS (RUN_V0=$RUN_V0, RUN_CHALLENGING=$RUN_CHALLENGING, RUN_NSYS=$RUN_NSYS)"
echo "========================================================================"

# ------------------------------------------------------------------------------
# Step 1: Hardware & Environment Capture
# ------------------------------------------------------------------------------
echo "[STEP 1/5] Capturing hardware & environment metadata -> $OUT_DIR/env_info.txt"
{
    echo "=== TIMESTAMP ==="
    date -u +"%Y-%m-%dT%H:%M:%SZ"
    echo ""
    echo "=== GIT COMMIT ==="
    git rev-parse --short HEAD 2>/dev/null || echo "N/A"
    echo ""
    echo "=== NVIDIA-SMI ==="
    nvidia-smi 2>&1 || echo "nvidia-smi not found"
    echo ""
    echo "=== NVCC ==="
    nvcc --version 2>&1 || echo "nvcc not found"
    echo ""
    echo "=== LSCPU ==="
    lscpu 2>&1 || echo "lscpu not found"
    echo ""
    echo "=== OS RELEASE ==="
    cat /etc/os-release 2>/dev/null || true
    echo ""
    echo "=== UNAME ==="
    uname -a
} > "$OUT_DIR/env_info.txt"

nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader 2>/dev/null || true

# ------------------------------------------------------------------------------
# Step 2: Release Build & Automated Tests
# ------------------------------------------------------------------------------
echo "[STEP 2/5] Configuring & building Release targets (sm_${CUDA_ARCH})..."
CMAKE_GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
    CMAKE_GEN_ARGS=(-G Ninja)
fi

if [[ -f "$BUILD_DIR/CMakeCache.txt" ]] && ! grep -q "^CMAKE_CUDA_COMPILER:FILEPATH=.*nvcc" "$BUILD_DIR/CMakeCache.txt"; then
    echo "[INFO] Removing stale non-CUDA build directory $BUILD_DIR..."
    rm -rf "$BUILD_DIR"
fi

cmake -S . -B "$BUILD_DIR" "${CMAKE_GEN_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$NVCC_PATH" \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"

BUILD_TARGETS=(stitch test_benchmark)
if [[ -f "tests/test_v2_pipeline.cpp" ]]; then
    BUILD_TARGETS+=(test_v2_pipeline)
fi

cmake --build "$BUILD_DIR" --target "${BUILD_TARGETS[@]}" -j "$(nproc)"

echo "[TEST] Running $BUILD_DIR/test_benchmark ..."
"./$BUILD_DIR/test_benchmark"

if [[ -x "$BUILD_DIR/test_v2_pipeline" ]]; then
    echo "[TEST] Running $BUILD_DIR/test_v2_pipeline ..."
    "./$BUILD_DIR/test_v2_pipeline"
else
    echo "[INFO] tests/test_v2_pipeline.cpp not present; skipped test_v2_pipeline."
fi

# ------------------------------------------------------------------------------
# Step 3: Dataset Benchmark (--runs $RUNS)
# ------------------------------------------------------------------------------
echo "[STEP 3/5] Running dataset benchmarks (--runs $RUNS)..."
CATEGORIES=(standard)
if [[ "$RUN_CHALLENGING" == "1" ]]; then
    CATEGORIES+=(challenging)
fi

VERSIONS=(1 2)
if [[ "$RUN_V0" == "1" ]]; then
    VERSIONS=(0 1 2)
fi

SIZES=("small:1280x720" "medium:1920x1080" "large:3840x2160")
NSYS_DEFAULT_LEFT=""
NSYS_DEFAULT_RIGHT=""

for spec in "${SIZES[@]}"; do
    size="${spec%%:*}"
    res="${spec##*:}"
    for cat in "${CATEGORIES[@]}"; do
        pair_dir="$DATASET_ROOT/$size/$cat"
        if [[ ! -d "$pair_dir" ]]; then
            continue
        fi

        mapfile -t left_files < <(find "$pair_dir" -maxdepth 1 -type f -name "*_left_${res}.jpg" | sort)
        for left_path in "${left_files[@]}"; do
            fname="$(basename "$left_path")"
            pair_prefix="${fname%"_left_${res}.jpg"}"
            right_path="$pair_dir/${pair_prefix}_right_${res}.jpg"
            if [[ ! -f "$right_path" ]]; then
                echo "[WARN] Missing right image for $left_path, skipping."
                continue
            fi

            if [[ "$size" == "large" && "$cat" == "standard" && -z "$NSYS_DEFAULT_LEFT" ]]; then
                NSYS_DEFAULT_LEFT="$left_path"
                NSYS_DEFAULT_RIGHT="$right_path"
            fi

            for ver in "${VERSIONS[@]}"; do
                out_img="$OUT_DIR/v${ver}/${size}/${cat}/${pair_prefix}.jpg"
                mkdir -p "$(dirname "$out_img")"
                echo "  -> [V${ver}] ${size}/${cat}/${pair_prefix}"
                if ! "./$BUILD_DIR/stitch" "$left_path" "$right_path" "$out_img" \
                    --version "$ver" --runs "$RUNS" > "${out_img%.jpg}.log" 2>&1; then
                    if [[ "$cat" == "challenging" ]]; then
                        echo "     [WARN] [V${ver}] ${size}/${cat}/${pair_prefix} failed (see ${out_img%.jpg}.log); continuing."
                    else
                        echo "     [ERROR] [V${ver}] ${size}/${cat}/${pair_prefix} failed (see ${out_img%.jpg}.log)." >&2
                        tail -n 10 "${out_img%.jpg}.log" >&2 || true
                        exit 1
                    fi
                fi
            done
        done
    done
done

# ------------------------------------------------------------------------------
# Step 4: Nsight Systems (nsys) Profiling on 4K
# ------------------------------------------------------------------------------
if [[ "$RUN_NSYS" == "1" ]] && command -v nsys >/dev/null 2>&1; then
    NSYS_LEFT="${NSYS_LEFT:-$NSYS_DEFAULT_LEFT}"
    NSYS_RIGHT="${NSYS_RIGHT:-$NSYS_DEFAULT_RIGHT}"
    if [[ -n "$NSYS_LEFT" && -n "$NSYS_RIGHT" && -f "$NSYS_LEFT" && -f "$NSYS_RIGHT" ]]; then
        echo "[STEP 4/5] Profiling 4K V1 vs V2 with Nsight Systems -> $PROF_DIR"
        nsys profile --force-overwrite=true --stats=true \
            -o "$PROF_DIR/v1_4k" \
            "./$BUILD_DIR/stitch" "$NSYS_LEFT" "$NSYS_RIGHT" "$PROF_DIR/v1_4k.jpg" \
            --version 1 --runs 2 | tee "$PROF_DIR/v1_4k_stats.txt"

        nsys profile --force-overwrite=true --stats=true \
            -o "$PROF_DIR/v2_4k" \
            "./$BUILD_DIR/stitch" "$NSYS_LEFT" "$NSYS_RIGHT" "$PROF_DIR/v2_4k.jpg" \
            --version 2 --runs 2 | tee "$PROF_DIR/v2_4k_stats.txt"
    else
        echo "[WARN] No 4K standard pair found for nsys profiling; skipping Step 4."
    fi
else
    echo "[STEP 4/5] Skipping Nsight Systems (RUN_NSYS=$RUN_NSYS or nsys not in PATH)."
fi

# ------------------------------------------------------------------------------
# Step 5: Bit-Exact Verification & Summary Report (Markdown)
# ------------------------------------------------------------------------------
echo "[STEP 5/5] Verifying V2 vs V1 parity & generating $OUT_DIR/v2_t4_report.md ..."

OUT_DIR="$OUT_DIR" PROF_DIR="$PROF_DIR" DATASET_ROOT="$DATASET_ROOT" RUN_V0="$RUN_V0" RUNS="$RUNS" python3 - <<'PY'
from __future__ import annotations

import csv
import json
import os
import statistics
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
    HAS_IMG_DIFF = True
except ImportError:
    HAS_IMG_DIFF = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

out_dir = Path(os.environ["OUT_DIR"])
prof_dir = Path(os.environ["PROF_DIR"])
dataset_root = Path(os.environ["DATASET_ROOT"])
datasets_base = dataset_root.parent
run_v0 = os.environ.get("RUN_V0", "0") == "1"
runs_count = os.environ.get("RUNS", "5")

# T4 V0 baseline from #24 (used when RUN_V0=0)
T4_V0_REF_MS = {
    "small": 943.73,
    "medium": 1555.27,
    "large": 4831.71,
}

SIZES = [
    ("small", "Small (1280x720)"),
    ("medium", "Medium (1920x1080)"),
    ("large", "Large (3840x2160)"),
]

SUBSTEPS = [
    ("stage1_prep_ms", "Stage 1: Preprocessing (total)"),
    ("s1_grayscale_ms", "  - s1_grayscale_ms"),
    ("s1_blur_ms", "  - s1_blur_ms"),
    ("stage2_fast_ms", "Stage 2: FAST-9 (total)"),
    ("s2_score_ms", "  - s2_score_ms"),
    ("s2_nms_ms", "  - s2_nms_ms"),
    ("s2_topk_ms", "  - s2_topk_ms"),
    ("stage3_brief_ms", "Stage 3: BRIEF-256 (total)"),
    ("s3_pattern_ms", "  - s3_pattern_ms"),
    ("s3_descriptor_ms", "  - s3_descriptor_ms"),
    ("stage4_matching_ms", "Stage 4: Matching (total)"),
    ("s4_hamming_ms", "  - s4_hamming_ms"),
    ("s4_filtering_ms", "  - s4_filtering_ms"),
    ("stage5_homography_ms", "Stage 5: Homography (total)"),
    ("s5_sampling_ms", "  - s5_sampling_ms"),
    ("s5_dlt_solve_ms", "  - s5_dlt_solve_ms"),
    ("s5_evaluation_ms", "  - s5_evaluation_ms"),
    ("stage6_warping_ms", "Stage 6: Warping & Blending (total)"),
    ("s6_canvas_ms", "  - s6_canvas_ms"),
    ("s6_warping_ms", "  - s6_warping_ms"),
    ("s6_blending_ms", "  - s6_blending_ms"),
]

TRANSFER_KEYS = [
    ("s1_transfer_ms", "Stage 1 (H2D A/B)"),
    ("s2_transfer_ms", "Stage 2 (4B count D2H)"),
    ("s3_transfer_ms", "Stage 3 (4B valid D2H)"),
    ("s4_transfer_ms", "Stage 4 (compact matches)"),
    ("s5_transfer_ms", "Stage 5 (best_H + inliers)"),
    ("s6_transfer_ms", "Stage 6 (4-chunk pano D2H)"),
    ("host_device_transfer_ms", "Total PCIe Transfer"),
]


def load_json(p: Path) -> dict:
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def pure_compute(block: dict) -> float:
    return (
        block.get("stage1_prep_ms", 0.0)
        + block.get("stage2_fast_ms", 0.0)
        + block.get("stage3_brief_ms", 0.0)
        + block.get("stage4_matching_ms", 0.0)
        + block.get("stage5_homography_ms", 0.0)
        + block.get("stage6_warping_ms", 0.0)
    )


def compute_image_quality(img1: Path, img2: Path) -> tuple[int, str, float | None, float | None]:
    if not (img1.is_file() and img2.is_file()):
        return -1, "missing", None, None
    if HAS_IMG_DIFF:
        a = np.asarray(Image.open(img1).convert("RGB"))
        b = np.asarray(Image.open(img2).convert("RGB"))
        if a.shape != b.shape:
            return -1, f"shape {a.shape} vs {b.shape}", None, None
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        px_diff = int(np.max(diff))
        mse = float(np.mean(diff * diff))
        psnr = 99.99 if mse <= 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse))
        ssim = None
        if HAS_CV2:
            y1 = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
            y2 = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
            c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
            mu1 = cv2.GaussianBlur(y1, (11, 11), 1.5)
            mu2 = cv2.GaussianBlur(y2, (11, 11), 1.5)
            s1_sq = cv2.GaussianBlur(y1 * y1, (11, 11), 1.5) - mu1 * mu1
            s2_sq = cv2.GaussianBlur(y2 * y2, (11, 11), 1.5) - mu2 * mu2
            s12 = cv2.GaussianBlur(y1 * y2, (11, 11), 1.5) - mu1 * mu2
            num = (2.0 * mu1 * mu2 + c1) * (2.0 * s12 + c2)
            den = (mu1 * mu1 + mu2 * mu2 + c1) * (s1_sq + s2_sq + c2)
            ssim = float(np.mean(num / np.maximum(den, 1e-12)))
        return px_diff, "px", psnr, ssim
    return (0 if img1.read_bytes() == img2.read_bytes() else 1), "bytes", None, None


def load_gt_homographies() -> dict[tuple[str, str], list[list[float]]]:
    gt_map: dict[tuple[str, str], list[list[float]]] = {}
    meta_csv = datasets_base / "metadata.csv"
    if not meta_csv.is_file():
        return gt_map
    with meta_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pjson_rel = row.get("pair_json", "").strip()
            if not pjson_rel:
                continue
            pjson_path = datasets_base / pjson_rel
            if pjson_path.is_file():
                pdata = load_json(pjson_path)
                if "homography_b_to_a" in pdata:
                    gt_map[(row["pair_id"], row["size"])] = pdata["homography_b_to_a"]
    return gt_map


def compute_mace_vs_gt(h_flat: list[float], h_gt_mat: list[list[float]], w: int, h: int) -> float | None:
    if not (HAS_IMG_DIFF and HAS_CV2 and len(h_flat) == 9):
        return None
    h_est = np.array(h_flat, dtype=np.float64).reshape(3, 3)
    h_gt = np.array(h_gt_mat, dtype=np.float64).reshape(3, 3)
    if abs(h_est[2, 2]) > 1e-12:
        h_est = h_est / h_est[2, 2]
    if abs(h_gt[2, 2]) > 1e-12:
        h_gt = h_gt / h_gt[2, 2]
    corners = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float64).reshape(-1, 1, 2)
    p_est = cv2.perspectiveTransform(corners, h_est).reshape(-1, 2)
    p_gt = cv2.perspectiveTransform(corners, h_gt).reshape(-1, 2)
    return float(np.mean(np.linalg.norm(p_est - p_gt, axis=1)))


def collect_version(ver: int) -> dict[tuple[str, str, str], dict]:
    records = {}
    base = out_dir / f"v{ver}"
    if not base.is_dir():
        return records
    for jpath in sorted(base.rglob("*.json")):
        rel = jpath.relative_to(base)
        if len(rel.parts) != 3:
            continue
        size, cat, fname = rel.parts
        pair_id = fname[:-5]
        records[(size, cat, pair_id)] = {
            "json": load_json(jpath),
            "img": jpath.with_suffix(".jpg"),
        }
    return records


v0_recs = collect_version(0) if run_v0 else {}
v1_recs = collect_version(1)
v2_recs = collect_version(2)
gt_homographies = load_gt_homographies()

# Parity check (V2 vs V1) + GT MACE / PSNR / SSIM
parity_rows = []
all_exact = True
for key in sorted(v2_recs.keys()):
    size, cat, pair_id = key
    if key not in v1_recs:
        continue
    j1 = v1_recs[key]["json"]
    j2 = v2_recs[key]["json"]
    h1 = j1.get("homography", [])
    h2 = j2.get("homography", [])
    max_h_diff = max((abs(a - b) for a, b in zip(h1, h2)), default=0.0)
    px_diff, diff_unit, psnr_db, ssim_val = compute_image_quality(v1_recs[key]["img"], v2_recs[key]["img"])
    h_gt = gt_homographies.get((pair_id, size))
    w, h = int(j2.get("width", 0)), int(j2.get("height", 0))
    mace_v1 = compute_mace_vs_gt(h1, h_gt, w, h) if h_gt is not None else None
    mace_v2 = compute_mace_vs_gt(h2, h_gt, w, h) if h_gt is not None else None
    ok = (
        max_h_diff == 0.0
        and px_diff == 0
        and j1.get("inliers") == j2.get("inliers")
        and j1.get("raw_matches") == j2.get("raw_matches")
    )
    if not ok:
        all_exact = False
    parity_rows.append((size, cat, pair_id, j2, mace_v1, mace_v2, max_h_diff, px_diff, diff_unit, psnr_db, ssim_val, ok))

lines: list[str] = []
lines.append("# V2 (Device-Resident CUDA + Pinned + 2-Stream) — T4 Benchmark Report")
lines.append("")
lines.append(f"- **Runs per pair:** `{runs_count}` (+ 1 warmup)")
lines.append(f"- **Pixel/Homography parity (V2 vs V1):** `{'PASS (100% bit-exact)' if all_exact else 'CHECK FAILURES BELOW'}`")

gpu_name = "Unknown"
if v2_recs:
    first_rec = next(iter(v2_recs.values()))
    gpu_name = first_rec["json"].get("gpu_name", "Unknown")
lines.append(f"- **GPU Device:** `{gpu_name}`")
lines.append("")

# 1. Overall Table (standard)
lines.append("## 1. Overall Comparison (Standard Pairs Avg)")
lines.append("")
lines.append(
    "| Resolution | Pairs | V0 (ms) | V1 Wall (ms) | V2 Wall (ms) | V2 Min/Max (ms) "
    "| V1 PureComp | V2 PureComp | V1 Xfer | V2 Xfer | V1 Glue | V2 Glue "
    "| Speedup V2/V1 | Speedup V2/V0 |"
)
lines.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")

for size, label in SIZES:
    keys = [k for k in sorted(v2_recs.keys()) if k[0] == size and k[1] == "standard" and k in v1_recs]
    if not keys:
        continue
    v1_wall = [v1_recs[k]["json"]["avg"]["total_kernel_ms"] for k in keys]
    v2_wall = [v2_recs[k]["json"]["avg"]["total_kernel_ms"] for k in keys]
    v2_min = min(v2_recs[k]["json"]["min"]["total_kernel_ms"] for k in keys)
    v2_max = max(v2_recs[k]["json"]["max"]["total_kernel_ms"] for k in keys)
    v1_pc = [pure_compute(v1_recs[k]["json"]["avg"]) for k in keys]
    v2_pc = [pure_compute(v2_recs[k]["json"]["avg"]) for k in keys]
    v1_xf = [v1_recs[k]["json"]["avg"]["host_device_transfer_ms"] for k in keys]
    v2_xf = [v2_recs[k]["json"]["avg"]["host_device_transfer_ms"] for k in keys]
    v1_gl = [v1_recs[k]["json"]["avg"]["host_overhead_ms"] for k in keys]
    v2_gl = [v2_recs[k]["json"]["avg"]["host_overhead_ms"] for k in keys]

    if run_v0 and all(k in v0_recs for k in keys):
        v0_mean = statistics.mean(v0_recs[k]["json"]["avg"]["total_kernel_ms"] for k in keys)
    else:
        v0_mean = T4_V0_REF_MS[size]

    m_v1_w = statistics.mean(v1_wall)
    m_v2_w = statistics.mean(v2_wall)
    spd_v1 = m_v1_w / m_v2_w if m_v2_w > 0 else 0.0
    spd_v0 = v0_mean / m_v2_w if m_v2_w > 0 else 0.0

    lines.append(
        f"| {label} | {len(keys)} | {v0_mean:.2f} | {m_v1_w:.2f} | **{m_v2_w:.2f}** "
        f"| {v2_min:.2f} / {v2_max:.2f} "
        f"| {statistics.mean(v1_pc):.2f} | {statistics.mean(v2_pc):.2f} "
        f"| {statistics.mean(v1_xf):.2f} | {statistics.mean(v2_xf):.2f} "
        f"| {statistics.mean(v1_gl):.2f} | {statistics.mean(v2_gl):.2f} "
        f"| **{spd_v1:.2f}x** | **{spd_v0:.2f}x** |"
    )
lines.append("")

# 2. Per-Stage PCIe Transfer Breakdown
lines.append("## 2. Per-Stage PCIe Transfer Breakdown (Standard Pairs Avg)")
lines.append("")
for size, label in SIZES:
    keys = [k for k in sorted(v2_recs.keys()) if k[0] == size and k[1] == "standard" and k in v1_recs]
    if not keys:
        continue
    lines.append(f"### {label}")
    lines.append("| Transfer Metric | V1 Avg (ms) | V2 Avg (ms) | V2 Min / Max (ms) | Reduction |")
    lines.append("|---|---:|---:|---|---:|")
    for field, desc in TRANSFER_KEYS:
        m1 = statistics.mean(v1_recs[k]["json"]["avg"].get(field, 0.0) for k in keys)
        m2 = statistics.mean(v2_recs[k]["json"]["avg"].get(field, 0.0) for k in keys)
        mn2 = min(v2_recs[k]["json"]["min"].get(field, 0.0) for k in keys)
        mx2 = max(v2_recs[k]["json"]["max"].get(field, 0.0) for k in keys)
        red = f"{(m1 / m2):.2f}x" if m2 > 1e-6 else ("inf" if m1 > 0 else "1.00x")
        lines.append(f"| {desc} | {m1:.3f} | {m2:.3f} | {mn2:.3f} / {mx2:.3f} | {red} |")
    lines.append("")

# 3. Sub-step Breakdown + Stage 6 Share
lines.append("## 3. Stage & Sub-Step Breakdown (Standard Pairs Avg)")
lines.append("")
for size, label in SIZES:
    keys = [k for k in sorted(v2_recs.keys()) if k[0] == size and k[1] == "standard" and k in v1_recs]
    if not keys:
        continue
    v2_wall_mean = statistics.mean(v2_recs[k]["json"]["avg"]["total_kernel_ms"] for k in keys)
    v2_s6_mean = statistics.mean(v2_recs[k]["json"]["avg"]["stage6_warping_ms"] for k in keys)
    s6_share = (100.0 * v2_s6_mean / v2_wall_mean) if v2_wall_mean > 0 else 0.0
    lines.append(f"### {label} (Stage 6 share of V2 Wall Time: **{s6_share:.1f}%**)")
    lines.append("| Stage / Sub-step | V1 Avg (ms) | V2 Avg (ms) | V2 Min / Max (ms) | V2 Share (%) |")
    lines.append("|---|---:|---:|---|---:|")
    for field, desc in SUBSTEPS:
        m1 = statistics.mean(v1_recs[k]["json"]["avg"].get(field, 0.0) for k in keys)
        m2 = statistics.mean(v2_recs[k]["json"]["avg"].get(field, 0.0) for k in keys)
        mn2 = min(v2_recs[k]["json"]["min"].get(field, 0.0) for k in keys)
        mx2 = max(v2_recs[k]["json"]["max"].get(field, 0.0) for k in keys)
        sh = (100.0 * m2 / v2_wall_mean) if v2_wall_mean > 0 else 0.0
        lines.append(f"| {desc} | {m1:.3f} | {m2:.3f} | {mn2:.3f} / {mx2:.3f} | {sh:.1f}% |")
    # I/O & end-to-end
    for io_key, io_lbl in [("io_read_ms", "Disk I/O Read"), ("io_write_ms", "Disk I/O Write"), ("end_to_end_ms", "End-to-End Wall Clock")]:
        m1 = statistics.mean(v1_recs[k]["json"].get(io_key, 0.0) for k in keys)
        m2 = statistics.mean(v2_recs[k]["json"].get(io_key, 0.0) for k in keys)
        lines.append(f"| {io_lbl} | {m1:.2f} | {m2:.2f} | — | — |")
    lines.append("")

# 4. Parity, GT MACE & Quality Table
lines.append("## 4. Correctness, Ground Truth & Parity Verification (V2 vs V1)")
lines.append("")
lines.append("| Size | Category | Pair | Kps (L/R) | Raw Matches | Inliers | Avg Err (px) | MACE vs H_gt (V1 / V2) | max_H_diff | max_px_diff | PSNR (dB) | SSIM | Status |")
lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
for size, cat, pair_id, j2, m1, m2, hdiff, pdiff, punit, psnr_db, ssim_val, ok in parity_rows:
    kps = f"{j2.get('keypoints_left', 0)}/{j2.get('keypoints_right', 0)}"
    mace_str = f"{m1:.3f} / {m2:.3f}" if (m1 is not None and m2 is not None) else "N/A"
    psnr_str = f"{psnr_db:.2f}" if psnr_db is not None else "N/A"
    ssim_str = f"{ssim_val:.5f}" if ssim_val is not None else "N/A"
    lines.append(
        f"| {size} | {cat} | {pair_id} | {kps} | {j2.get('raw_matches', 0)} "
        f"| {j2.get('inliers', 0)} | {j2.get('avg_inlier_error', 0.0):.4f} "
        f"| {mace_str} | {hdiff:.3e} | {pdiff} ({punit}) | {psnr_str} | {ssim_str} | {'PASS' if ok else 'FAIL'} |"
    )
lines.append("")

report_path = out_dir / "v2_t4_report.md"
report_path.write_text("\n".join(lines), encoding="utf-8")
print(f"[REPORT] Wrote {report_path}")
print(f"[PARITY] Checked {len(parity_rows)} pairs -> {'ALL BIT-EXACT PASS' if all_exact else 'MISMATCH DETECTED'}")

if not all_exact:
    raise SystemExit(1)
PY

echo "========================================================================"
echo " Done! Review:"
echo "   - Report : $OUT_DIR/v2_t4_report.md"
echo "   - Env    : $OUT_DIR/env_info.txt"
echo "   - Nsight : $PROF_DIR/"
echo "========================================================================"
