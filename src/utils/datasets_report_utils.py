"""
@file datasets_report_utils.py
@brief Utilities for inspecting, benchmarking V0, evaluating Ground Truth metrics,
       and visualizing reports on the synthetic Ground Truth dataset (`datasets/`).
@authors Hoàng Ngọc (23120146)
@date 2026-11-30

Dùng trong báo cáo thực nghiệm V0 trên bộ dữ liệu `datasets/` (Synthetic Ground Truth),
giữ cấu trúc bảng/biểu đồ đồng nhất với `Group03_Midterm.ipynb` với đúng 3 kích thước cặp
theo đề bài (`1280×720`, `1920×1080`, `3840×2160`) và đánh giá đầy đủ 24 cặp so với
ma trận $H_{\text{gt}}$ cùng ảnh Ground Truth 1:1 (`2560×1440`, `3840×2160`, `7680×4320`).
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from PIL import Image

from . import benchmark_utils as bu
from . import dataset_utils as du
from . import gt_utils as gu

# ---------------------------------------------------------------------------
# Hằng số riêng cho bộ datasets/
# ---------------------------------------------------------------------------

SIZE_ORDER = ["small", "medium", "large"]

EXPECTED_PAIR_RES = {
    "small": (1280, 720),
    "medium": (1920, 1080),
    "large": (3840, 2160),
}

EXPECTED_GT_RES = {
    "small": (2560, 1440),
    "medium": (3840, 2160),
    "large": (7680, 4320),
}

SIZE_PURPOSE = {
    "small": "Phát triển, debug nhanh & kiểm chứng GT",
    "medium": "Benchmark chính (bảng speedup)",
    "large": "Đánh giá khả năng scale của GPU",
}

SITE_SCENE = {
    "site_01": "Ngoài trời (ngược nắng, flare)",
    "site_02": "Ngoài trời (ánh sáng thuận)",
    "site_03": "Ngoài trời (ngược sáng mạnh, flare)",
    "site_04": "Ngoài trời (cây tiền cảnh + tòa nhà)",
    "site_05": "Ngoài trời (ánh sáng rõ)",
    "site_06": "Ngoài trời (chói mặt trời trực diện)",
    "site_07": "Ngoài trời (xe, người chuyển động)",
    "site_08": "Ngoài trời (nắng/bóng râm xen kẽ)",
}

REQUIRED_COLS = [
    "pair_id",
    "category",
    "site",
    "left_image",
    "right_image",
    "resolution",
    "overlap_note",
    "capture_note",
    "failure_reason",
    "gt_image",
    "pair_json",
    "crop_box_a_in_gt",
]

CATEGORY_COLORS = {"standard": "tab:blue", "challenging": "tab:red"}


# ---------------------------------------------------------------------------
# 1. Tìm và đọc metadata của datasets/
# ---------------------------------------------------------------------------

def find_datasets_dir(start: Path | None = None) -> Path:
    """Tìm thư mục `datasets/` chứa `metadata.csv`."""
    candidates = [
        Path("datasets"),
        Path("../datasets"),
        Path("/content/datasets"),
    ]
    if start is not None:
        candidates.insert(0, Path(start))
    for cand in candidates:
        if (cand / "metadata.csv").is_file():
            return cand.resolve()
    raise FileNotFoundError("Không tìm thấy thư mục datasets/ (cần có metadata.csv).")


def load_metadata(datasets_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc `datasets/metadata.csv`. Trả về (meta: 24 dòng, pairs: 8 cặp đại diện)."""
    datasets_dir = Path(datasets_dir)
    meta = pd.read_csv(datasets_dir / "metadata.csv", encoding="utf-8-sig")
    meta["failure_reason"] = meta["failure_reason"].fillna("")
    meta["overlap_pct"] = meta["overlap_note"].str.rstrip("%").astype(float)
    pairs = (
        meta[meta["size"] == "small"]
        .sort_values("pair_id")
        .reset_index(drop=True)
    )
    if len(pairs) == 0:
        pairs = meta.drop_duplicates("pair_id").sort_values("pair_id").reset_index(drop=True)
    return meta, pairs


def verify_checksums(datasets_dir: Path) -> tuple[int, int, list[str]]:
    """Kiểm tra toàn vẹn SHA-256 trên `datasets/checksums.sha256`."""
    return du.verify_checksums(Path(datasets_dir))


def _total_mb(files: list[Path]) -> float:
    return sum(f.stat().st_size for f in files) / (1024.0 ** 2)


# ---------------------------------------------------------------------------
# 2. Bảng thống kê và hiển thị cho Mục 2 (Dataset)
# ---------------------------------------------------------------------------

def requirement_checklist(meta: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Bảng đối chiếu bộ `datasets/` với yêu cầu của đề bài và chuẩn Ground Truth."""
    n_sites = int(pairs["site_id"].nunique())
    std_pairs = pairs[pairs["category"] == "standard"]
    chal_pairs = pairs[pairs["category"] == "challenging"]
    res_per_pair = meta.groupby("pair_id")["size"].nunique()
    ratio_ok = bool(((meta["width"] * 9) == (meta["height"] * 16)).all())
    cols_present = sum(c in meta.columns for c in REQUIRED_COLS)
    has_gt_all = bool(meta["gt_image"].notna().all() and meta["pair_json"].notna().all())

    table = pd.DataFrame(
        [
            ("Số site khác nhau", "≥ 3", n_sites, n_sites >= 3),
            (
                "Đa dạng điều kiện chụp & mức khó",
                "Đa dạng",
                f"{len(std_pairs)} Mức 1 (standard), {len(chal_pairs)} Mức 2 (challenging — ngược sáng, flare, xoay lớn)",
                len(std_pairs) >= 3 and len(chal_pairs) >= 1,
            ),
            ("Số site có cặp standard (1 cặp/site)", "≥ 3", int(std_pairs["site_id"].nunique()), std_pairs["site_id"].nunique() >= 3),
            ("Số cặp challenging", "≥ 1", len(chal_pairs), len(chal_pairs) >= 1),
            ("Số độ phân giải mỗi cặp (small/medium/large)", "3", f"{res_per_pair.min()}–{res_per_pair.max()}", bool((res_per_pair == 3).all())),
            ("Tỉ lệ khung hình ảnh processed & GT", "16:9", "16:9" if ratio_ok else "Sai tỉ lệ", ratio_ok),
            ("Ground Truth H_gt & ảnh GT 1:1 cho mọi cặp", "24/24", f"{len(meta)}/{len(meta)}" if has_gt_all else "Thiếu", has_gt_all),
            ("Trường bắt buộc trong metadata", f"{len(REQUIRED_COLS)}", cols_present, cols_present == len(REQUIRED_COLS)),
        ],
        columns=["Tiêu chí", "Yêu cầu", "Dataset nhóm (datasets/)", "Đạt"],
    )
    table["Dataset nhóm (datasets/)"] = table["Dataset nhóm (datasets/)"].astype(str)
    table["Đạt"] = table["Đạt"].map({True: "V", False: "X"})
    return table


def dataset_overview(datasets_dir: Path, meta: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Bảng thống kê tổng quan của bộ `datasets/`."""
    datasets_dir = Path(datasets_dir)
    raw_files = sorted((datasets_dir / "raw").rglob("*.jpg"))
    gt_img_files = sorted((datasets_dir / "gt").rglob("*.jpg"))
    gt_json_files = sorted((datasets_dir / "gt").rglob("*.json"))
    proc_img_files = sorted((datasets_dir / "processed").rglob("*.jpg"))
    proc_json_files = sorted((datasets_dir / "processed").rglob("*.json"))
    t_cap = pd.to_datetime(pairs["capture_time"])

    table = pd.DataFrame(
        [
            ("Số site", int(pairs["site_id"].nunique())),
            ("Số cặp ảnh (mỗi độ phân giải)", len(pairs)),
            ("    Standard (Mức 1)", int((pairs["category"] == "standard").sum())),
            ("    Challenging (Mức 2)", int((pairs["category"] == "challenging").sum())),
            ("Số ảnh raw gốc", len(raw_files)),
            ("Số ảnh Ground Truth (3 độ phân giải)", f"{len(gt_img_files)} ảnh + {len(gt_json_files)} JSON"),
            ("Số ảnh processed (3 độ phân giải)", f"{len(proc_img_files)} ảnh (24 cặp) + {len(proc_json_files)} JSON H_gt"),
            ("Số dòng metadata", len(meta)),
            ("Dung lượng raw", f"{_total_mb(raw_files):.1f} MB"),
            ("Dung lượng gt", f"{_total_mb(gt_img_files + gt_json_files):.1f} MB"),
            ("Dung lượng processed", f"{_total_mb(proc_img_files + proc_json_files):.1f} MB"),
            ("Ngày chụp ảnh gốc", ", ".join(sorted(t_cap.dt.strftime("%d/%m/%Y").unique()))),
            ("Khung giờ chụp", f"{t_cap.min().strftime('%H:%M')} – {t_cap.max().strftime('%H:%M')}"),
            ("Overlap thực tế (min – max)", f"{pairs['overlap_pct'].min():.1f}% – {pairs['overlap_pct'].max():.1f}%"),
        ],
        columns=["Thống kê", "Giá trị"],
    )
    table["Giá trị"] = table["Giá trị"].astype(str)
    return table


def pair_statistics(datasets_dir: Path, meta: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Bảng thống kê chi tiết theo từng cặp ảnh (đọc thêm thông số biến đổi từ `pair_json`)."""
    datasets_dir = Path(datasets_dir)
    rows = []
    for _, r in pairs.iterrows():
        w_raw, h_raw = du.image_size(datasets_dir, r["raw_gt"])
        large = meta[(meta["pair_id"] == r["pair_id"]) & (meta["size"] == "large")].iloc[0]
        pjson = json.loads((datasets_dir / r["pair_json"]).read_text(encoding="utf-8"))
        sp = pjson.get("synthetic_params", {})
        rot = sp.get("rotation_deg", 0.0)
        scale = sp.get("scale", 1.0)
        alpha = sp.get("photometric_alpha", 1.0)
        beta = sp.get("photometric_beta", 0.0)
        rows.append(
            {
                "Cặp": r["pair_id"],
                "Địa điểm": r["site"],
                "Phân loại": r["category"],
                "Mức tách": "Mức 1" if r["difficulty_level"] == "level_1_standard" else "Mức 2",
                "Ảnh raw (W×H)": f"{w_raw}×{h_raw}",
                "Hướng chụp": "Dọc" if h_raw > w_raw else "Ngang",
                "Overlap": r["overlap_note"],
                "Xoay θ (°)": f"{rot:+.2f}°",
                "Tỉ lệ s": f"{scale:.3f}",
                "Chênh sáng (α, β)": f"{alpha:.3f}, {beta:+.1f}",
                "Large bị upscale": "Có" if str(large["upscaled"]).lower() == "true" else "Không",
            }
        )
    return pd.DataFrame(rows)


def resolution_statistics(datasets_dir: Path, meta: pd.DataFrame) -> pd.DataFrame:
    """Bảng thống kê theo 3 độ phân giải, kiểm tra kích thước thực tế từng file processed & GT."""
    datasets_dir = Path(datasets_dir)
    rows = []
    for size in SIZE_ORDER:
        sub = meta[meta["size"] == size]
        pair_rels = list(sub["left_image"]) + list(sub["right_image"])
        gt_rels = list(sub["gt_image"])
        pair_match = sum(du.image_size(datasets_dir, rel) == EXPECTED_PAIR_RES[size] for rel in pair_rels)
        gt_match = sum(du.image_size(datasets_dir, rel) == EXPECTED_GT_RES[size] for rel in gt_rels)
        pair_mb = [(datasets_dir / rel).stat().st_size / (1024.0 ** 2) for rel in pair_rels]
        gt_mb = [(datasets_dir / rel).stat().st_size / (1024.0 ** 2) for rel in gt_rels]
        rows.append(
            {
                "Bộ": size,
                "Độ phân giải cặp (L/R)": "×".join(map(str, EXPECTED_PAIR_RES[size])),
                "Độ phân giải GT": "×".join(map(str, EXPECTED_GT_RES[size])),
                "Số cặp (std / chal)": f"{int((sub['category'] == 'standard').sum())} / {int((sub['category'] == 'challenging').sum())}",
                "Cặp đúng kích thước": f"{pair_match}/{len(pair_rels)}",
                "GT đúng kích thước": f"{gt_match}/{len(gt_rels)}",
                "TB/ảnh cặp (MB)": round(sum(pair_mb) / len(pair_mb), 2),
                "Tổng cặp (MB)": round(sum(pair_mb), 1),
                "Tổng GT (MB)": round(sum(gt_mb), 1),
                "Mục đích": SIZE_PURPOSE[size],
            }
        )
    return pd.DataFrame(rows)


def plot_overlap(pairs: pd.DataFrame, low: float = 30, high: float = 50) -> pd.DataFrame:
    """Biểu đồ overlap thực tế của từng cặp trong `datasets/`."""
    return du.plot_overlap(pairs, low=low, high=high)


def show_pair(
    datasets_dir: Path,
    meta: pd.DataFrame,
    pair_id: str,
    size: str = "small",
    show_gt_layout: bool = True,
) -> None:
    """Hiển thị ảnh Left, Right và (tuỳ chọn) khung vị trí trên Ground Truth."""
    datasets_dir = Path(datasets_dir)
    row = meta[(meta["pair_id"] == pair_id) & (meta["size"] == size)].iloc[0]
    pjson = json.loads((datasets_dir / row["pair_json"]).read_text(encoding="utf-8"))
    sp = pjson.get("synthetic_params", {})

    ncols = 3 if show_gt_layout else 2
    fig, axes = plt.subplots(1, ncols, figsize=(16.5 if show_gt_layout else 15.0, 4.3))

    for ax, side in zip(axes[:2], ["left", "right"]):
        path = datasets_dir / row[f"{side}_image"]
        with Image.open(path) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"{side.upper()} · {path.name}", fontsize=9.5)
        ax.axis("off")

    if show_gt_layout:
        gt_path = datasets_dir / row["gt_image"]
        with Image.open(gt_path) as im:
            gt_rgb = np.array(im.convert("RGB"))
        ax = axes[2]
        ax.imshow(gt_rgb)
        x0, y0, x1, y1 = pjson["crop_box_a_in_gt"]
        rect_x = [x0, x1, x1, x0, x0]
        rect_y = [y0, y0, y1, y1, y0]
        ax.plot(rect_x, rect_y, color="#00b0ff", linewidth=2.0, label="Left (A)")
        quad = np.array(pjson["quad_b_in_gt"], dtype=np.float64)
        qx = list(quad[:, 0]) + [quad[0, 0]]
        qy = list(quad[:, 1]) + [quad[0, 1]]
        ax.plot(qx, qy, color="#ff3d00", linewidth=2.0, label="Right (B)")
        ax.legend(loc="lower right", fontsize=8, framealpha=0.8)
        ax.set_title(f"GROUND TRUTH · {gt_path.name}", fontsize=9.5)
        ax.axis("off")

    fig.suptitle(
        f"{pair_id} | {row['site']} | {row['category']} | overlap = {row['overlap_note']} | "
        f"θ = {sp.get('rotation_deg', 0.0):+.2f}°, s = {sp.get('scale', 1.0):.3f}",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.02, wspace=0.03)
    plt.show()

    notes = f"> **Ghi chú chụp:** {row['capture_note']}"
    if row["failure_reason"]:
        notes += f"\n>\n> **Nguy cơ dự kiến:** {row['failure_reason']}"
    display(Markdown(notes))


# ---------------------------------------------------------------------------
# 3. Chạy benchmark V0 trên toàn bộ bộ datasets/ và lưu vào output/v0_datasets/
# ---------------------------------------------------------------------------

def run_v0_datasets_benchmark(
    datasets_dir: Path,
    *,
    output_root: Path | None = None,
    sizes: tuple[str, ...] = ("small", "medium", "large"),
    categories: tuple[str, ...] = ("standard", "challenging"),
    runs_per_size: dict[str, int] | None = None,
    force_rerun: bool = False,
) -> pd.DataFrame:
    """Chạy `./stitch --version 0` cho toàn bộ các cặp trong `datasets/metadata.csv`.

    Lưu ảnh Panorama và JSON timing vào `output/v0_datasets/{size}/{category}/`
    và bảng tổng hợp vào `output/v0_datasets/v0_datasets_benchmark_summary.csv`.
    """
    datasets_dir = Path(datasets_dir).resolve()
    root = bu.find_project_root(datasets_dir)
    stitch_bin = bu.find_stitch_binary(root)
    if output_root is None:
        output_root = root / "output" / "v0_datasets"
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if runs_per_size is None:
        runs_per_size = {"small": 3, "medium": 3, "large": 1}

    meta, _ = load_metadata(datasets_dir)
    subset = meta[meta["size"].isin(sizes) & meta["category"].isin(categories)].copy()
    size_rank = {"small": 0, "medium": 1, "large": 2}
    cat_rank = {"standard": 0, "challenging": 1}
    subset["_sr"] = subset["size"].map(size_rank)
    subset["_cr"] = subset["category"].map(cat_rank)
    subset = subset.sort_values(["_sr", "_cr", "pair_id"]).reset_index(drop=True)

    records: list[dict[str, Any]] = []
    for _, row in subset.iterrows():
        size = str(row["size"])
        category = str(row["category"])
        pair_id = str(row["pair_id"])
        res_str = str(row["resolution"])
        runs = int(runs_per_size.get(size, 3))

        left_path = datasets_dir / row["left_image"]
        right_path = datasets_dir / row["right_image"]
        out_dir = output_root / size / category
        out_dir.mkdir(parents=True, exist_ok=True)
        out_img = out_dir / f"{pair_id}_v0_{res_str}.jpg"
        out_json = out_img.with_suffix(".json")

        err_msg = ""
        if force_rerun or not out_img.is_file() or not out_json.is_file():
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
                err_msg = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip().splitlines()[-1] if (proc.stderr or proc.stdout) else f"exit={proc.returncode}"
                records.append(
                    {
                        "pair_id": pair_id,
                        "site_id": row["site_id"],
                        "site": row["site"],
                        "category": category,
                        "size": size,
                        "resolution": res_str,
                        "gt_resolution": row["gt_resolution"],
                        "status": "failed",
                        "error_msg": err_msg,
                        "output_image": "",
                        "output_json": "",
                    }
                )
                continue

        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        rec: dict[str, Any] = {
            "pair_id": pair_id,
            "site_id": row["site_id"],
            "site": row["site"],
            "category": category,
            "size": size,
            "resolution": res_str,
            "gt_resolution": row["gt_resolution"],
            "status": "ok",
            "error_msg": "",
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
        for key, _, _, _ in bu.TIMING_ROWS:
            rec[key] = float(data["avg"].get(key, 0.0))
            rec[f"min_{key}"] = float(data["min"].get(key, 0.0))
        records.append(rec)

    df = pd.DataFrame(records)
    csv_path = output_root / "v0_datasets_benchmark_summary.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return df


# ---------------------------------------------------------------------------
# 4. Đánh giá định lượng V0 so với Ground Truth 1:1 (MACE, PSNR, SSIM, NCC, IoU)
# ---------------------------------------------------------------------------

def _compute_masked_ssim(img1_rgb: np.ndarray, img2_rgb: np.ndarray, mask: np.ndarray) -> float:
    """Tính SSIM chuẩn Wang et al. (2004) trên ảnh xám, chỉ lấy trung bình trên vùng `mask > 0`."""
    if not np.any(mask):
        return float("nan")
    y1 = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    y2 = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)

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
    ssim_map = num / np.maximum(den, 1e-12)

    # Dùng vùng bên trong mask (tránh biên Gaussian bị rò nền đen bên ngoài)
    kernel = np.ones((7, 7), dtype=np.uint8)
    inner = cv2.erode(mask.astype(np.uint8), kernel, iterations=1) > 0
    use_mask = inner if int(inner.sum()) >= 100 else (mask > 0)
    return float(np.mean(ssim_map[use_mask]))


def _compute_masked_psnr(img1_rgb: np.ndarray, img2_rgb: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    diff = img1_rgb[mask].astype(np.float64) - img2_rgb[mask].astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def _compute_masked_ncc(img1_rgb: np.ndarray, img2_rgb: np.ndarray, mask: np.ndarray) -> float:
    if int(mask.sum()) < 16:
        return float("nan")
    y1 = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2GRAY)[mask].astype(np.float64)
    y2 = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2GRAY)[mask].astype(np.float64)
    y1 = y1 - np.mean(y1)
    y2 = y2 - np.mean(y2)
    denom = float(np.linalg.norm(y1) * np.linalg.norm(y2))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(y1, y2) / denom)


def evaluate_v0_against_gt(
    datasets_dir: Path,
    df_bench: pd.DataFrame,
) -> pd.DataFrame:
    """Đánh giá toàn bộ kết quả V0 trên `datasets/` so với $H_{\\text{gt}}$ và ảnh GT 1:1.

    Tính cho từng cặp:
    - MACE 4 góc (px), Max Corner Error (px), ||H_V0 - H_GT||_F
    - PSNR (dB), SSIM, Overlap NCC, Mask IoU
    """
    datasets_dir = Path(datasets_dir).resolve()
    root = bu.find_project_root(datasets_dir)
    meta, _ = load_metadata(datasets_dir)
    meta_map = {
        (str(r["pair_id"]), str(r["size"])): r
        for _, r in meta.iterrows()
    }

    rows: list[dict[str, Any]] = []
    for _, brow in df_bench.iterrows():
        pair_id = str(brow["pair_id"])
        size = str(brow["size"])
        mrow = meta_map[(pair_id, size)]
        pjson = json.loads((datasets_dir / mrow["pair_json"]).read_text(encoding="utf-8"))

        h_gt = np.array(pjson["homography_b_to_a"], dtype=np.float64)
        if abs(h_gt[2, 2]) > 1e-12:
            h_gt = h_gt / h_gt[2, 2]
        h_b_to_gt = np.array(pjson["homography_b_to_gt"], dtype=np.float64)
        w_p = int(pjson["pair_width"])
        h_p = int(pjson["pair_height"])
        x_a0, y_a0, x_a1, y_a1 = [int(v) for v in pjson["crop_box_a_in_gt"]]
        sp = pjson.get("synthetic_params", {})

        base_rec: dict[str, Any] = {
            "pair_id": pair_id,
            "site_id": brow["site_id"],
            "site": brow["site"],
            "category": brow["category"],
            "size": size,
            "resolution": brow["resolution"],
            "overlap_pct": float(pjson["overlap_pct"]),
            "rotation_deg": float(sp.get("rotation_deg", 0.0)),
            "status": brow["status"],
        }

        if brow["status"] != "ok" or not brow.get("output_json"):
            base_rec.update(
                {
                    "keypoints_left": 0,
                    "keypoints_right": 0,
                    "raw_matches": 0,
                    "inliers": 0,
                    "inlier_ratio_pct": 0.0,
                    "avg_inlier_error_px": np.nan,
                    "mace_px": np.nan,
                    "max_corner_err_px": np.nan,
                    "frob_h_err": np.nan,
                    "psnr_db": np.nan,
                    "ssim": np.nan,
                    "overlap_ncc": np.nan,
                    "mask_iou": np.nan,
                    "geometric_pass": False,
                }
            )
            rows.append(base_rec)
            continue

        out_json = root / brow["output_json"]
        out_img = root / brow["output_image"]
        v0_data = json.loads(out_json.read_text(encoding="utf-8"))
        h_v0 = np.array(v0_data["homography"], dtype=np.float64).reshape(3, 3)
        if abs(h_v0[2, 2]) > 1e-12:
            h_v0 = h_v0 / h_v0[2, 2]

        # 1. Hình học 4 góc ảnh B chiếu về A
        corners_b = np.array(
            [[0.0, 0.0], [w_p - 1.0, 0.0], [w_p - 1.0, h_p - 1.0], [0.0, h_p - 1.0]],
            dtype=np.float64,
        ).reshape(-1, 1, 2)
        proj_gt = cv2.perspectiveTransform(corners_b, h_gt).reshape(-1, 2)
        proj_v0 = cv2.perspectiveTransform(corners_b, h_v0).reshape(-1, 2)
        corner_errs = np.linalg.norm(proj_v0 - proj_gt, axis=1)
        mace_px = float(np.mean(corner_errs))
        max_corner_err_px = float(np.max(corner_errs))
        frob_err = float(np.linalg.norm(h_v0 - h_gt, ord="fro"))

        # 2. Đánh giá ảnh Panorama V0 trên khung tọa độ GT 1:1
        psnr_db = np.nan
        ssim_val = np.nan
        overlap_ncc = np.nan
        mask_iou = np.nan

        try:
            origin_x, origin_y, canvas_w, canvas_h, translation = gu.compute_canvas_bounds(
                (h_p, w_p), (h_p, w_p), h_v0, max_canvas_pixels=64_000_000
            )
            with Image.open(out_img) as im_p:
                pano_rgb = np.array(im_p.convert("RGB"))
            with Image.open(datasets_dir / mrow["gt_image"]) as im_g:
                gt_rgb = np.array(im_g.convert("RGB"))

            gh, gw = gt_rgb.shape[:2]
            ph, pw = pano_rgb.shape[:2]

            # Dựng mask A và mask B trên canvas V0
            mask_a_c = np.zeros((ph, pw), dtype=np.uint8)
            off_x, off_y = -origin_x, -origin_y
            ya0, ya1 = max(0, off_y), min(ph, off_y + h_p)
            xa0, xa1 = max(0, off_x), min(pw, off_x + w_p)
            if ya1 > ya0 and xa1 > xa0:
                mask_a_c[ya0:ya1, xa0:xa1] = 255

            src_mask_b = np.full((h_p, w_p), 255, dtype=np.uint8)
            mask_b_c = cv2.warpPerspective(
                src_mask_b,
                translation @ h_v0,
                (pw, ph),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            v0_valid_c = (mask_a_c > 0) | (mask_b_c > 0)
            v0_overlap_c = (mask_a_c > 0) & (mask_b_c > 0)

            # Đặt canvas V0 vào hệ tọa độ GT tại (gx0, gy0) = (x_a0 + origin_x, y_a0 + origin_y)
            gx0 = x_a0 + origin_x
            gy0 = y_a0 + origin_y

            dst_x0 = max(0, gx0)
            dst_y0 = max(0, gy0)
            dst_x1 = min(gw, gx0 + pw)
            dst_y1 = min(gh, gy0 + ph)

            src_x0 = dst_x0 - gx0
            src_y0 = dst_y0 - gy0
            src_x1 = src_x0 + (dst_x1 - dst_x0)
            src_y1 = src_y0 + (dst_y1 - dst_y0)

            v0_in_gt = np.zeros_like(gt_rgb)
            v0_valid_gt = np.zeros((gh, gw), dtype=bool)
            v0_overlap_gt = np.zeros((gh, gw), dtype=bool)

            if dst_x1 > dst_x0 and dst_y1 > dst_y0:
                v0_in_gt[dst_y0:dst_y1, dst_x0:dst_x1] = pano_rgb[src_y0:src_y1, src_x0:src_x1]
                v0_valid_gt[dst_y0:dst_y1, dst_x0:dst_x1] = v0_valid_c[src_y0:src_y1, src_x0:src_x1]
                v0_overlap_gt[dst_y0:dst_y1, dst_x0:dst_x1] = v0_overlap_c[src_y0:src_y1, src_x0:src_x1]

            # Dựng mask GT chuẩn trên khung GT
            gt_mask_a = np.zeros((gh, gw), dtype=bool)
            gt_mask_a[y_a0:y_a1, x_a0:x_a1] = True
            gt_mask_b = (
                cv2.warpPerspective(
                    src_mask_b,
                    h_b_to_gt,
                    (gw, gh),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                > 0
            )
            gt_valid = gt_mask_a | gt_mask_b
            gt_overlap = gt_mask_a & gt_mask_b

            # Tính Mask IoU (kể cả phần pixel V0 bị tràn ra ngoài khung GT)
            total_v0_valid_px = int(v0_valid_c.sum())
            in_gt_v0_valid_px = int(v0_valid_gt.sum())
            outside_gt_px = max(0, total_v0_valid_px - in_gt_v0_valid_px)

            inter_px = int((v0_valid_gt & gt_valid).sum())
            union_px = int((v0_valid_gt | gt_valid).sum()) + outside_gt_px
            mask_iou = float(inter_px / max(1, union_px))

            eval_mask = v0_valid_gt & gt_valid
            eval_overlap = v0_overlap_gt & gt_overlap

            psnr_db = _compute_masked_psnr(v0_in_gt, gt_rgb, eval_mask)
            ssim_val = _compute_masked_ssim(v0_in_gt, gt_rgb, eval_mask)
            overlap_ncc = _compute_masked_ncc(v0_in_gt, gt_rgb, eval_overlap)
        except Exception:
            pass

        base_rec.update(
            {
                "keypoints_left": int(brow["keypoints_left"]),
                "keypoints_right": int(brow["keypoints_right"]),
                "raw_matches": int(brow["raw_matches"]),
                "inliers": int(brow["inliers"]),
                "inlier_ratio_pct": float(brow["inlier_ratio_pct"]),
                "avg_inlier_error_px": float(brow["avg_inlier_error"]),
                "mace_px": round(mace_px, 4),
                "max_corner_err_px": round(max_corner_err_px, 4),
                "frob_h_err": round(frob_err, 4),
                "psnr_db": round(psnr_db, 2) if np.isfinite(psnr_db) else np.nan,
                "ssim": round(ssim_val, 4) if np.isfinite(ssim_val) else np.nan,
                "overlap_ncc": round(overlap_ncc, 4) if np.isfinite(overlap_ncc) else np.nan,
                "mask_iou": round(mask_iou, 4) if np.isfinite(mask_iou) else np.nan,
                "geometric_pass": bool(np.isfinite(mace_px) and mace_px < 10.0),
            }
        )
        rows.append(base_rec)

    eval_df = pd.DataFrame(rows)
    out_csv = root / "output" / "v0_datasets" / "v0_datasets_gt_evaluation.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return eval_df


def build_single_pair_correctness_table(eval_df: pd.DataFrame, pair_id: str = "site_01_pair_01", size: str = "small") -> pd.DataFrame:
    """Tạo bảng kiểm chứng chi tiết 1 cặp ảnh (cùng định dạng Mục 5.1 của `Group03_Midterm.ipynb`)."""
    r = eval_df[(eval_df["pair_id"] == pair_id) & (eval_df["size"] == size)].iloc[0]
    return pd.DataFrame(
        [
            ("Cặp ảnh kiểm chứng (Synthetic Ground Truth)", f"{r['pair_id']} — {r['site']} ({r['size']}, {r['resolution']})"),
            ("Số keypoints (Ảnh A / Ảnh B)", f"{int(r['keypoints_left'])} / {int(r['keypoints_right'])}"),
            ("Số cặp match sau Lowe's Ratio Test", f"{int(r['raw_matches'])}"),
            ("Số Inliers / Tỉ lệ đồng thuận", f"{int(r['inliers'])} / {int(r['raw_matches'])} ({r['inlier_ratio_pct']:.1f}%)"),
            ("Sai số chiếu trung bình trên Inliers", f"{r['avg_inlier_error_px']:.4f} px"),
            ("Sai số chiếu 4 góc ảnh B (MACE — Mean / Max)", f"{r['mace_px']:.4f} px / {r['max_corner_err_px']:.4f} px"),
            ("Sai số chuẩn Frobenius ||H_V0 - H_GT||_F", f"{r['frob_h_err']:.4f}"),
            ("Chất lượng ảnh toàn cảnh vs GT 1:1 (PSNR / SSIM)", f"{r['psnr_db']:.2f} dB / {r['ssim']:.4f}"),
            ("Độ khớp vùng chồng lấp (Overlap NCC / Mask IoU)", f"{r['overlap_ncc']:.4f} / {r['mask_iou']:.4f}"),
        ],
        columns=["Chỉ số kiểm chứng độ chính xác (V0 vs Ground Truth)", "Giá trị đo được"],
    )


def build_gt_summary_by_category(eval_df: pd.DataFrame) -> pd.DataFrame:
    """Bảng tổng hợp độ chính xác trung bình theo (size × category)."""
    rows = []
    for sz in SIZE_ORDER:
        for cat in ("standard", "challenging"):
            sub = eval_df[(eval_df["size"] == sz) & (eval_df["category"] == cat)]
            ok = sub[sub["status"] == "ok"]
            passed = sub[sub["geometric_pass"] == True]  # noqa: E712
            rows.append(
                {
                    "Bộ": f"{sz} ({EXPECTED_PAIR_RES[sz][0]}×{EXPECTED_PAIR_RES[sz][1]})",
                    "Nhóm": cat,
                    "Chạy thành công": f"{len(ok)}/{len(sub)}",
                    "Đạt hình học (MACE<10px)": f"{len(passed)}/{len(sub)}",
                    "Inlier Ratio TB (%)": round(float(ok["inlier_ratio_pct"].mean()), 2) if len(ok) else np.nan,
                    "MACE TB (px)": round(float(ok["mace_px"].mean()), 3) if len(ok) else np.nan,
                    "PSNR TB (dB)": round(float(ok["psnr_db"].mean()), 2) if len(ok) else np.nan,
                    "SSIM TB": round(float(ok["ssim"].mean()), 4) if len(ok) else np.nan,
                    "Overlap NCC TB": round(float(ok["overlap_ncc"].mean()), 4) if len(ok) else np.nan,
                    "Mask IoU TB": round(float(ok["mask_iou"].mean()), 4) if len(ok) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def show_gt_vs_v0_comparison(
    datasets_dir: Path,
    eval_df: pd.DataFrame,
    df_bench: pd.DataFrame,
    pair_ids: list[str],
    size: str = "small",
) -> None:
    """Hiển thị so sánh trực quan 2 cột: Panorama V0 vs Ảnh Ground Truth (cắt vùng bao) cho các cặp chọn lọc."""
    datasets_dir = Path(datasets_dir).resolve()
    root = bu.find_project_root(datasets_dir)
    meta, _ = load_metadata(datasets_dir)

    n = len(pair_ids)
    fig, axes = plt.subplots(n, 2, figsize=(15, 3.8 * n))
    if n == 1:
        axes = np.array([axes])

    for i, pid in enumerate(pair_ids):
        er = eval_df[(eval_df["pair_id"] == pid) & (eval_df["size"] == size)].iloc[0]
        br = df_bench[(df_bench["pair_id"] == pid) & (df_bench["size"] == size)].iloc[0]
        mr = meta[(meta["pair_id"] == pid) & (meta["size"] == size)].iloc[0]

        ax_v0, ax_gt = axes[i, 0], axes[i, 1]
        if br["status"] == "ok" and br["output_image"]:
            with Image.open(root / br["output_image"]) as im:
                ax_v0.imshow(im.convert("RGB"))
            ax_v0.set_title(
                f"V0 Panorama · {pid} ({er['category']}) | "
                f"MACE={er['mace_px']:.2f}px, PSNR={er['psnr_db']:.1f}dB, SSIM={er['ssim']:.3f}, IoU={er['mask_iou']:.3f}",
                fontsize=9.5,
                fontweight="bold",
            )
        else:
            ax_v0.text(0.5, 0.5, f"FAILED\n{br.get('error_msg', '')}", ha="center", va="center", fontsize=11, color="red")
            ax_v0.set_title(f"V0 Panorama · {pid} ({er['category']}) — FAILED", fontsize=9.5, fontweight="bold")
        ax_v0.axis("off")

        with Image.open(datasets_dir / mr["gt_image"]) as im:
            gt_rgb = np.array(im.convert("RGB"))
        pjson = json.loads((datasets_dir / mr["pair_json"]).read_text(encoding="utf-8"))
        x0, y0, x1, y1 = pjson["crop_box_a_in_gt"]
        quad = np.array(pjson["quad_b_in_gt"], dtype=np.float64)
        bx0 = max(0, int(np.floor(min(x0, quad[:, 0].min()))))
        by0 = max(0, int(np.floor(min(y0, quad[:, 1].min()))))
        bx1 = min(gt_rgb.shape[1], int(np.ceil(max(x1, quad[:, 0].max()))))
        by1 = min(gt_rgb.shape[0], int(np.ceil(max(y1, quad[:, 1].max()))))
        ax_gt.imshow(gt_rgb[by0:by1, bx0:bx1])
        ax_gt.set_title(
            f"Ground Truth Crop (1:1) · {er['site']} | Overlap={er['overlap_pct']:.1f}%, θ={er['rotation_deg']:+.2f}°",
            fontsize=9.5,
            fontweight="bold",
        )
        ax_gt.axis("off")

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 5. Bảng thời gian chi tiết, So sánh 6 Stage, Amdahl & Biểu đồ (Mục 5.2–5.4)
# ---------------------------------------------------------------------------

def build_size_timing_table(df: pd.DataFrame, size: str) -> pd.DataFrame:
    """Tái sử dụng bảng đo thời gian đầy đủ 6 Stage + toàn bộ hàm con từ `benchmark_utils`."""
    return bu.build_size_timing_table(df, size)


def style_size_timing_table(table_df: pd.DataFrame):
    """Tái sử dụng bộ định dạng in đậm Tổng Stage / Tổng Pipeline từ `benchmark_utils`."""
    return bu.style_size_timing_table(table_df)


def build_stage_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    """Bảng so sánh 6 Stage qua 3 độ phân giải của `datasets/` (640×360, 960×540, 1920×1080)."""
    ok_df = df[df["status"] == "ok"].copy()
    means_by_size = {
        sz: ok_df[ok_df["size"] == sz].mean(numeric_only=True)
        for sz in SIZE_ORDER
    }

    rows = []
    for key, label in bu.STAGE_MAIN_ROWS + [("total_kernel_ms", "Tổng thời gian Pipeline (Pure Compute)")]:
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
    """Tính tỉ lệ song song hóa p và giới hạn Amdahl S_max = 1 / (1 - p) trên 3 kích thước `datasets/`."""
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


def plot_stage_timing_comparison(df: pd.DataFrame) -> None:
    """Vẽ 2 biểu đồ cạnh nhau: thời gian tuyệt đối (thang log) và tỉ trọng (%) 6 Stage trên `datasets/`."""
    ok_df = df[df["status"] == "ok"].copy()
    sizes = SIZE_ORDER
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
    ax1.set_title("So sánh thời gian chạy từng Stage theo độ phân giải (datasets/)", fontweight="bold")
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
    datasets_dir: Path,
    df: pd.DataFrame,
    size: str = "small",
    ncols: int = 2,
) -> None:
    """Hiển thị gallery ảnh Panorama V0 đã lưu trong `output/v0_datasets/{size}/`."""
    root = bu.find_project_root(datasets_dir)
    sub = df[df["size"] == size].sort_values(["category", "pair_id"], ascending=[False, True]).reset_index(drop=True)
    n = len(sub)
    if n == 0:
        return
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4.0 * nrows))
    axes_flat = np.array(axes).reshape(-1)

    for idx, row in sub.iterrows():
        ax = axes_flat[idx]
        if row["status"] == "ok" and row["output_image"]:
            img_path = root / row["output_image"]
            with Image.open(img_path) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(
                f"{row['pair_id']} · {row['site']} ({row['category']}) | "
                f"Canvas: {int(row['panorama_w'])}×{int(row['panorama_h'])} | "
                f"Inliers: {int(row['inliers'])}/{int(row['raw_matches'])} | "
                f"Total: {row['total_kernel_ms']:.1f} ms",
                fontsize=9.2,
                fontweight="bold",
            )
        else:
            ax.text(0.5, 0.5, f"FAILED\n{row.get('error_msg', '')}", ha="center", va="center", color="red")
            ax.set_title(f"{row['pair_id']} · {row['site']} ({row['category']}) — FAILED", fontsize=9.2, fontweight="bold")
        ax.axis("off")

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].axis("off")

    ok_cnt = int((sub["status"] == "ok").sum())
    fig.suptitle(
        f"Kết quả ảnh Panorama V0 lưu trong output/v0_datasets/{size}/ ({ok_cnt}/{len(sub)} site thành công)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.show()
