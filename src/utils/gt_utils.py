"""
@file gt_utils.py
@brief Python utilities for Ground Truth matrix verification and synthetic homography evaluation.
@authors Hoàng Ngọc (23120146)
@date 2026-10-26
"""

"""Tiện ích ghép 2 ảnh bằng thư viện OpenCV để tạo Ground Truth cho đồ án Panorama.

Thực hiện pipeline chuẩn trên hệ quy chiếu phẳng (Planar Homography B -> A):
1. Phát hiện đặc trưng và trích xuất descriptor bằng SIFT (`cv2.SIFT_create`).
2. So khớp đặc trưng bằng Brute-Force L2 (`cv2.BFMatcher`) kèm kiểm tra tỉ số Lowe (ratio test).
3. Ước lượng ma trận Homography 3x3 bằng RANSAC (`cv2.findHomography`).
4. Tính kích thước canvas chung, biến đổi phối cảnh (`cv2.warpPerspective` với nội suy song tuyến)
   và trộn biên mượt bằng Feather Blending (`cv2.distanceTransform`).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from PIL import Image

from . import dataset_utils as du

# ---------------------------------------------------------------------------
# Cấu trúc kết quả
# ---------------------------------------------------------------------------


@dataclass
class StitchResult:
    """Kết quả ghép một cặp ảnh bằng OpenCV."""

    pair_id: str
    size: str
    category: str
    resolution: str
    panorama_rgb: np.ndarray
    homography: np.ndarray
    translation: np.ndarray
    origin_x: int
    origin_y: int
    canvas_width: int
    canvas_height: int
    keypoints_a: int
    keypoints_b: int
    total_matches: int
    inlier_count: int
    inlier_ratio: float
    avg_inlier_error: float
    elapsed_ms: float
    warped_a_rgb: np.ndarray | None = None
    warped_b_rgb: np.ndarray | None = None
    mask_a: np.ndarray | None = None
    mask_b: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Hàm lõi ghép 2 ảnh bằng OpenCV
# ---------------------------------------------------------------------------


def _snap_near_integer(value: float) -> float:
    """Loại sai số dấu phẩy động rất nhỏ gần số nguyên trước khi floor/ceil."""
    nearest = round(value)
    tol = 16.0 * np.finfo(np.float64).eps * max(1.0, abs(value))
    return float(nearest) if abs(value - nearest) <= tol else float(value)


def compute_canvas_bounds(
    shape_a: tuple[int, int],
    shape_b: tuple[int, int],
    homography: np.ndarray,
    max_canvas_pixels: int = 200_000_000,
) -> tuple[int, int, int, int, np.ndarray]:
    """Tính khung canvas bao phủ ảnh A và 4 góc ảnh B sau phép chiếu H (B -> A).

    Trả về (origin_x, origin_y, canvas_width, canvas_height, translation_matrix).
    """
    h_a, w_a = shape_a[:2]
    h_b, w_b = shape_b[:2]

    h = np.asarray(homography, dtype=np.float64)
    scale = np.max(np.abs(h))
    if not np.all(np.isfinite(h)) or scale == 0.0:
        raise ValueError("Ma trận Homography không hợp lệ.")
    h = h / scale

    bx, by = float(w_b - 1), float(h_b - 1)
    corners_b = np.array([[0.0, 0.0], [bx, 0.0], [bx, by], [0.0, by]], dtype=np.float64)

    min_x, min_y = 0.0, 0.0
    max_x, max_y = float(w_a - 1), float(h_a - 1)
    first_w = 0.0

    for x, y in corners_b:
        w = h[2, 0] * x + h[2, 1] * y + h[2, 2]
        if abs(w) < 1e-12 or (first_w != 0.0 and np.signbit(w) != np.signbit(first_w)):
            raise ValueError("Ma trận Homography đưa ảnh qua vô cực (suy biến phối cảnh).")
        first_w = w
        px = (h[0, 0] * x + h[0, 1] * y + h[0, 2]) / w
        py = (h[1, 0] * x + h[1, 1] * y + h[1, 2]) / w
        min_x = min(min_x, px)
        min_y = min(min_y, py)
        max_x = max(max_x, px)
        max_y = max(max_y, py)

    origin_x = int(np.floor(_snap_near_integer(min_x)))
    origin_y = int(np.floor(_snap_near_integer(min_y)))
    canvas_w = int(np.ceil(_snap_near_integer(max_x)) - origin_x + 1)
    canvas_h = int(np.ceil(_snap_near_integer(max_y)) - origin_y + 1)

    if canvas_w <= 0 or canvas_h <= 0 or canvas_w * canvas_h > max_canvas_pixels:
        raise ValueError(f"Kích thước canvas ({canvas_w}x{canvas_h}) vượt giới hạn cho phép.")

    translation = np.array(
        [
            [1.0, 0.0, float(-origin_x)],
            [0.0, 1.0, float(-origin_y)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return origin_x, origin_y, canvas_w, canvas_h, translation


def feather_blend_opencv(
    warped_a: np.ndarray,
    warped_b: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> np.ndarray:
    """Trộn hai ảnh trên cùng canvas bằng Feather Blending dựa trên khoảng cách Manhattan tới biên."""
    pad_a = np.pad(mask_a, pad_width=1, mode="constant", constant_values=0)
    pad_b = np.pad(mask_b, pad_width=1, mode="constant", constant_values=0)

    weights_a = cv2.distanceTransform(pad_a, cv2.DIST_L1, 3)[1:-1, 1:-1]
    weights_b = cv2.distanceTransform(pad_b, cv2.DIST_L1, 3)[1:-1, 1:-1]

    panorama = np.zeros_like(warped_a, dtype=np.uint8)
    only_a = (mask_a > 0) & (mask_b == 0)
    only_b = (mask_b > 0) & (mask_a == 0)
    overlap = (mask_a > 0) & (mask_b > 0)

    panorama[only_a] = warped_a[only_a]
    panorama[only_b] = warped_b[only_b]

    if np.any(overlap):
        wa = weights_a[overlap][:, None].astype(np.float32)
        wb = weights_b[overlap][:, None].astype(np.float32)
        denom = wa + wb
        blended = np.rint(
            (wa * warped_a[overlap].astype(np.float32) + wb * warped_b[overlap].astype(np.float32)) / denom
        )
        panorama[overlap] = np.clip(blended, 0, 255).astype(np.uint8)

    return panorama


def stitch_pair_opencv(
    left_image: str | Path | np.ndarray,
    right_image: str | Path | np.ndarray,
    *,
    pair_id: str = "",
    size: str = "",
    category: str = "",
    nfeatures: int = 12000,
    ratio_thresh: float = 0.75,
    base_ransac_thresh: float = 4.0,
    ransac_seed: int = 42,
    max_canvas_pixels: int = 200_000_000,
    return_intermediates: bool = False,
) -> StitchResult:
    """Ghép hai ảnh (trái A: tham chiếu, phải B: warp về A) bằng thư viện OpenCV.

    Quy trình:
    - SIFT detectAndCompute trên ảnh xám của A và B.
    - BFMatcher (NORM_L2) + Lowe's ratio test (B -> A).
    - cv2.findHomography với RANSAC để tìm ma trận H (p_A ~ H * p_B).
    - cv2.warpPerspective (nội suy song tuyến INTER_LINEAR) đưa B về canvas chung với A.
    - Feather blending bằng cv2.distanceTransform.
    """
    if isinstance(left_image, (str, Path)):
        bgr_a = cv2.imread(str(left_image), cv2.IMREAD_COLOR)
        if bgr_a is None:
            raise FileNotFoundError(f"Không đọc được ảnh trái: {left_image}")
        img_a = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2RGB)
    else:
        img_a = np.asarray(left_image, dtype=np.uint8)

    if isinstance(right_image, (str, Path)):
        bgr_b = cv2.imread(str(right_image), cv2.IMREAD_COLOR)
        if bgr_b is None:
            raise FileNotFoundError(f"Không đọc được ảnh phải: {right_image}")
        img_b = cv2.cvtColor(bgr_b, cv2.COLOR_BGR2RGB)
    else:
        img_b = np.asarray(right_image, dtype=np.uint8)

    t0 = time.perf_counter()

    h_a, w_a = img_a.shape[:2]
    h_b, w_b = img_b.shape[:2]
    resolution = f"{w_a}x{h_a}"

    # 1. Tiền xử lý ảnh xám
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY)

    # 2. Phát hiện đặc trưng và trích xuất descriptor bằng SIFT
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    kp_a, des_a = sift.detectAndCompute(gray_a, None)
    kp_b, des_b = sift.detectAndCompute(gray_b, None)

    if des_a is None or des_b is None or len(kp_a) < 4 or len(kp_b) < 4:
        raise RuntimeError(f"Không đủ keypoint để ghép cặp ảnh {pair_id} ({resolution}).")

    # 3. So khớp đặc trưng bằng BFMatcher + Lowe's ratio test
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn_matches = bf.knnMatch(des_b, des_a, k=2)
    good_matches = [m for m, n in knn_matches if m.distance < ratio_thresh * n.distance]

    if len(good_matches) < 4:
        raise RuntimeError(
            f"Không đủ cặp match tốt ({len(good_matches)}) cho cặp ảnh {pair_id} ({resolution})."
        )

    pts_b = np.float64([kp_b[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts_a = np.float64([kp_a[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # 4. Ước lượng Homography bằng RANSAC (tỉ lệ ngưỡng theo độ phân giải chuẩn 1280px)
    scale_factor = max(1.0, w_a / 1280.0)
    ransac_thresh = base_ransac_thresh * scale_factor
    cv2.setRNGSeed(ransac_seed)
    homography, inlier_mask = cv2.findHomography(
        pts_b,
        pts_a,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_thresh,
        maxIters=2000,
        confidence=0.995,
    )

    if homography is None or inlier_mask is None or int(inlier_mask.sum()) < 4:
        raise RuntimeError(f"RANSAC không tìm được Homography hợp lệ cho {pair_id} ({resolution}).")

    homography = homography.astype(np.float64)
    if abs(homography[2, 2]) > 1e-12:
        homography = homography / homography[2, 2]

    inlier_flags = inlier_mask.ravel().astype(bool)
    inlier_count = int(inlier_flags.sum())
    total_matches = len(good_matches)
    inlier_ratio = float(inlier_count / total_matches)

    # Tính sai số chiếu trung bình trên tập inliers
    proj_pts_a = cv2.perspectiveTransform(pts_b[inlier_flags], homography)
    reproj_errors = np.linalg.norm(pts_a[inlier_flags] - proj_pts_a, axis=2).ravel()
    avg_inlier_error = float(np.mean(reproj_errors))

    # 5. Tính kích thước canvas và ma trận tịnh tiến T
    origin_x, origin_y, canvas_w, canvas_h, translation = compute_canvas_bounds(
        (h_a, w_a),
        (h_b, w_b),
        homography,
        max_canvas_pixels=max_canvas_pixels,
    )

    # 6. Warp ảnh A (tịnh tiến nguyên) và ảnh B (warpPerspective song tuyến) lên canvas
    warped_a = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    mask_a = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    off_x, off_y = -origin_x, -origin_y
    warped_a[off_y : off_y + h_a, off_x : off_x + w_a] = img_a
    mask_a[off_y : off_y + h_a, off_x : off_x + w_a] = 255

    transform_b = translation @ homography
    # Dùng BORDER_REPLICATE khi nội suy màu kết hợp mask nhị phân để tránh viền đen ở biên ảnh B
    warped_b_raw = cv2.warpPerspective(
        img_b,
        transform_b,
        (canvas_w, canvas_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    src_mask_b = np.full((h_b, w_b), 255, dtype=np.uint8)
    mask_b = cv2.warpPerspective(
        src_mask_b,
        transform_b,
        (canvas_w, canvas_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped_b = np.where(mask_b[..., None] > 0, warped_b_raw, 0)

    # 7. Trộn màu Feather Blending
    panorama_rgb = feather_blend_opencv(warped_a, warped_b, mask_a, mask_b)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return StitchResult(
        pair_id=pair_id,
        size=size,
        category=category,
        resolution=resolution,
        panorama_rgb=panorama_rgb,
        homography=homography,
        translation=translation,
        origin_x=origin_x,
        origin_y=origin_y,
        canvas_width=canvas_w,
        canvas_height=canvas_h,
        keypoints_a=len(kp_a),
        keypoints_b=len(kp_b),
        total_matches=total_matches,
        inlier_count=inlier_count,
        inlier_ratio=inlier_ratio,
        avg_inlier_error=avg_inlier_error,
        elapsed_ms=elapsed_ms,
        warped_a_rgb=warped_a if return_intermediates else None,
        warped_b_rgb=warped_b if return_intermediates else None,
        mask_a=mask_a if return_intermediates else None,
        mask_b=mask_b if return_intermediates else None,
    )


# ---------------------------------------------------------------------------
# Lưu trữ và tạo toàn bộ bộ dữ liệu Ground Truth trong data/gt/
# ---------------------------------------------------------------------------


def save_gt_result(
    result: StitchResult,
    gt_image_path: Path,
    gt_json_path: Path | None = None,
    jpeg_quality: int = 95,
) -> None:
    """Lưu ảnh panorama Ground Truth (JPEG RGB, quality 95, 4:4:4) và file JSON thông số."""
    gt_image_path = Path(gt_image_path)
    gt_image_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.fromarray(result.panorama_rgb, mode="RGB") as im:
        im.save(gt_image_path, format="JPEG", quality=jpeg_quality, subsampling=0)

    if gt_json_path is not None:
        gt_json_path = Path(gt_json_path)
        gt_json_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "pair_id": result.pair_id,
            "size": result.size,
            "category": result.category,
            "input_resolution": result.resolution,
            "canvas_width": result.canvas_width,
            "canvas_height": result.canvas_height,
            "origin_x": result.origin_x,
            "origin_y": result.origin_y,
            "keypoints_a": result.keypoints_a,
            "keypoints_b": result.keypoints_b,
            "total_matches": result.total_matches,
            "inlier_count": result.inlier_count,
            "inlier_ratio": round(result.inlier_ratio, 6),
            "avg_inlier_error": round(result.avg_inlier_error, 6),
            "elapsed_ms": round(result.elapsed_ms, 3),
            "homography": [[float(v) for v in row] for row in result.homography],
            "translation": [[float(v) for v in row] for row in result.translation],
        }
        gt_json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def generate_ground_truth_dataset(
    data_dir: str | Path,
    *,
    sizes: list[str] | None = None,
    categories: list[str] | None = None,
    nfeatures: int = 12000,
    ratio_thresh: float = 0.75,
    base_ransac_thresh: float = 4.0,
    ransac_seed: int = 42,
    save_json: bool = True,
) -> pd.DataFrame:
    """Chạy ghép ảnh bằng thư viện OpenCV cho toàn bộ các cặp trong metadata.csv và lưu vào data/gt/.

    Cấu trúc lưu:
      data/gt/<size>/<category>/<pair_id>_gt_<resolution>.jpg
      data/gt/<size>/<category>/<pair_id>_gt_<resolution>.json
      data/gt/gt_metadata.csv
    """
    data_dir = Path(data_dir)
    meta, _ = du.load_metadata(data_dir)

    if sizes is not None:
        meta = meta[meta["size"].isin(sizes)]
    if categories is not None:
        meta = meta[meta["category"].isin(categories)]

    # Sắp xếp theo thứ tự small -> medium -> large, rồi theo pair_id
    size_rank = {name: i for i, name in enumerate(du.SIZE_ORDER)}
    meta = meta.assign(_rank=meta["size"].map(size_rank)).sort_values(["_rank", "pair_id"]).drop(columns="_rank")

    rows: list[dict[str, Any]] = []
    gt_root = data_dir / "gt"
    gt_root.mkdir(parents=True, exist_ok=True)

    for _, row in meta.iterrows():
        pair_id = str(row["pair_id"])
        size = str(row["size"])
        category = str(row["category"])
        resolution = str(row["resolution"])

        left_path = data_dir / str(row["left_image"])
        right_path = data_dir / str(row["right_image"])

        rel_stem = f"gt/{size}/{category}/{pair_id}_gt_{resolution}"
        gt_img_rel = f"{rel_stem}.jpg"
        gt_json_rel = f"{rel_stem}.json"

        res = stitch_pair_opencv(
            left_path,
            right_path,
            pair_id=pair_id,
            size=size,
            category=category,
            nfeatures=nfeatures,
            ratio_thresh=ratio_thresh,
            base_ransac_thresh=base_ransac_thresh,
            ransac_seed=ransac_seed,
        )

        save_gt_result(
            res,
            data_dir / gt_img_rel,
            (data_dir / gt_json_rel) if save_json else None,
        )

        file_mb = (data_dir / gt_img_rel).stat().st_size / (1024**2)
        rows.append(
            {
                "pair_id": pair_id,
                "site": row["site"],
                "category": category,
                "size": size,
                "input_resolution": resolution,
                "left_image": row["left_image"],
                "right_image": row["right_image"],
                "gt_image": gt_img_rel,
                "gt_json": gt_json_rel if save_json else "",
                "canvas_width": res.canvas_width,
                "canvas_height": res.canvas_height,
                "canvas_resolution": f"{res.canvas_width}×{res.canvas_height}",
                "origin_x": res.origin_x,
                "origin_y": res.origin_y,
                "keypoints_a": res.keypoints_a,
                "keypoints_b": res.keypoints_b,
                "total_matches": res.total_matches,
                "inlier_count": res.inlier_count,
                "inlier_ratio_pct": round(res.inlier_ratio * 100.0, 2),
                "avg_inlier_error_px": round(res.avg_inlier_error, 3),
                "elapsed_ms": round(res.elapsed_ms, 1),
                "file_size_mb": round(file_mb, 2),
            }
        )

    df_gt = pd.DataFrame(rows)
    df_gt.to_csv(gt_root / "gt_metadata.csv", index=False, encoding="utf-8-sig")
    return df_gt


def summarize_gt_by_resolution(df_gt: pd.DataFrame) -> pd.DataFrame:
    """Bảng tổng hợp kết quả tạo Ground Truth theo 3 bộ độ phân giải (small, medium, large)."""
    rows = []
    for size in du.SIZE_ORDER:
        sub = df_gt[df_gt["size"] == size]
        if sub.empty:
            continue
        rows.append(
            {
                "Bộ": size,
                "Độ phân giải input": "×".join(map(str, du.EXPECTED_RES[size])),
                "Số ảnh GT": len(sub),
                "Matches TB": round(sub["total_matches"].mean(), 1),
                "Inliers TB": round(sub["inlier_count"].mean(), 1),
                "Tỉ lệ Inlier TB (%)": round(sub["inlier_ratio_pct"].mean(), 1),
                "Sai số chiếu TB (px)": round(sub["avg_inlier_error_px"].mean(), 3),
                "Thời gian ghép TB (ms)": round(sub["elapsed_ms"].mean(), 1),
                "Tổng dung lượng GT (MB)": round(sub["file_size_mb"].sum(), 2),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Hàm trực quan hóa kết quả Ground Truth trên Notebook
# ---------------------------------------------------------------------------


def show_gt_triplet(
    data_dir: str | Path,
    df_gt: pd.DataFrame,
    pair_id: str,
    size: str = "small",
) -> None:
    """Hiển thị ảnh Trái (A), ảnh Phải (B) và ảnh Panorama Ground Truth trên cùng một khung hình."""
    data_dir = Path(data_dir)
    row = df_gt[(df_gt["pair_id"] == pair_id) & (df_gt["size"] == size)].iloc[0]

    fig = plt.figure(figsize=(18, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.65], wspace=0.04)

    ax_l = fig.add_subplot(gs[0])
    ax_r = fig.add_subplot(gs[1])
    ax_gt = fig.add_subplot(gs[2])

    with Image.open(data_dir / row["left_image"]) as im_l:
        ax_l.imshow(im_l.convert("RGB"))
    ax_l.set_title(f"LEFT (A) · {row['input_resolution']}", fontsize=10)
    ax_l.axis("off")

    with Image.open(data_dir / row["right_image"]) as im_r:
        ax_r.imshow(im_r.convert("RGB"))
    ax_r.set_title(f"RIGHT (B) · {row['input_resolution']}", fontsize=10)
    ax_r.axis("off")

    with Image.open(data_dir / row["gt_image"]) as im_gt:
        ax_gt.imshow(im_gt.convert("RGB"))
    ax_gt.set_title(
        f"GROUND TRUTH (OpenCV) · {row['canvas_resolution']} · "
        f"inliers: {row['inlier_count']}/{row['total_matches']} ({row['inlier_ratio_pct']}%) · "
        f"err: {row['avg_inlier_error_px']} px",
        fontsize=10,
    )
    ax_gt.axis("off")

    fig.suptitle(
        f"{pair_id}  |  {row['site']}  |  {row['category']}  |  size: {size}",
        fontsize=13,
        fontweight="bold",
    )
    plt.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.02)
    plt.show()


def show_gt_gallery(
    data_dir: str | Path,
    df_gt: pd.DataFrame,
    size: str = "small",
    category: str | None = None,
    ncols: int = 2,
) -> None:
    """Hiển thị lưới toàn bộ ảnh Panorama Ground Truth của một độ phân giải."""
    data_dir = Path(data_dir)
    sub = df_gt[df_gt["size"] == size].copy()
    if category is not None:
        sub = sub[sub["category"] == category]
    sub = sub.sort_values("pair_id").reset_index(drop=True)

    n = len(sub)
    if n == 0:
        display(Markdown("*Không có ảnh Ground Truth nào khớp bộ lọc.*"))
        return

    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(9 * ncols, 4.4 * nrows), squeeze=False)

    for idx, (_, row) in enumerate(sub.iterrows()):
        ax = axes[idx // ncols][idx % ncols]
        with Image.open(data_dir / row["gt_image"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(
            f"{row['pair_id']} ({row['site']} · {row['category']})\n"
            f"Canvas: {row['canvas_resolution']} | Inliers: {row['inlier_count']}/{row['total_matches']} "
            f"| Reproj err: {row['avg_inlier_error_px']} px",
            fontsize=10,
        )
        ax.axis("off")

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    title_cat = f" — {category}" if category else ""
    fig.suptitle(f"Ground Truth Panoramas ({size}{title_cat})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()
