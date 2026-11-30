"""
@file generate_synthetic_pairs.py
@brief Generate 16:9 Ground Truth images (`datasets/gt/`) from `datasets/raw/` and
       synthetic (left, right) stereo/panorama pairs (`datasets/processed/`) at exact
       assignment resolutions:
         - small : pair 1280x720  <-> GT 2560x1440
         - medium: pair 1920x1080 <-> GT 3840x2160
         - large : pair 3840x2160 <-> GT 7680x4320
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "datasets"
GT_DIR = DATASETS_DIR / "gt"
PROCESSED_DIR = DATASETS_DIR / "processed"
GT_META_PATH = GT_DIR / "gt_metadata.csv"

# Pair resolution is exactly 0.5x of GT resolution so stitched panoramas align 1:1
# inside GT while pairs match assignment specs: 1280x720 / 1920x1080 / 3840x2160.
PAIR_SCALE = 0.5
SIZE_ORDER = ["small", "medium", "large"]
SIZE_RANK = {"small": 0, "medium": 1, "large": 2}
GT_TARGET_RES = {
    "small": (2560, 1440),
    "medium": (3840, 2160),
    "large": (7680, 4320),
}

# Base deterministic seed for reproducibility across runs
BASE_SEED = 20261025

# Static site definitions matching datasets/raw/
SITES: list[dict[str, Any]] = [
    {
        "pair_id": "site_01_pair_01",
        "site_id": "site_01",
        "site": "Sân pickleball",
        "category": "standard",
        "raw_gt": "raw/standard/site_01/pair_01/site_01_pair_01_gt_raw.jpg",
        "original_filename": "Bản sao của IMG_20261011_064446.jpg",
        "capture_time": "2026-10-11T06:44:46",
        "capture_time_basis": "EXIF camera-local time; timezone not recorded",
        "crop_box": [0, 1184, 3072, 2912],
        "apply_exif_transpose": False,  # EXIF orientation=0 invalid; pixels already upright
        "base_capture_note": "Quan sát trực quan: sân pickleball, ảnh gốc chụp dọc, ngược nắng và flare; EXIF orientation=0 không hợp lệ, giữ nguyên ảnh dọc đúng chiều.",
        "failure_reason": "",
    },
    {
        "pair_id": "site_02_pair_01",
        "site_id": "site_02",
        "site": "Sân vận động",
        "category": "standard",
        "raw_gt": "raw/standard/site_02/pair_01/site_02_pair_01_gt_raw.jpg",
        "original_filename": "Bản sao của IMG_20261011_070015.jpg",
        "capture_time": "2026-10-11T07:00:16",
        "capture_time_basis": "EXIF camera-local time; timezone not recorded",
        "crop_box": [0, 384, 4096, 2688],
        "apply_exif_transpose": True,
        "base_capture_note": "Quan sát trực quan: ngoài trời buổi sáng, khán đài sân vận động, ánh sáng thuận và bầu trời rõ.",
        "failure_reason": "",
    },
    {
        "pair_id": "site_03_pair_01",
        "site_id": "site_03",
        "site": "Sân bóng rổ",
        "category": "challenging",
        "raw_gt": "raw/challenging/site_03/pair_01/site_03_pair_01_gt_raw.jpg",
        "original_filename": "IMG_20261025_071624.jpg",
        "capture_time": "2026-10-25T07:16:24",
        "capture_time_basis": "EXIF camera-local time; timezone not recorded",
        "crop_box": [0, 306, 3264, 2142],
        "apply_exif_transpose": True,
        "base_capture_note": "Quan sát trực quan: sân bóng rổ ngoài trời, ngược sáng mạnh kèm lóa nắng (flare), tán cây tối và độ tương phản cao.",
        "failure_reason": "Nguy cơ dự kiến: ngược sáng mạnh và flare làm mất chi tiết cục bộ và sai lệch tương phản.",
    },
    {
        "pair_id": "site_04_pair_01",
        "site_id": "site_04",
        "site": "Ngoài sân nhà thi đấu",
        "category": "standard",
        "raw_gt": "raw/standard/site_04/pair_01/site_04_pair_01_gt_raw.jpg",
        "original_filename": "IMG_20261025_071803.jpg",
        "capture_time": "2026-10-25T07:18:03",
        "capture_time_basis": "EXIF camera-local time; timezone not recorded",
        "crop_box": [0, 306, 3264, 2142],
        "apply_exif_transpose": True,
        "base_capture_note": "Quan sát trực quan: ngoài sân trước nhà thi đấu mái vòm, cây ở tiền cảnh và mặt tiền tòa nhà ở hậu cảnh.",
        "failure_reason": "",
    },
    {
        "pair_id": "site_05_pair_01",
        "site_id": "site_05",
        "site": "Đường chạy",
        "category": "standard",
        "raw_gt": "raw/standard/site_05/pair_01/site_05_pair_01_gt_raw.jpg",
        "original_filename": "IMG_20261025_071911.jpg",
        "capture_time": "2026-10-25T07:19:11",
        "capture_time_basis": "EXIF camera-local time; timezone not recorded",
        "crop_box": [0, 306, 3264, 2142],
        "apply_exif_transpose": True,
        "base_capture_note": "Quan sát trực quan: lối đi/đường chạy giữa bãi cỏ và hàng cây ngoài trời, ánh sáng buổi sáng rõ.",
        "failure_reason": "",
    },
    {
        "pair_id": "site_06_pair_01",
        "site_id": "site_06",
        "site": "Khán đài sân vận động",
        "category": "challenging",
        "raw_gt": "raw/challenging/site_06/pair_01/site_06_pair_01_gt_raw.jpg",
        "original_filename": "IMG_20261025_071958.jpg",
        "capture_time": "2026-10-25T07:19:58",
        "capture_time_basis": "EXIF camera-local time; timezone not recorded",
        "crop_box": [0, 306, 3264, 2142],
        "apply_exif_transpose": True,
        "base_capture_note": "Quan sát trực quan: khán đài sân vận động ngoài trời, chụp trực diện mặt trời gây chói sáng và flare mạnh.",
        "failure_reason": "Nguy cơ dự kiến: chói mặt trời trực diện gây bão hòa vùng trời và suy giảm đặc trưng vùng khán đài.",
    },
    {
        "pair_id": "site_07_pair_01",
        "site_id": "site_07",
        "site": "Ngoài đường",
        "category": "challenging",
        "raw_gt": "raw/challenging/site_07/pair_01/site_07_pair_01_gt_raw.jpg",
        "original_filename": "IMG_20261025_082131.jpg",
        "capture_time": "2026-10-25T08:21:31",
        "capture_time_basis": "EXIF camera-local time; timezone not recorded",
        "crop_box": [0, 306, 3264, 2142],
        "apply_exif_transpose": True,
        "base_capture_note": "Quan sát trực quan: ngoài đường trước cổng cơ quan, có ô tô, người đi bộ chuyển động và hai thân cây lớn ở tiền cảnh.",
        "failure_reason": "Nguy cơ dự kiến: vật thể chuyển động (xe, người đi bộ) và chênh lệch độ sâu mạnh từ thân cây tiền cảnh.",
    },
    {
        "pair_id": "site_08_pair_01",
        "site_id": "site_08",
        "site": "Lối đi hàng cây",
        "category": "standard",
        "raw_gt": "raw/standard/site_08/pair_01/site_08_pair_01_gt_raw.jpg",
        "original_filename": "IMG_20261025_082406.jpg",
        "capture_time": "2026-10-25T08:24:06",
        "capture_time_basis": "EXIF camera-local time; timezone not recorded",
        "crop_box": [0, 306, 3264, 2142],
        "apply_exif_transpose": True,
        "base_capture_note": "Quan sát trực quan: lối đi đối xứng giữa hai hàng cây xanh trong sân trường, có vùng nắng và bóng râm xen kẽ.",
        "failure_reason": "",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_gt_images() -> list[dict[str, Any]]:
    """Regenerate datasets/gt/{small,medium,large} from datasets/raw/ at 2560x1440 / 3840x2160 / 7680x4320."""
    for sz in SIZE_ORDER:
        sz_dir = GT_DIR / sz
        if sz_dir.exists():
            shutil.rmtree(sz_dir)

    gt_rows: list[dict[str, Any]] = []
    for sz in SIZE_ORDER:
        gt_w, gt_h = GT_TARGET_RES[sz]
        res_str = f"{gt_w}x{gt_h}"
        for s in SITES:
            raw_path = DATASETS_DIR / s["raw_gt"]
            with Image.open(raw_path) as im_raw:
                if s["apply_exif_transpose"]:
                    im_raw = ImageOps.exif_transpose(im_raw)
                im_rgb = im_raw.convert("RGB")
                raw_w, raw_h = im_rgb.size
                x0, y0, x1, y1 = s["crop_box"]
                crop_w, crop_h = x1 - x0, y1 - y0
                assert crop_w * 9 == crop_h * 16, f"Crop {crop_w}x{crop_h} is not 16:9"
                cropped = im_rgb.crop((x0, y0, x1, y1))
                resized = cropped.resize((gt_w, gt_h), Image.Resampling.LANCZOS)

            out_dir = GT_DIR / sz / s["category"]
            out_dir.mkdir(parents=True, exist_ok=True)
            gt_img_rel = f"gt/{sz}/{s['category']}/{s['pair_id']}_gt_{res_str}.jpg"
            gt_json_rel = f"gt/{sz}/{s['category']}/{s['pair_id']}_gt_{res_str}.json"
            gt_img_path = DATASETS_DIR / gt_img_rel
            gt_json_path = DATASETS_DIR / gt_json_rel

            resized.save(gt_img_path, format="JPEG", quality=95, subsampling=0)
            file_mb = round(gt_img_path.stat().st_size / (1024.0 ** 2), 2)
            resize_scale = gt_w / float(crop_w)
            upscaled = resize_scale > 1.0001

            capture_note = s["base_capture_note"]
            if upscaled:
                capture_note += (
                    f" Bản {sz} phóng {resize_scale:.2f} lần từ crop {crop_w}x{crop_h};"
                    " không tạo thêm chi tiết thật."
                )

            gt_payload = {
                "pair_id": s["pair_id"],
                "site_id": s["site_id"],
                "site": s["site"],
                "size": sz,
                "category": s["category"],
                "resolution": res_str,
                "width": gt_w,
                "height": gt_h,
                "raw_gt": s["raw_gt"],
                "original_filename": s["original_filename"],
                "raw_width": raw_w,
                "raw_height": raw_h,
                "capture_time": s["capture_time"],
                "capture_time_basis": s["capture_time_basis"],
                "crop_box": s["crop_box"],
                "resize_scale": round(resize_scale, 6),
                "upscaled": upscaled,
                "file_size_mb": file_mb,
                "sha256": sha256_file(gt_img_path),
            }
            gt_json_path.write_text(
                json.dumps(gt_payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            gt_rows.append(
                {
                    "pair_id": s["pair_id"],
                    "site_id": s["site_id"],
                    "site": s["site"],
                    "category": s["category"],
                    "size": sz,
                    "resolution": res_str,
                    "width": gt_w,
                    "height": gt_h,
                    "gt_image": gt_img_rel,
                    "gt_json": gt_json_rel,
                    "raw_gt": s["raw_gt"],
                    "original_filename": s["original_filename"],
                    "capture_time": s["capture_time"],
                    "capture_time_basis": s["capture_time_basis"],
                    "crop_box": json.dumps(s["crop_box"]),
                    "resize_scale": f"{resize_scale:.6f}",
                    "upscaled": "true" if upscaled else "false",
                    "file_size_mb": file_mb,
                    "capture_note": capture_note,
                    "failure_reason": s["failure_reason"],
                }
            )

    fieldnames = list(gt_rows[0].keys())
    with GT_META_PATH.open("w", encoding="utf-8-sig", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(gt_rows)
    print(f"Generated {len(gt_rows)} GT images + JSONs and wrote {GT_META_PATH}")
    return gt_rows


def sample_site_transform_spec(site_id: str, category: str) -> dict[str, Any]:
    """Sample deterministic normalized transform parameters for one site."""
    site_num = int(site_id.split("_")[-1])
    seed = BASE_SEED + site_num * 97
    rng = np.random.default_rng(seed)

    if category == "standard":
        difficulty = "level_1_standard"
        target_overlap = float(rng.uniform(0.42, 0.48))
        dy_norm = float(rng.uniform(-0.03, 0.03))

        rot_mag = float(rng.uniform(1.6, 3.4))
        rot_sign = -1.0 if rng.random() < 0.5 else 1.0
        rotation_deg = rot_sign * rot_mag

        scale = float(rng.uniform(0.98, 1.02))
        jitter_limit = 0.024
        corner_jitter_norm = rng.uniform(-jitter_limit, jitter_limit, size=(4, 2)).tolist()

        alpha_sign = -1.0 if rng.random() < 0.5 else 1.0
        alpha = 1.0 + alpha_sign * float(rng.uniform(0.025, 0.06))
        beta_sign = -1.0 if rng.random() < 0.5 else 1.0
        beta = beta_sign * float(rng.uniform(3.0, 7.0))
        vignette_strength = 0.0
        blur_sigma = 0.0
        noise_sigma = 2.5
        jpeg_quality_right = 92
    else:
        difficulty = "level_2_challenging"
        target_overlap = float(rng.uniform(0.31, 0.35))
        dy_norm = float(rng.uniform(-0.05, 0.05))

        rot_mag = float(rng.uniform(4.5, 6.8))
        rot_sign = -1.0 if rng.random() < 0.5 else 1.0
        rotation_deg = rot_sign * rot_mag

        scale = float(rng.uniform(0.96, 1.04))
        jitter_limit = 0.048
        corner_jitter_norm = rng.uniform(-jitter_limit, jitter_limit, size=(4, 2)).tolist()

        alpha_sign = -1.0 if rng.random() < 0.5 else 1.0
        alpha = 1.0 + alpha_sign * float(rng.uniform(0.06, 0.12))
        beta_sign = -1.0 if rng.random() < 0.5 else 1.0
        beta = beta_sign * float(rng.uniform(6.0, 13.0))
        vignette_strength = float(rng.uniform(0.10, 0.14))
        blur_sigma = 0.65
        noise_sigma = 4.0
        jpeg_quality_right = 90

    dx_norm = 1.0 - target_overlap
    return {
        "seed": seed,
        "difficulty_level": difficulty,
        "target_overlap": round(target_overlap, 4),
        "dx_norm": round(dx_norm, 4),
        "dy_norm": round(dy_norm, 4),
        "rotation_deg": round(rotation_deg, 3),
        "scale": round(scale, 4),
        "corner_jitter_norm": [[round(float(x), 5), round(float(y), 5)] for x, y in corner_jitter_norm],
        "photometric_alpha": round(alpha, 4),
        "photometric_beta": round(beta, 3),
        "vignette_strength": round(vignette_strength, 4),
        "blur_sigma": blur_sigma,
        "noise_sigma": noise_sigma,
        "jpeg_quality_left": 95,
        "jpeg_quality_right": jpeg_quality_right,
    }


def compute_geometry(
    gt_w: int,
    gt_h: int,
    spec: dict[str, Any],
) -> tuple[int, int, tuple[int, int, int, int], np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute crop box for A, quad for B in GT, H_{B->G}, H_{B->A} (H_gt), and exact overlap %."""
    pair_w = int(round(gt_w * PAIR_SCALE))
    pair_h = int(round(gt_h * PAIR_SCALE))
    assert pair_w * 9 == pair_h * 16, f"Pair size {pair_w}x{pair_h} is not 16:9"

    dx_px = spec["dx_norm"] * pair_w
    dy_px = spec["dy_norm"] * pair_h

    span_w = pair_w + dx_px
    x_a0 = int(round((gt_w - span_w) * 0.5))
    y_a0 = int(round((gt_h - pair_h) * 0.5))
    crop_box_a = (x_a0, y_a0, x_a0 + pair_w, y_a0 + pair_h)

    corners_b = np.array(
        [
            [0.0, 0.0],
            [float(pair_w - 1), 0.0],
            [float(pair_w - 1), float(pair_h - 1)],
            [0.0, float(pair_h - 1)],
        ],
        dtype=np.float64,
    )

    cx_b = x_a0 + dx_px + (pair_w - 1) * 0.5
    cy_b = y_a0 + dy_px + (pair_h - 1) * 0.5

    theta = math.radians(spec["rotation_deg"])
    c, s = math.cos(theta), math.sin(theta)
    rot_scale = spec["scale"] * np.array([[c, -s], [s, c]], dtype=np.float64)

    centered = corners_b - np.array([(pair_w - 1) * 0.5, (pair_h - 1) * 0.5], dtype=np.float64)
    quad_b_gt = (centered @ rot_scale.T) + np.array([cx_b, cy_b], dtype=np.float64)

    jitter_norm = np.array(spec["corner_jitter_norm"], dtype=np.float64)
    quad_b_gt[:, 0] += jitter_norm[:, 0] * pair_w
    quad_b_gt[:, 1] += jitter_norm[:, 1] * pair_h

    margin = 3.0
    if not (
        np.all(quad_b_gt[:, 0] >= margin)
        and np.all(quad_b_gt[:, 0] <= gt_w - 1 - margin)
        and np.all(quad_b_gt[:, 1] >= margin)
        and np.all(quad_b_gt[:, 1] <= gt_h - 1 - margin)
    ):
        raise ValueError(
            f"Warped corners of B exceed GT bounds ({gt_w}x{gt_h}): {quad_b_gt.tolist()}"
        )

    h_b_to_gt = cv2.getPerspectiveTransform(
        corners_b.astype(np.float32), quad_b_gt.astype(np.float32)
    ).astype(np.float64)
    h_b_to_gt /= h_b_to_gt[2, 2]

    t_a_inv = np.array(
        [
            [1.0, 0.0, -float(x_a0)],
            [0.0, 1.0, -float(y_a0)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    h_b_to_a = t_a_inv @ h_b_to_gt
    h_b_to_a /= h_b_to_a[2, 2]

    poly_a = np.array(
        [
            [x_a0, y_a0],
            [x_a0 + pair_w - 1, y_a0],
            [x_a0 + pair_w - 1, y_a0 + pair_h - 1],
            [x_a0, y_a0 + pair_h - 1],
        ],
        dtype=np.float32,
    )
    poly_b = quad_b_gt.astype(np.float32)
    inter_area, _ = cv2.intersectConvexConvex(poly_a, poly_b)
    area_a = float(cv2.contourArea(poly_a))
    area_b = float(cv2.contourArea(poly_b))
    overlap_pct = 0.5 * (inter_area / area_a + inter_area / area_b) * 100.0

    return pair_w, pair_h, crop_box_a, quad_b_gt, h_b_to_gt, h_b_to_a, round(overlap_pct, 1)


def apply_photometric_perturbation(
    img_rgb: np.ndarray,
    spec: dict[str, Any],
    noise_seed: int,
) -> np.ndarray:
    """Apply realistic photometric/optical perturbations to image B."""
    arr = img_rgb.astype(np.float32)

    if spec["blur_sigma"] > 0.0:
        arr = cv2.GaussianBlur(arr, (0, 0), sigmaX=spec["blur_sigma"], sigmaY=spec["blur_sigma"])

    arr = arr * float(spec["photometric_alpha"]) + float(spec["photometric_beta"])

    vig = float(spec["vignette_strength"])
    if vig > 0.0:
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - (w - 1) * 0.5) / ((w - 1) * 0.5)
        ny = (yy - (h - 1) * 0.5) / ((h - 1) * 0.5)
        r2 = np.clip((nx * nx + ny * ny) * 0.5, 0.0, 1.0)
        mask = 1.0 - vig * r2
        arr *= mask[..., None]

    noise_sigma = float(spec["noise_sigma"])
    if noise_sigma > 0.0:
        rng = np.random.default_rng(noise_seed)
        noise = rng.normal(0.0, noise_sigma, size=arr.shape).astype(np.float32)
        arr += noise

    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def build_contact_sheet(pair_records: list[dict[str, Any]]) -> None:
    """Build contact_sheet.jpg showing all 8 small pairs (Left + Right side-by-side)."""
    small_recs = sorted(
        [r for r in pair_records if r["size"] == "small"],
        key=lambda r: r["pair_id"],
    )
    assert len(small_recs) == 8

    panel_w, panel_h = 640, 360
    header_h = 46
    row_h = header_h + panel_h
    gap_y = 4
    canvas_w = panel_w * 2
    canvas_h = len(small_recs) * row_h + (len(small_recs) - 1) * gap_y

    sheet = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)

    font_path = Path(r"C:\Windows\Fonts\segoeui.ttf")
    font = ImageFont.truetype(str(font_path), 19) if font_path.is_file() else ImageFont.load_default()

    for idx, r in enumerate(small_recs):
        y0 = idx * (row_h + gap_y)
        draw.rectangle([0, y0, canvas_w, y0 + header_h], fill=(28, 30, 36))

        label = (
            f"{r['pair_id']} | {r['category']} | {r['site']} | "
            f"overlap: {r['overlap_note']} | rot: {r['rotation_deg']:+.1f}°"
        )
        color = (235, 240, 245) if r["category"] == "standard" else (255, 200, 120)
        draw.text((14, y0 + 11), label, fill=color, font=font)

        with Image.open(DATASETS_DIR / r["left_image"]) as im_l:
            sheet.paste(im_l.convert("RGB").resize((panel_w, panel_h), Image.Resampling.LANCZOS), (0, y0 + header_h))
        with Image.open(DATASETS_DIR / r["right_image"]) as im_r:
            sheet.paste(im_r.convert("RGB").resize((panel_w, panel_h), Image.Resampling.LANCZOS), (panel_w, y0 + header_h))

        draw.line([(panel_w, y0 + header_h), (panel_w, y0 + row_h)], fill=(60, 65, 75), width=2)

    out_path = DATASETS_DIR / "contact_sheet.jpg"
    sheet.save(out_path, format="JPEG", quality=92, subsampling=0)
    print(f"Wrote {out_path} ({sheet.size[0]}x{sheet.size[1]})")


def build_root_metadata(pair_records: list[dict[str, Any]]) -> None:
    """Write datasets/metadata.csv aligned with data/metadata.csv schema."""
    sorted_recs = sorted(pair_records, key=lambda r: (r["pair_id"], SIZE_RANK[r["size"]]))
    fieldnames = [
        "pair_id",
        "category",
        "site",
        "left_image",
        "right_image",
        "resolution",
        "overlap_note",
        "capture_note",
        "failure_reason",
        "site_id",
        "size",
        "width",
        "height",
        "gt_image",
        "gt_json",
        "pair_json",
        "gt_resolution",
        "raw_gt",
        "original_filename",
        "capture_time",
        "capture_time_basis",
        "crop_box_gt",
        "crop_box_a_in_gt",
        "difficulty_level",
        "resize_scale",
        "upscaled",
    ]
    out_csv = DATASETS_DIR / "metadata.csv"
    with out_csv.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for r in sorted_recs:
            writer.writerow({k: r[k] for k in fieldnames})
    print(f"Wrote {out_csv} ({len(sorted_recs)} rows)")


def build_checksums() -> None:
    files = sorted(
        (
            p
            for p in DATASETS_DIR.rglob("*")
            if p.is_file() and p.name != "checksums.sha256"
        ),
        key=lambda p: p.relative_to(DATASETS_DIR).as_posix(),
    )
    lines = [
        f"{sha256_file(p)}  {p.relative_to(DATASETS_DIR).as_posix()}"
        for p in files
    ]
    out_sha = DATASETS_DIR / "checksums.sha256"
    out_sha.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_sha} ({len(lines)} entries)")


def main() -> None:
    # Step 1: Regenerate GT images at 2560x1440 / 3840x2160 / 7680x4320
    gt_rows = generate_gt_images()

    # Step 2: Clean old processed/{small,medium,large} before generating fresh pairs
    for sz in SIZE_ORDER:
        sz_dir = PROCESSED_DIR / sz
        if sz_dir.exists():
            shutil.rmtree(sz_dir)

    # Pre-sample one consistent normalized spec per site_id
    site_specs: dict[str, dict[str, Any]] = {}
    for r in gt_rows:
        sid = r["site_id"]
        if sid not in site_specs:
            site_specs[sid] = sample_site_transform_spec(sid, r["category"])

    pair_records: list[dict[str, Any]] = []

    for r in gt_rows:
        pair_id = r["pair_id"]
        site_id = r["site_id"]
        site = r["site"]
        category = r["category"]
        size = r["size"]
        gt_w, gt_h = int(r["width"]), int(r["height"])
        gt_img_rel = r["gt_image"]
        gt_json_rel = r["gt_json"]
        spec = site_specs[site_id]

        with Image.open(DATASETS_DIR / gt_img_rel) as im_gt:
            gt_rgb = np.array(im_gt.convert("RGB"), dtype=np.uint8)
        assert gt_rgb.shape[:2] == (gt_h, gt_w)

        pair_w, pair_h, crop_box_a, quad_b_gt, h_b_to_gt, h_b_to_a, overlap_pct = compute_geometry(
            gt_w, gt_h, spec
        )
        pair_res = f"{pair_w}x{pair_h}"

        # 1. Extract Left image (A) directly from GT using crop_box_a
        x0, y0, x1, y1 = crop_box_a
        img_a = gt_rgb[y0:y1, x0:x1].copy()

        # 2. Sample Right image (B) from GT using inverse projective map H_{B->G}
        img_b_clean = cv2.warpPerspective(
            gt_rgb,
            h_b_to_gt,
            (pair_w, pair_h),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # 3. Apply synthetic photometric/optical perturbations to image B
        noise_seed = spec["seed"] + SIZE_RANK[size] * 1009
        img_b = apply_photometric_perturbation(img_b_clean, spec, noise_seed=noise_seed)

        # 4. Save Left, Right, and pair JSON in datasets/processed/{size}/{category}/
        out_dir = PROCESSED_DIR / size / category
        out_dir.mkdir(parents=True, exist_ok=True)

        left_rel = f"processed/{size}/{category}/{pair_id}_left_{pair_res}.jpg"
        right_rel = f"processed/{size}/{category}/{pair_id}_right_{pair_res}.jpg"
        pair_json_rel = f"processed/{size}/{category}/{pair_id}_pair_{pair_res}.json"

        Image.fromarray(img_a, mode="RGB").save(
            DATASETS_DIR / left_rel,
            format="JPEG",
            quality=spec["jpeg_quality_left"],
            subsampling=0,
        )
        Image.fromarray(img_b, mode="RGB").save(
            DATASETS_DIR / right_rel,
            format="JPEG",
            quality=spec["jpeg_quality_right"],
            subsampling=0,
        )

        t_a_to_gt = [
            [1.0, 0.0, float(x0)],
            [0.0, 1.0, float(y0)],
            [0.0, 0.0, 1.0],
        ]
        payload = {
            "pair_id": pair_id,
            "site_id": site_id,
            "site": site,
            "category": category,
            "difficulty_level": spec["difficulty_level"],
            "size": size,
            "pair_resolution": pair_res,
            "pair_width": pair_w,
            "pair_height": pair_h,
            "gt_resolution": r["resolution"],
            "gt_width": gt_w,
            "gt_height": gt_h,
            "gt_image": gt_img_rel,
            "gt_json": gt_json_rel,
            "left_image": left_rel,
            "right_image": right_rel,
            "crop_box_a_in_gt": list(crop_box_a),
            "quad_b_in_gt": [[round(float(x), 4), round(float(y), 4)] for x, y in quad_b_gt],
            "overlap_pct": overlap_pct,
            "homography_b_to_a": [[float(v) for v in row] for row in h_b_to_a],
            "homography_b_to_gt": [[float(v) for v in row] for row in h_b_to_gt],
            "translation_a_to_gt": t_a_to_gt,
            "synthetic_params": {
                **spec,
                "noise_seed_for_size": noise_seed,
            },
            "left_sha256": sha256_file(DATASETS_DIR / left_rel),
            "right_sha256": sha256_file(DATASETS_DIR / right_rel),
        }
        (DATASETS_DIR / pair_json_rel).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        pair_records.append(
            {
                "pair_id": pair_id,
                "category": category,
                "site": site,
                "left_image": left_rel,
                "right_image": right_rel,
                "resolution": pair_res,
                "overlap_note": f"{overlap_pct:.1f}%",
                "capture_note": r["capture_note"],
                "failure_reason": r["failure_reason"],
                "site_id": site_id,
                "size": size,
                "width": pair_w,
                "height": pair_h,
                "gt_image": gt_img_rel,
                "gt_json": gt_json_rel,
                "pair_json": pair_json_rel,
                "gt_resolution": r["resolution"],
                "raw_gt": r["raw_gt"],
                "original_filename": r["original_filename"],
                "capture_time": r["capture_time"],
                "capture_time_basis": r["capture_time_basis"],
                "crop_box_gt": r["crop_box"],
                "crop_box_a_in_gt": json.dumps(list(crop_box_a)),
                "difficulty_level": spec["difficulty_level"],
                "resize_scale": r["resize_scale"],
                "upscaled": r["upscaled"],
                "rotation_deg": spec["rotation_deg"],
            }
        )

    print(f"Generated {len(pair_records)} synthetic pairs ({len(pair_records)*2} images + {len(pair_records)} JSONs)")
    build_root_metadata(pair_records)
    build_contact_sheet(pair_records)
    build_checksums()


if __name__ == "__main__":
    main()
