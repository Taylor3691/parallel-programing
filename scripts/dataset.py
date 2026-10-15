#!/usr/bin/env python3
"""Reproducible panorama dataset preparation, inspection, validation and packaging.

Authors: dataset contributor (name/student ID not supplied), assisted by Codex.
Original implementation. SIFT/ratio-test/RANSAC method reference:
https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html
This tool prepares benchmark inputs; its OpenCV diagnostics are not the team's V0.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

REQUIRED_COLUMNS = (
    "pair_id", "category", "site", "left_image", "right_image", "resolution",
    "overlap_note", "capture_note", "failure_reason",
)
EXTRA_COLUMNS = (
    "site_id", "size", "width", "height", "raw_left", "raw_right",
    "source_left", "source_right", "capture_time_left", "capture_time_right",
    "capture_time_basis", "crop_box", "resize_scale", "upscaled",
    "overlap_status", "overlap_left_percent", "overlap_right_percent",
    "overlap_basis", "visual_review_status",
)
RESOLUTIONS = {"small": [1280, 720], "medium": [1920, 1080], "large": [3840, 2160]}


def dump_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def relative_file(root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in name:
        raise ValueError(f"Expected dataset-relative path: {name}")
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes dataset: {name}")
    return path


def load_config(root: Path) -> dict:
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if config["resolutions"] != RESOLUTIONS:
        raise ValueError("Dataset must use exactly the three required resolutions")
    if config["jpeg"] != {"quality": 95, "subsampling": 0, "optimize": False, "progressive": False}:
        raise ValueError("JPEG settings must match the frozen processing recipe")
    pairs = config["pairs"]
    if len(pairs) != 8 or len({p["pair_id"] for p in pairs}) != 8:
        raise ValueError("Expected eight uniquely identified pairs")
    if Counter(p["category"] for p in pairs) != {"standard": 5, "challenging": 3}:
        raise ValueError("Expected five standard and three challenging pairs")
    for pair in pairs:
        review = pair.get("visual_review", {})
        if review.get("status") not in ("accepted", "rejected", "pending"):
            raise ValueError(f"Invalid visual review status: {pair['pair_id']}")
        if review.get("status") != "pending" and not review.get("note", "").strip():
            raise ValueError(f"Visual review needs an evidence-based note: {pair['pair_id']}")
        if pair["category"] == "challenging" and not pair["failure_reason"].strip():
            raise ValueError(f"Missing challenging reason: {pair['pair_id']}")
        for side in ("left", "right"):
            item = pair["images"][side]
            relative_file(root, item["source"])
            relative_file(root, item["raw"])
    return config


def image_path(pair: dict, side: str, size: str, resolution: list[int]) -> str:
    w, h = resolution
    return f"processed/{size}/{pair['category']}/{pair['pair_id']}_{side}_{w}x{h}.jpg"


def inspect_raw(path: Path) -> tuple[Image.Image, dict]:
    with Image.open(path) as original:
        exif = original.getexif()
        sub = exif.get_ifd(34665) if 34665 in exif else {}
        timestamp = sub.get(36867) or exif.get(306)
        if timestamp:
            timestamp = str(timestamp).replace(":", "-", 2).replace(" ", "T", 1)
        orientation = exif.get(274)
        info = {
            "stored_dimensions": list(original.size), "source_mode": original.mode,
            "orientation": orientation,
            "orientation_note": (
                "EXIF orientation 0 is invalid; visually upright portrait pixels retained."
                if orientation == 0 else "Applied valid EXIF orientation; absent orientation is identity."
            ),
            "capture_time": timestamp or "", "capture_time_basis": "EXIF camera-local time; timezone not recorded",
            "camera_make": str(exif.get(271, "")), "camera_model": str(exif.get(272, "")),
        }
        rgb = ImageOps.exif_transpose(original).convert("RGB")
        rgb.load()
    info["oriented_dimensions"] = list(rgb.size)
    return rgb, info


def corners(width: int, height: int) -> np.ndarray:
    # Continuous image bounds, so their polygon area is exactly width*height.
    return np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)


def project_polygon(poly: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.c_[poly.astype(np.float64), np.ones(len(poly))] @ matrix.T
    denominator = homogeneous[:, 2]
    if (np.abs(denominator) < 1e-8).any() or not ((denominator > 0).all() or (denominator < 0).all()):
        raise ValueError("Projective horizon crosses the image")
    projected = (homogeneous[:, :2] / denominator[:, None]).astype(np.float32)
    if not np.isfinite(projected).all() or not cv2.isContourConvex(projected):
        raise ValueError("Projected image is non-finite or non-convex")
    if cv2.contourArea(projected, oriented=True) <= 0:
        raise ValueError("Homography reflects or reverses image orientation")
    return projected


def overlap_geometry(matrix: np.ndarray, left_size: tuple[int, int], right_size: tuple[int, int]) -> dict:
    matrix = np.asarray(matrix, np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError("Singular or non-finite homography")
    if np.linalg.cond(matrix) > 1e12:
        raise ValueError("Ill-conditioned homography")
    inverse = np.linalg.inv(matrix)
    lp, rp = corners(*left_size), corners(*right_size)
    right_in_left, left_in_right = project_polygon(rp, matrix), project_polygon(lp, inverse)
    la, lpoly = cv2.intersectConvexConvex(lp, right_in_left, handleNested=True)
    ra, rpoly = cv2.intersectConvexConvex(rp, left_in_right, handleNested=True)
    left_percent = 100 * float(la) / (left_size[0] * left_size[1])
    right_percent = 100 * float(ra) / (right_size[0] * right_size[1])
    if not (0 < left_percent <= 100.001 and 0 < right_percent <= 100.001):
        raise ValueError("Images have no valid positive overlap")
    return {
        "left_percent": round(min(left_percent, 100), 4),
        "right_percent": round(min(right_percent, 100), 4),
        "left_polygon": lpoly.reshape(-1, 2).tolist(),
        "right_polygon": rpoly.reshape(-1, 2).tolist(),
    }


def estimate_overlap(left: np.ndarray, right: np.ndarray, settings: dict) -> tuple[dict, dict]:
    cv2.setNumThreads(1)
    cv2.setRNGSeed(settings["seed"])
    sift = cv2.SIFT_create(nfeatures=settings["max_keypoints"])
    kl, dl = sift.detectAndCompute(cv2.cvtColor(left, cv2.COLOR_RGB2GRAY), None)
    kr, dr = sift.detectAndCompute(cv2.cvtColor(right, cv2.COLOR_RGB2GRAY), None)
    result = {
        "method": "SIFT + mutual two-way Lowe ratio + RANSAC; H maps right to left",
        "diagnostic_resolution": list(left.shape[1::-1]),
        "keypoints_left": len(kl), "keypoints_right": len(kr),
        "matches": 0, "inliers": 0, "inlier_ratio": 0.0,
        "median_reprojection_error_px": None, "median_backward_error_px": None,
        "hull_coverage_left_percent": 0.0, "hull_coverage_right_percent": 0.0,
        "homography_right_to_left": None, "geometry": None,
        "status": "unreliable", "rejection_reasons": [],
    }
    context = {"left_keypoints": kl, "right_keypoints": kr, "matches": [], "mask": []}
    if dl is None or dr is None or len(dl) < 2 or len(dr) < 2:
        result["rejection_reasons"] = ["Không đủ descriptor để đối sánh hai chiều."]
        return result, context
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def ratio_filter(query, train):
        return [items[0] for items in bf.knnMatch(query, train, k=2)
                if len(items) == 2 and items[0].distance < settings["ratio_test"] * items[1].distance]

    backward = {(m.trainIdx, m.queryIdx) for m in ratio_filter(dl, dr)}
    matches = [m for m in ratio_filter(dr, dl) if (m.queryIdx, m.trainIdx) in backward]
    matches.sort(key=lambda m: (m.queryIdx, m.trainIdx))
    context["matches"] = matches
    result["matches"] = len(matches)
    if len(matches) < 4:
        result["rejection_reasons"] = ["Không đủ bốn match hai chiều để ước lượng homography."]
        return result, context
    points_right = np.float32([kr[m.queryIdx].pt for m in matches])
    points_left = np.float32([kl[m.trainIdx].pt for m in matches])
    matrix, mask = cv2.findHomography(
        points_right, points_left, cv2.RANSAC, settings["ransac_threshold_px"],
        maxIters=settings["ransac_max_iterations"], confidence=settings["ransac_confidence"],
    )
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        result["rejection_reasons"] = ["RANSAC không tìm được homography hữu hạn."]
        return result, context
    mask = mask.ravel().astype(bool)
    context["mask"] = mask.tolist()
    n_inliers = int(mask.sum())
    result.update(inliers=n_inliers, inlier_ratio=round(n_inliers / len(matches), 6),
                  homography_right_to_left=matrix.tolist())
    if n_inliers:
        predicted = cv2.perspectiveTransform(points_right[mask, None, :], matrix)[:, 0, :]
        error = np.linalg.norm(predicted - points_left[mask], axis=1)
        result["median_reprojection_error_px"] = round(float(np.median(error)), 6)
        for side, points, image in (("left", points_left, left), ("right", points_right, right)):
            area = cv2.contourArea(cv2.convexHull(points[mask])) if n_inliers >= 3 else 0
            result[f"hull_coverage_{side}_percent"] = round(100 * area / (image.shape[0] * image.shape[1]), 6)
    reasons = result["rejection_reasons"]
    if n_inliers < settings["min_inliers"]:
        reasons.append(f"Số inlier {n_inliers} < {settings['min_inliers']}.")
    if result["inlier_ratio"] < settings["min_inlier_ratio"]:
        reasons.append("Tỷ lệ inlier dưới ngưỡng tin cậy.")
    if result["median_reprojection_error_px"] is None or result["median_reprojection_error_px"] > settings["max_median_error_px"]:
        reasons.append("Sai số chiếu lại trung vị vượt ngưỡng.")
    for side in ("left", "right"):
        if result[f"hull_coverage_{side}_percent"] < settings["min_hull_coverage_percent"]:
            reasons.append(f"Inlier phủ dưới ngưỡng diện tích trên ảnh {side}.")
    try:
        result["geometry"] = overlap_geometry(matrix, left.shape[1::-1], right.shape[1::-1])
        if n_inliers:
            back = cv2.perspectiveTransform(points_left[mask, None, :], np.linalg.inv(matrix))[:, 0, :]
            backward_error = float(np.median(np.linalg.norm(back - points_right[mask], axis=1)))
            result["median_backward_error_px"] = round(backward_error, 6)
            if not np.isfinite(backward_error) or backward_error > settings["max_median_error_px"]:
                reasons.append("Sai số chiếu ngược vượt ngưỡng.")
    except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
        reasons.append(str(exc))
    if not reasons:
        result["status"] = "accepted"
    return result, context


def font(size: int = 20):
    for filename in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"):
        if Path(filename).is_file():
            return ImageFont.truetype(filename, size)
    return ImageFont.load_default(size=size)


def save_jpeg(image: Image.Image, path: Path, quality: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path, format="JPEG", quality=quality, subsampling=0, optimize=False, progressive=False)


def diagnostics(root: Path, pair: dict, left: np.ndarray, right: np.ndarray, result: dict, context: dict) -> dict:
    base = f"reports/{pair['pair_id']}"
    info = f"{pair['pair_id']} | {pair['site']} | algorithm: {result['status']}"
    stats = f"matches={result['matches']}  inliers={result['inliers']}  ratio={result['inlier_ratio']:.3f}  median error={result['median_reprojection_error_px']} px"
    matches = context["matches"]
    selected = [m for i, m in enumerate(matches) if context["mask"] and context["mask"][i]]
    verified = bool(selected)
    if not selected:
        selected = matches
    if len(selected) > 100:
        selected = [selected[int(i)] for i in np.linspace(0, len(selected) - 1, 100)]
    match_rgb = cv2.drawMatches(
        right, context["right_keypoints"], left, context["left_keypoints"], selected, None,
        matchColor=(60, 220, 60) if verified else (240, 180, 30), singlePointColor=(240, 180, 30),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    panel = Image.new("RGB", (1600, 560), "#171d27")
    draw = ImageDraw.Draw(panel)
    draw.text((16, 8), info, font=font(23), fill="white")
    draw.text((16, 42), stats, font=font(18), fill="white")
    match_label = "green lines = sampled RANSAC inliers" if verified else "orange lines = unverified matches; no confirmed inliers"
    draw.text((16, 71), f"RIGHT image -> LEFT image; {match_label}", font=font(17), fill="white")
    panel.paste(Image.fromarray(match_rgb).resize((1600, 450), Image.Resampling.LANCZOS), (0, 110))
    save_jpeg(panel, root / f"{base}_matches.jpg")
    overlays = []
    for side, array in (("left", left), ("right", right)):
        im = Image.fromarray(array).convert("RGBA")
        if result["geometry"]:
            layer = Image.new("RGBA", im.size)
            pd = ImageDraw.Draw(layer)
            poly = [tuple(p) for p in result["geometry"][f"{side}_polygon"]]
            pd.polygon(poly, fill=(30, 230, 80, 60), outline=(30, 255, 80, 255), width=5)
            im = Image.alpha_composite(im, layer)
        overlays.append(im.convert("RGB"))
    checker = left.copy()
    if result["geometry"]:
        matrix = np.array(result["homography_right_to_left"])
        warped = cv2.warpPerspective(right, matrix, left.shape[1::-1])
        valid = cv2.warpPerspective(np.ones(right.shape[:2], np.uint8), matrix, left.shape[1::-1], flags=cv2.INTER_NEAREST) != 0
        yy, xx = np.indices(left.shape[:2])
        use_right = valid & (((xx // 48 + yy // 48) % 2) == 0)
        checker[use_right] = warped[use_right]
    canvas = Image.new("RGB", (2400, 570), "#171d27")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 8), info, font=font(24), fill="white")
    geometry = result["geometry"]
    geometry_note = (f"Candidate area overlap: LEFT={geometry['left_percent']:.1f}% RIGHT={geometry['right_percent']:.1f}%"
                     if geometry else "No reliable geometry; percentages withheld")
    draw.text((16, 43), geometry_note + " | Geometric QA only, not a V0 panorama", font=font(22), fill="white")
    for i, (im, label) in enumerate(zip(overlays + [Image.fromarray(checker)],
                                       ["LEFT / candidate common region", "RIGHT / candidate common region", "Alignment checkerboard (right warped onto left)"])):
        draw.text((i * 800 + 12, 86), label, font=font(18), fill="white")
        canvas.paste(im.resize((800, 450), Image.Resampling.LANCZOS), (i * 800, 120))
    save_jpeg(canvas, root / f"{base}_overlap.jpg")
    return {"matches": f"{base}_matches.jpg", "overlap_and_alignment": f"{base}_overlap.jpg"}


def overlap_note(pair: dict, measurement: dict) -> str:
    observation = pair["overlap_observation"]
    review = pair.get("visual_review", {})
    if measurement["status"] == "accepted" and review.get("status") != "rejected":
        geometry = measurement["geometry"]
        note = (f"Ước lượng diện tích vùng chung sau crop: trái {geometry['left_percent']:.1f}%, "
                f"phải {geometry['right_percent']:.1f}%; đo bằng SIFT/RANSAC trên small, dùng chung ba resolution. "
                f"Đây là tỷ lệ diện tích theo homography, không phải tỷ lệ inlier. {observation}")
    else:
        reasons = measurement["rejection_reasons"] + ([review["note"]] if review.get("status") == "rejected" else [])
        note = f"Chưa ước lượng overlap đủ tin cậy; phần trăm để trống. {' '.join(reasons)} {observation}"
    if pair.get("photographer_note"):
        note += f" Ghi chú người chụp: {pair['photographer_note']}."
    if review.get("note"):
        note += f" Kiểm tra trực quan (AI): {review['note']}"
    return note


def write_checksums(root: Path) -> dict:
    paths = set()
    for directory in ("raw", "processed", "reports"):
        paths.update(p for p in (root / directory).rglob("*") if p.is_file())
    paths.update(root / name for name in ("config.json", "metadata.csv", "metadata.md", "README.md") if (root / name).is_file())
    entries = {p.relative_to(root).as_posix(): sha256(p) for p in sorted(paths)}
    (root / "checksums.sha256").write_text("".join(f"{digest}  {name}\n" for name, digest in entries.items()), encoding="utf-8")
    return entries


def prepare(root: Path) -> dict:
    root = root.resolve()
    config = load_config(root)
    report = {"schema_version": 1, "environment": {"python": platform.python_version(), "platform": platform.platform(),
              **{name: importlib.metadata.version(name) for name in ("pillow", "numpy", "opencv-python-headless")}},
              "parameters": config["overlap"], "pairs": [], "images": []}
    rows = []
    sheet = Image.new("RGB", (1280, len(config["pairs"]) * 410), "#171d27")
    sd = ImageDraw.Draw(sheet)
    for pair_index, pair in enumerate(config["pairs"]):
        images, infos = {}, {}
        crop = pair["crop_box"]
        for side in ("left", "right"):
            item = pair["images"][side]
            source, raw = relative_file(root, item["source"]), relative_file(root, item["raw"])
            if source.exists():
                if sha256(source) != item["sha256"]:
                    raise ValueError(f"Original source changed: {source}")
                if not raw.exists():
                    raw.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, raw)
            if not raw.is_file() or sha256(raw) != item["sha256"]:
                raise ValueError(f"Raw missing or differs from original fingerprint: {raw}")
            image, info = inspect_raw(raw)
            l, t, r, b = crop
            if not (0 <= l < r <= image.width and 0 <= t < b <= image.height and (r-l)*9 == (b-t)*16):
                raise ValueError(f"Invalid 16:9 crop: {pair['pair_id']}")
            expected = (0, 1184, 3072, 2912) if info["oriented_dimensions"] == [3072, 4096] else (0, 384, 4096, 2688)
            if tuple(crop) != expected:
                raise ValueError(f"Crop differs from the agreed center crop: {pair['pair_id']}")
            images[side] = image.crop(tuple(crop))
            infos[side] = info
            report["images"].append({"pair_id": pair["pair_id"], "side": side, "source": item["source"],
                                     "raw": item["raw"], "sha256": item["sha256"], "crop_box": crop, **info})
            for size, resolution in config["resolutions"].items():
                resized = images[side].resize(tuple(resolution), Image.Resampling.LANCZOS)
                save_jpeg(resized, root / image_path(pair, side, size, resolution), quality=config["jpeg"]["quality"])
        if images["left"].size != images["right"].size:
            raise ValueError(f"Different crop dimensions in pair {pair['pair_id']}")
        arrays = {}
        for side in ("left", "right"):
            with Image.open(root / image_path(pair, side, "small", RESOLUTIONS["small"])) as im:
                arrays[side] = np.array(im.convert("RGB"))
        measured, context = estimate_overlap(arrays["left"], arrays["right"], config["overlap"])
        evidence = diagnostics(root, pair, arrays["left"], arrays["right"], measured, context)
        review = pair.get("visual_review", {"status": "pending", "note": ""})
        trusted = measured["status"] == "accepted" and review["status"] != "rejected"
        note = overlap_note(pair, measured)
        pair_report = {"pair_id": pair["pair_id"], "category": pair["category"], "site": pair["site"],
                       **measured, "published_overlap_status": "accepted" if trusted else "unreliable",
                       "visual_review": review, "overlap_note": note, "evidence": evidence}
        report["pairs"].append(pair_report)
        y = pair_index * 410
        sd.text((12, y + 5), f"{pair['pair_id']} | {pair['category']} | {pair['site']} | overlap: {pair_report['published_overlap_status']}", font=font(20), fill="white")
        for column, side in enumerate(("left", "right")):
            sheet.paste(Image.fromarray(arrays[side]).resize((640, 360), Image.Resampling.LANCZOS), (column * 640, y + 42))
        for size, (width, height) in config["resolutions"].items():
            scale = width / images["left"].width
            upscaled = scale > 1
            capture_note = pair["capture_note"]
            if upscaled:
                capture_note += f" Bản {size} phóng {scale:.2f} lần từ crop {images['left'].width}x{images['left'].height}; không tạo thêm chi tiết thật."
            if infos["left"]["orientation"] == 0 or infos["right"]["orientation"] == 0:
                capture_note += " EXIF orientation=0 không hợp lệ; giữ nguyên ảnh dọc đúng chiều."
            rows.append({
                "pair_id": pair["pair_id"], "category": pair["category"], "site": pair["site"],
                "left_image": image_path(pair, "left", size, [width, height]),
                "right_image": image_path(pair, "right", size, [width, height]),
                "resolution": f"{width}x{height}", "overlap_note": note,
                "capture_note": capture_note, "failure_reason": pair["failure_reason"],
                "site_id": pair["site_id"], "size": size, "width": width, "height": height,
                "raw_left": pair["images"]["left"]["raw"], "raw_right": pair["images"]["right"]["raw"],
                "source_left": pair["images"]["left"]["source"], "source_right": pair["images"]["right"]["source"],
                "capture_time_left": infos["left"]["capture_time"], "capture_time_right": infos["right"]["capture_time"],
                "capture_time_basis": infos["left"]["capture_time_basis"],
                "crop_box": json.dumps(crop), "resize_scale": f"{scale:.6f}", "upscaled": str(upscaled).lower(),
                "overlap_status": pair_report["published_overlap_status"],
                "overlap_left_percent": measured["geometry"]["left_percent"] if trusted else "",
                "overlap_right_percent": measured["geometry"]["right_percent"] if trusted else "",
                "overlap_basis": "post-crop small; area in each image frame; reused across resolutions",
                "visual_review_status": review["status"],
            })
        print(f"{pair['pair_id']}: {measured['matches']} matches, {measured['inliers']} inliers, {pair_report['published_overlap_status']}", flush=True)
    save_jpeg(sheet, root / "reports/contact_sheet.jpg")
    with (root / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS + EXTRA_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report["summary"] = {
        "pairs": len(config["pairs"]), "standard_pairs": sum(p["category"] == "standard" for p in config["pairs"]),
        "challenging_pairs": sum(p["category"] == "challenging" for p in config["pairs"]),
        "raw_images": len(report["images"]), "processed_images": len(rows) * 2, "metadata_rows": len(rows),
        "accepted_overlap_pairs": sum(p["published_overlap_status"] == "accepted" for p in report["pairs"]),
        "visual_reviews_pending": sum(p["visual_review"]["status"] == "pending" for p in report["pairs"]),
    }
    dump_json(root / "reports/quality_report.json", report)
    write_checksums(root)
    return report


def validate(root: Path) -> dict:
    """Read-only validation. A caller may save the returned evidence outside data/."""
    root = root.resolve()
    errors, warnings = [], []
    config = load_config(root)
    try:
        with (root / "metadata.csv").open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            missing = set(REQUIRED_COLUMNS + EXTRA_COLUMNS) - set(reader.fieldnames or [])
            if missing:
                errors.append(f"Missing metadata columns: {sorted(missing)}")
            rows = list(reader)
    except (OSError, csv.Error) as exc:
        return {"ok": False, "errors": [f"Cannot read metadata: {exc}"], "warnings": []}
    expected = {(p["pair_id"], s) for p in config["pairs"] for s in RESOLUTIONS}
    actual = Counter((r.get("pair_id"), r.get("size")) for r in rows)
    if set(actual) != expected or any(n != 1 for n in actual.values()):
        errors.append("Metadata must contain exactly one row per pair and resolution (24 rows)")
    raw_expected, processed_expected = set(), set()
    quality_by_id = {}
    try:
        quality = json.loads((root / "reports/quality_report.json").read_text(encoding="utf-8"))
        quality_by_id = {p["pair_id"]: p for p in quality["pairs"]}
        if set(quality_by_id) != {p["pair_id"] for p in config["pairs"]} or len(quality["pairs"]) != 8:
            errors.append("Quality report must contain the same eight pairs as config")
    except (OSError, ValueError, KeyError) as exc:
        errors.append(f"Invalid quality report: {exc}")
    pair_by_id = {p["pair_id"]: p for p in config["pairs"]}
    for pair in config["pairs"]:
        if pair.get("visual_review", {}).get("status") == "pending":
            warnings.append(f"Visual review pending: {pair['pair_id']}")
        for side in ("left", "right"):
            item = pair["images"][side]
            raw_expected.add(item["raw"])
            raw = relative_file(root, item["raw"])
            if not raw.is_file():
                errors.append(f"Missing raw: {item['raw']}")
            else:
                if sha256(raw) != item["sha256"]:
                    errors.append(f"Raw fingerprint differs from capture source: {item['raw']}")
                try:
                    rgb, _ = inspect_raw(raw)
                    rgb.close()
                except (OSError, ValueError) as exc:
                    errors.append(f"Cannot decode raw {item['raw']}: {exc}")
            source = relative_file(root, item["source"])
            if source.is_file() and sha256(source) != item["sha256"]:
                errors.append(f"Source changed: {item['source']}")
        for size, resolution in RESOLUTIONS.items():
            for side in ("left", "right"):
                processed_expected.add(image_path(pair, side, size, resolution))
    for row in rows:
        pair = pair_by_id.get(row.get("pair_id"))
        if pair is None or row.get("size") not in RESOLUTIONS:
            continue
        size = row["size"]
        resolution = RESOLUTIONS[size]
        if row.get("category") != pair["category"] or row.get("site") != pair["site"]:
            errors.append(f"Metadata pair identity differs from config: {pair['pair_id']}")
        for field, wanted in {
            "site_id": pair["site_id"], "failure_reason": pair["failure_reason"],
            "raw_left": pair["images"]["left"]["raw"], "raw_right": pair["images"]["right"]["raw"],
            "source_left": pair["images"]["left"]["source"], "source_right": pair["images"]["right"]["source"],
            "crop_box": json.dumps(pair["crop_box"]), "visual_review_status": pair["visual_review"]["status"],
            "resize_scale": f"{resolution[0] / (pair['crop_box'][2] - pair['crop_box'][0]):.6f}",
        }.items():
            if row.get(field) != wanted:
                errors.append(f"Metadata {field} differs from config: {pair['pair_id']}/{size}")
        measured = quality_by_id.get(pair["pair_id"])
        if measured:
            if row.get("overlap_status") != measured["published_overlap_status"] or row.get("overlap_note") != measured["overlap_note"]:
                errors.append(f"Overlap metadata differs from quality report: {pair['pair_id']}/{size}")
            for side in ("left", "right"):
                wanted = str(measured["geometry"][f"{side}_percent"]) if measured["published_overlap_status"] == "accepted" else ""
                if row.get(f"overlap_{side}_percent") != wanted:
                    errors.append(f"Overlap percentage differs from quality report: {pair['pair_id']}/{size}/{side}")
        if row.get("resolution") != "x".join(map(str, resolution)):
            errors.append(f"Wrong resolution label: {pair['pair_id']}/{size}")
        if row.get("width") != str(resolution[0]) or row.get("height") != str(resolution[1]):
            errors.append(f"Wrong width/height metadata: {pair['pair_id']}/{size}")
        if not row.get("overlap_note", "").strip() or not row.get("capture_note", "").strip():
            errors.append(f"Missing capture/overlap note: {pair['pair_id']}")
        if pair["category"] == "challenging" and not row.get("failure_reason", "").strip():
            errors.append(f"Missing challenging reason: {pair['pair_id']}")
        should_upscale = resolution[0] > pair["crop_box"][2] - pair["crop_box"][0]
        if row.get("upscaled") != str(should_upscale).lower():
            errors.append(f"Incorrect upscaled flag: {pair['pair_id']}/{size}")
        if row.get("overlap_status") == "unreliable" and (row.get("overlap_left_percent") or row.get("overlap_right_percent")):
            errors.append(f"Unreliable overlap must not publish percentages: {pair['pair_id']}")
        for side in ("left", "right"):
            name = image_path(pair, side, size, resolution)
            if row.get(f"{side}_image") != name:
                errors.append(f"Noncanonical metadata image path: {pair['pair_id']}/{size}/{side}")
            path = relative_file(root, name)
            try:
                with Image.open(path) as im:
                    im.load()
                    if im.size != tuple(resolution) or im.mode != "RGB" or im.format != "JPEG":
                        errors.append(f"Invalid dimensions, RGB mode or format: {name}")
                    if im.getexif().get(274) is not None:
                        errors.append(f"Processed image retains orientation: {name}")
                array = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if array is None or array.shape != (resolution[1], resolution[0], 3):
                    errors.append(f"OpenCV cannot decode image: {name}")
            except (OSError, ValueError) as exc:
                errors.append(f"Cannot decode {name}: {exc}")
    for folder, names in (("raw", raw_expected), ("processed", processed_expected)):
        found = {p.relative_to(root).as_posix() for p in (root / folder).rglob("*") if p.is_file()}
        if found != names:
            errors.append(f"{folder} file set differs: missing={sorted(names-found)}, extra={sorted(found-names)}")
    checksums = {}
    try:
        for line in (root / "checksums.sha256").read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ", 1)
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest) or name in checksums:
                raise ValueError("Invalid or duplicated checksum entry")
            checksums[name] = digest
            path = relative_file(root, name)
            if not path.is_file():
                errors.append(f"Checksum file missing: {name}")
            elif sha256(path) != digest:
                errors.append(f"SHA-256 mismatch: {name}")
    except (OSError, ValueError) as exc:
        errors.append(f"Invalid checksum manifest: {exc}")
    required_coverage = raw_expected | processed_expected | {"metadata.csv", "config.json", "metadata.md", "README.md", "reports/quality_report.json", "reports/contact_sheet.jpg"}
    for pair in config["pairs"]:
        required_coverage.update(f"reports/{pair['pair_id']}_{kind}.jpg" for kind in ("matches", "overlap"))
    if not required_coverage.issubset(checksums):
        errors.append(f"Missing checksum coverage: {sorted(required_coverage-set(checksums))}")
    for result in quality_by_id.values():
        if result["published_overlap_status"] == "unreliable":
            warnings.append(f"Overlap withheld: {result['pair_id']}")
    return {"ok": not errors, "counts": {"pairs": len(config["pairs"]), "standard_pairs": 5, "challenging_pairs": 3,
            "raw_images": len(raw_expected), "processed_images": len(processed_expected), "metadata_rows": len(rows),
            "checksummed_files": len(checksums)}, "errors": errors, "warnings": warnings,
            "checks": ["raw provenance", "complete pairs/resolutions", "Pillow + OpenCV decode", "RGB/dimensions/EXIF", "metadata paths", "SHA-256"]}


def package(root: Path, output: Path, project: Path | None = None) -> dict:
    project = (project or root.parent).resolve()
    root, output = root.resolve(), output.resolve()
    result = validate(root)
    if not result["ok"]:
        raise ValueError(f"Cannot package invalid dataset: {result['errors']}")
    if any("Visual review pending" in warning for warning in result["warnings"]):
        raise ValueError("Finish visual reviews before packaging")
    components = ["scripts", "tests/test_dataset.py", "notebooks/dataset.ipynb", "requirements-dataset.txt", "README_DATASET.md", "reports"]
    files = {}
    for directory in ("raw", "processed", "reports"):
        for path in (root / directory).rglob("*"):
            if path.is_file():
                files[f"data/{path.relative_to(root).as_posix()}"] = path
    for name in ("config.json", "metadata.csv", "metadata.md", "README.md", "checksums.sha256"):
        files[f"data/{name}"] = root / name
    for name in components:
        path = project / name
        if not path.exists():
            raise ValueError(f"Missing delivery component: {path}")
        for file in ([path] if path.is_file() else path.rglob("*")):
            if file.is_file() and "__pycache__" not in file.parts and file.suffix != ".pyc":
                files[file.relative_to(project).as_posix()] = file
    notebook = json.loads((project / "notebooks/dataset.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    if not code_cells or any(c.get("execution_count") is None for c in code_cells):
        raise ValueError("Notebook must be executed and saved before packaging")
    if any(o.get("output_type") == "error" for c in code_cells for o in c.get("outputs", [])):
        raise ValueError("Notebook contains error outputs")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
    with tempfile.TemporaryDirectory(prefix="panorama-unzip-") as temporary:
        with zipfile.ZipFile(output) as archive:
            if archive.testzip() is not None:
                raise ValueError("ZIP integrity check failed")
            archive.extractall(temporary)
        extracted = validate(Path(temporary) / "data")
        if not extracted["ok"]:
            raise ValueError(f"Extracted ZIP failed validation: {extracted['errors']}")
    return {"ok": True, "archive": str(output), "bytes": output.stat().st_size, "sha256": sha256(output),
            "files": len(files), "extracted_validation": extracted}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "validate", "package"))
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("dist/panorama_dataset.zip"))
    parser.add_argument("--report", type=Path, help="Optional JSON evidence outside data/ (keeps its frozen manifest unchanged)")
    args = parser.parse_args()
    if args.report and args.report.resolve().is_relative_to(args.root.resolve()):
        parser.error("Write validation/package reports outside the frozen data directory")
    try:
        if args.command == "prepare":
            result = prepare(args.root)["summary"]
        elif args.command == "validate":
            result = validate(args.root)
        else:
            result = package(args.root, args.output)
        if args.report:
            dump_json(args.report, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("ok", True) else 1
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
