"""
@file check_dataset_sizes.py
@brief Inspect and verify actual image dimensions (W x H), aspect ratio,
       and disk sizes of a panorama dataset directory (default: datasets/).

Usage:
    python tools/check_dataset_sizes.py
    python tools/check_dataset_sizes.py datasets --detail
    python tools/check_dataset_sizes.py data
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

EXPECTED_PROCESSED_RES = {
    "small": (1280, 720),
    "medium": (1920, 1080),
    "large": (3840, 2160),
}

EXPECTED_GT_RES = {
    "small": (2560, 1440),
    "medium": (3840, 2160),
    "large": (7680, 4320),
}


def iter_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def get_image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def check_group(
    base_dir: Path,
    rel_subdir: str,
    expected: tuple[int, int] | None = None,
    detail: bool = False,
) -> tuple[int, int, float, int]:
    """Scan one subfolder, print summary (and optional per-file rows).
    Returns (file_count, mismatch_count, total_mb, non_16_9_count).
    """
    folder = base_dir / rel_subdir
    files = iter_images(folder)
    if not files:
        return 0, 0, 0.0, 0

    dim_counts: Counter[tuple[int, int]] = Counter()
    total_bytes = 0
    mismatches = 0
    non_16_9 = 0
    detail_rows: list[tuple[str, int, int, float, str]] = []

    for f in files:
        w, h = get_image_size(f)
        sz_bytes = f.stat().st_size
        total_bytes += sz_bytes
        dim_counts[(w, h)] += 1

        is_16_9 = (w * 9) == (h * 16)
        if expected is not None and not is_16_9:
            non_16_9 += 1

        status = "OK"
        if expected is not None and (w, h) != expected:
            mismatches += 1
            status = f"MISMATCH (expected {expected[0]}x{expected[1]})"

        detail_rows.append(
            (f.relative_to(base_dir).as_posix(), w, h, sz_bytes / (1024.0 ** 2), status)
        )

    total_mb = total_bytes / (1024.0 ** 2)
    dims_str = ", ".join(f"{w}x{h} ({cnt})" for (w, h), cnt in sorted(dim_counts.items()))
    exp_str = f"{expected[0]}x{expected[1]}" if expected else "-"
    ok_str = "PASS" if mismatches == 0 else f"FAIL ({mismatches} sai)"

    print(
        f"{rel_subdir:<20} | {len(files):>5} | {exp_str:<11} | "
        f"{dims_str:<32} | {total_mb:>7.2f} MB | {ok_str}"
    )

    if detail:
        for rel, w, h, mb, status in detail_rows:
            ratio = "16:9" if (w * 9 == h * 16) else f"{w / h:.2f}:1"
            print(f"    - {rel:<62} {w:>4}x{h:<4} ({ratio:<6}) {mb:>6.2f} MB  [{status}]")

    return len(files), mismatches, total_mb, non_16_9


def verify_metadata_csv(base_dir: Path) -> tuple[int, int]:
    """Cross-check left_image/right_image dimensions against metadata.csv."""
    meta_path = base_dir / "metadata.csv"
    if not meta_path.is_file():
        return 0, 0

    checked = 0
    errors = 0
    with meta_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            exp_w = int(row["width"])
            exp_h = int(row["height"])
            for col in ("left_image", "right_image"):
                rel = row.get(col, "")
                if not rel:
                    continue
                img_path = base_dir / rel
                checked += 1
                if not img_path.is_file():
                    print(f"  [MISSING] {rel}")
                    errors += 1
                    continue
                w, h = get_image_size(img_path)
                if (w, h) != (exp_w, exp_h):
                    print(f"  [META MISMATCH] {rel}: actual {w}x{h} != metadata {exp_w}x{exp_h}")
                    errors += 1
    return checked, errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Kiểm tra kích thước (W x H), tỉ lệ 16:9 và dung lượng của bộ dataset."
    )
    parser.add_argument(
        "dataset_dir",
        nargs="?",
        default="datasets",
        help="Thư mục dataset cần kiểm tra (mặc định: datasets)",
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="In chi tiết kích thước từng file ảnh.",
    )
    args = parser.parse_args()

    base_dir = Path(args.dataset_dir).resolve()
    if not base_dir.is_dir():
        print(f"[ERROR] Không tìm thấy thư mục: {base_dir}", file=sys.stderr)
        return 1

    print(f"=== KIỂM TRA KÍCH THƯỚC DATASET: {base_dir} ===")
    header = (
        f"{'Thư mục con':<20} | {'Ảnh':>5} | {'Chuẩn':<11} | "
        f"{'Kích thước thực tế (số file)':<32} | {'Dung lượng':>10} | Trạng thái"
    )
    print(header)
    print("-" * len(header))

    groups: list[tuple[str, tuple[int, int] | None]] = [
        ("raw", None),
        ("gt/small", EXPECTED_GT_RES["small"]),
        ("gt/medium", EXPECTED_GT_RES["medium"]),
        ("gt/large", EXPECTED_GT_RES["large"]),
        ("processed/small", EXPECTED_PROCESSED_RES["small"]),
        ("processed/medium", EXPECTED_PROCESSED_RES["medium"]),
        ("processed/large", EXPECTED_PROCESSED_RES["large"]),
    ]

    total_files = 0
    total_mismatches = 0
    total_mb = 0.0
    total_non_16_9 = 0

    for rel_sub, exp in groups:
        # Chỉ kiểm tra gt/ theo chuẩn 2x nếu là bộ datasets/ có gt_metadata.csv
        if rel_sub.startswith("gt/") and not (base_dir / "gt" / "gt_metadata.csv").is_file():
            exp = None
        cnt, mis, mb, bad_ratio = check_group(base_dir, rel_sub, expected=exp, detail=args.detail)
        total_files += cnt
        total_mismatches += mis
        total_mb += mb
        total_non_16_9 += bad_ratio

    print("-" * len(header))
    print(
        f"TỔNG CỘNG: {total_files} ảnh | {total_mb:.2f} MB | "
        f"Sai kích thước: {total_mismatches} | Sai tỉ lệ 16:9: {total_non_16_9}"
    )

    checked_meta, meta_errors = verify_metadata_csv(base_dir)
    if checked_meta > 0:
        meta_status = "PASS" if meta_errors == 0 else f"FAIL ({meta_errors} lỗi)"
        print(f"ĐỐI CHIẾU metadata.csv: {checked_meta - meta_errors}/{checked_meta} ảnh khớp [{meta_status}]")

    all_ok = (total_mismatches == 0) and (total_non_16_9 == 0) and (meta_errors == 0)
    print(f"KẾT LUẬN: {'TẤT CẢ HỢP LỆ (OK)' if all_ok else 'CÓ LỖI KÍCH THƯỚC (FAILED)'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
