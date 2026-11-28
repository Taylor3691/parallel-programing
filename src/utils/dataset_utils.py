"""
@file dataset_utils.py
@brief Python helpers for dataset scanning, metadata parsing, and validation.
@authors Hoàng Ngọc (23120146)
@date 2026-10-26
"""

"""Tiện ích đọc, kiểm tra, thống kê và hiển thị dataset panorama.

Dùng trong mục "2. Dataset" của Group03-Midterm.ipynb, để notebook
chỉ gọi hàm thay vì định nghĩa hàm trực tiếp trong cell.
"""
from __future__ import annotations

import hashlib
import os
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display
from PIL import Image

# ---------------------------------------------------------------------------
# Hằng số
# ---------------------------------------------------------------------------

SIZE_ORDER = ["small", "medium", "large"]

EXPECTED_RES = {"small": (1280, 720), "medium": (1920, 1080), "large": (3840, 2160)}

SIZE_PURPOSE = {
    "small": "Phát triển, debug nhanh",
    "medium": "Benchmark chính (bảng speedup)",
    "large": "Đánh giá khả năng scale của GPU",
}

# Loại cảnh của từng site (quan sát khi chụp)
SITE_SCENE = {
    "site_01": "Ngoài trời",
    "site_02": "Ngoài trời (đường phố)",
    "site_03": "Trong nhà",
    "site_04": "Ngoài trời",
    "site_05": "Trong nhà (hành lang)",
    "site_06": "Ngoài trời",
    "site_07": "Ngoài trời (ngược sáng)",
    "site_08": "Ngoài trời (ngược sáng)",
}

# Các trường metadata bắt buộc theo yêu cầu dataset
REQUIRED_COLS = ["pair_id", "category", "site", "left_image", "right_image",
                 "resolution", "overlap_note", "capture_note", "failure_reason"]

CATEGORY_COLORS = {"standard": "tab:blue", "challenging": "tab:red"}

TEXT_SUFFIXES = {".md", ".csv"}

DEFAULT_DOWNLOAD_DIR = Path("/content/dataset")


# ---------------------------------------------------------------------------
# Tìm và đọc dataset
# ---------------------------------------------------------------------------

def _search_data_dir(download_dir: Path) -> Path | None:
    """Tìm thư mục chứa metadata.csv ở các vị trí thường gặp (local hoặc Colab)."""
    candidates = [os.environ.get("PANORAMA_DATA_DIR"), "data", "../data", "/content/data"]
    for cand in candidates:
        if cand and (Path(cand) / "metadata.csv").is_file():
            return Path(cand).resolve()
    if download_dir.is_dir():
        for found in download_dir.rglob("metadata.csv"):
            return found.parent.resolve()
    return None


def find_data_dir(drive_id: str = "", download_dir: Path = DEFAULT_DOWNLOAD_DIR) -> Path:
    """Trả về thư mục data/. Nếu chưa có và drive_id khác rỗng thì tải zip từ Google Drive."""
    download_dir = Path(download_dir)
    data_dir = _search_data_dir(download_dir)
    if data_dir is None and drive_id:
        import gdown  # có sẵn trên Colab

        zip_path = download_dir.with_suffix(".zip")
        gdown.download(id=drive_id, output=str(zip_path), quiet=False)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(download_dir)
        data_dir = _search_data_dir(download_dir)
    if data_dir is None:
        raise FileNotFoundError(
            "Không tìm thấy thư mục data/ (cần có metadata.csv). "
            "Đặt biến môi trường PANORAMA_DATA_DIR hoặc truyền drive_id."
        )
    return data_dir


def load_metadata(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc metadata.csv. Trả về (meta: mọi dòng cặp × độ phân giải, pairs: mỗi cặp một dòng)."""
    meta = pd.read_csv(Path(data_dir) / "metadata.csv", encoding="utf-8-sig")
    meta["failure_reason"] = meta["failure_reason"].fillna("")
    meta["overlap_pct"] = meta["overlap_note"].str.rstrip("%").astype(float)
    pairs = meta.drop_duplicates("pair_id").sort_values("pair_id").reset_index(drop=True)
    return meta, pairs


def image_size(data_dir: Path, rel_path: str) -> tuple[int, int]:
    """Kích thước (width, height) của ảnh, chỉ đọc header."""
    with Image.open(Path(data_dir) / rel_path) as im:
        return im.size


def _total_mb(files) -> float:
    return sum(f.stat().st_size for f in files) / 1024**2


# ---------------------------------------------------------------------------
# Kiểm tra toàn vẹn
# ---------------------------------------------------------------------------

def _checksum_ok(path: Path, digest: str) -> bool:
    """So sánh SHA-256. Với file văn bản, chấp nhận thêm bản đã đổi CRLF -> LF
    (git trên Windows với core.autocrlf=true tự đổi xuống dòng khi checkout)."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == digest:
        return True
    return path.suffix in TEXT_SUFFIXES and hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == digest


def verify_checksums(data_dir: Path) -> tuple[int, int, list[str]]:
    """Kiểm tra checksums.sha256 (tương đương `sha256sum -c`). Trả về (số file hợp lệ, tổng số, danh sách lỗi)."""
    data_dir = Path(data_dir)
    entries = []
    for line in (data_dir / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split(maxsplit=1)
            entries.append((digest, rel.lstrip("*")))
    bad = [rel for digest, rel in entries
           if not (data_dir / rel).is_file() or not _checksum_ok(data_dir / rel, digest)]
    return len(entries) - len(bad), len(entries), bad


# ---------------------------------------------------------------------------
# Bảng thống kê
# ---------------------------------------------------------------------------

def requirement_checklist(meta: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Bảng đối chiếu dataset với yêu cầu mục Datasets của đề bài."""
    n_sites = pairs["site_id"].nunique()
    std_pairs = pairs[pairs["category"] == "standard"]
    chal_pairs = pairs[pairs["category"] == "challenging"]
    scenes = pairs["site_id"].map(SITE_SCENE)
    n_indoor = int(scenes.str.startswith("Trong nhà").sum())
    n_outdoor = int(scenes.str.startswith("Ngoài trời").sum())
    res_per_pair = meta.groupby("pair_id")["size"].nunique()
    ratio_ok = bool(((meta["width"] * 9) == (meta["height"] * 16)).all())
    cols_present = sum(c in meta.columns for c in REQUIRED_COLS)

    table = pd.DataFrame(
        [
            ("Số site khác nhau", "≥ 3", n_sites, n_sites >= 3),
            ("Đa dạng cảnh (có trong nhà và ngoài trời)", "Có",
             f"{n_indoor} trong nhà, {n_outdoor} ngoài trời", n_indoor > 0 and n_outdoor > 0),
            ("Số site có cặp standard (1 cặp/site)", "≥ 3", std_pairs["site_id"].nunique(),
             std_pairs["site_id"].nunique() >= 3),
            ("Số cặp challenging", "≥ 1", len(chal_pairs), len(chal_pairs) >= 1),
            ("Số độ phân giải mỗi cặp (small/medium/large)", "3",
             f"{res_per_pair.min()}–{res_per_pair.max()}", bool((res_per_pair == 3).all())),
            ("Tỉ lệ khung hình ảnh processed", "16:9", "16:9" if ratio_ok else "Sai tỉ lệ", ratio_ok),
            ("Trường bắt buộc trong metadata", f"{len(REQUIRED_COLS)}", cols_present,
             cols_present == len(REQUIRED_COLS)),
        ],
        columns=["Tiêu chí", "Yêu cầu", "Dataset nhóm", "Đạt"],
    )
    table["Dataset nhóm"] = table["Dataset nhóm"].astype(str)
    table["Đạt"] = table["Đạt"].map({True: "V", False: "X"})
    return table


def dataset_overview(data_dir: Path, meta: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Bảng thống kê tổng quan: số site, số cặp, số ảnh, dung lượng, thời gian chụp, overlap."""
    data_dir = Path(data_dir)
    raw_files = sorted((data_dir / "raw").rglob("*.jpg"))
    proc_files = sorted((data_dir / "processed").rglob("*.jpg"))
    t_left = pd.to_datetime(pairs["capture_time_left"])
    t_right = pd.to_datetime(pairs["capture_time_right"])

    table = pd.DataFrame(
        [
            ("Số site", pairs["site_id"].nunique()),
            ("Số cặp ảnh", len(pairs)),
            ("    Standard", int((pairs["category"] == "standard").sum())),
            ("    Challenging", int((pairs["category"] == "challenging").sum())),
            ("Số ảnh raw", len(raw_files)),
            ("Số ảnh processed (3 độ phân giải)", len(proc_files)),
            ("Số dòng metadata", len(meta)),
            ("Dung lượng raw", f"{_total_mb(raw_files):.1f} MB"),
            ("Dung lượng processed", f"{_total_mb(proc_files):.1f} MB"),
            ("Ngày chụp", ", ".join(sorted(t_left.dt.strftime("%d/%m/%Y").unique()))),
            ("Khung giờ chụp", f"{t_left.min().strftime('%H:%M')} – {t_right.max().strftime('%H:%M')}"),
            ("Overlap (min – max)", f"{pairs['overlap_pct'].min():.1f}% – {pairs['overlap_pct'].max():.1f}%"),
        ],
        columns=["Thống kê", "Giá trị"],
    )
    table["Giá trị"] = table["Giá trị"].astype(str)
    return table


def pair_statistics(data_dir: Path, meta: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Bảng thống kê theo từng cặp ảnh."""
    rows = []
    for _, r in pairs.iterrows():
        w, h = image_size(data_dir, r["raw_left"])
        large = meta[(meta["pair_id"] == r["pair_id"]) & (meta["size"] == "large")].iloc[0]
        t_l = pd.to_datetime(r["capture_time_left"])
        t_r = pd.to_datetime(r["capture_time_right"])
        rows.append({
            "Cặp": r["pair_id"],
            "Địa điểm": r["site"],
            "Loại cảnh": SITE_SCENE.get(r["site_id"], ""),
            "Phân loại": r["category"],
            "Ảnh raw (W×H)": f"{w}×{h}",
            "Hướng chụp": "Dọc" if h > w else "Ngang",
            "Crop box 16:9": r["crop_box"],
            "Overlap": r["overlap_note"],
            "Giờ chụp": t_l.strftime("%H:%M:%S"),
            "Δt trái→phải (s)": int((t_r - t_l).total_seconds()),
            "Large bị upscale": "Có" if str(large["upscaled"]).lower() == "true" else "Không",
        })
    return pd.DataFrame(rows)


def resolution_statistics(data_dir: Path, meta: pd.DataFrame) -> pd.DataFrame:
    """Bảng thống kê theo độ phân giải; mở từng ảnh processed để kiểm tra kích thước thực tế."""
    data_dir = Path(data_dir)
    rows = []
    for size in SIZE_ORDER:
        sub = meta[meta["size"] == size]
        rels = list(sub["left_image"]) + list(sub["right_image"])
        match = sum(image_size(data_dir, rel) == EXPECTED_RES[size] for rel in rels)
        sizes_mb = [(data_dir / rel).stat().st_size / 1024**2 for rel in rels]
        rows.append({
            "Bộ": size,
            "Độ phân giải": "×".join(map(str, EXPECTED_RES[size])),
            "Số cặp (standard / challenging)":
                f"{(sub['category'] == 'standard').sum()} / {(sub['category'] == 'challenging').sum()}",
            "Số ảnh": len(rels),
            "Ảnh đúng kích thước": f"{match}/{len(rels)}",
            "Dung lượng TB/ảnh (MB)": round(sum(sizes_mb) / len(sizes_mb), 2),
            "Tổng dung lượng (MB)": round(sum(sizes_mb), 1),
            "Mục đích": SIZE_PURPOSE[size],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Biểu đồ và hiển thị ảnh
# ---------------------------------------------------------------------------

def plot_overlap(pairs: pd.DataFrame, low: float = 30, high: float = 50) -> pd.DataFrame:
    """Vẽ biểu đồ overlap từng cặp (vùng xanh = khoảng khuyến nghị). Trả về các cặp nằm ngoài khoảng."""
    labels = pairs["pair_id"].str.replace("_pair_01", "", regex=False) + "\n" + pairs["site"]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.axhspan(low, high, color="tab:green", alpha=0.12)
    bars = ax.bar(labels, pairs["overlap_pct"], color=pairs["category"].map(CATEGORY_COLORS))
    ax.bar_label(bars, fmt="%.1f%%", padding=2)
    ax.set_ylabel("Overlap ước lượng (%)")
    ax.set_ylim(0, 70)
    ax.set_title("Overlap giữa ảnh trái và ảnh phải của từng cặp")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CATEGORY_COLORS.values()]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="tab:green", alpha=0.12))
    ax.legend(handles, ["standard", "challenging", f"khuyến nghị {low:g}–{high:g}%"], loc="upper right")
    plt.tight_layout()
    plt.show()

    out_of_range = pairs[(pairs["overlap_pct"] < low) | (pairs["overlap_pct"] > high)]
    return out_of_range[["pair_id", "site", "category", "overlap_note"]].reset_index(drop=True)


def show_pair(data_dir: Path, meta: pd.DataFrame, pair_id: str, size: str = "small") -> None:
    """Hiển thị ảnh left/right của một cặp trên cùng một hàng, kèm ghi chú chụp trong metadata."""
    row = meta[(meta["pair_id"] == pair_id) & (meta["size"] == size)].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.9))
    for ax, side in zip(axes, ["left", "right"]):
        path = Path(data_dir) / row[f"{side}_image"]
        with Image.open(path) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"{side.upper()}  ·  {path.name}", fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{pair_id}  |  {row['site']}  |  {row['category']}  |  overlap ≈ {row['overlap_note']}",
                 fontsize=13, fontweight="bold")
    plt.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.01, wspace=0.02)
    plt.show()

    notes = f"> **Ghi chú chụp:** {row['capture_note']}"
    if row["failure_reason"]:
        notes += f"\n>\n> **Nguy cơ dự kiến:** {row['failure_reason']}"
    display(Markdown(notes))


def show_panorama(image_path: str | Path, title: str = "Panorama V0 (Sequential CPU)") -> None:
    """Hiển thị ảnh panorama đầu ra từ lệnh CLI ./stitch."""
    path = Path(image_path)
    fig, ax = plt.subplots(figsize=(14, 6.5))
    with Image.open(path) as im:
        w, h = im.size
        ax.imshow(im.convert("RGB"))
    ax.set_title(f"{title} ({w}×{h})", fontsize=12, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.show()


def _enable_posix_bang_on_windows() -> None:
    """Hỗ trợ cú pháp `!./stitch ...` trực tiếp trong Jupyter Notebook trên Windows."""
    if os.name != "nt":
        return
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is None or getattr(ip, "_posix_bang_patched", False):
            return
        orig_system = ip.system

        def _patched_system(cmd: str):
            stripped = cmd.lstrip()
            if stripped.startswith("./"):
                parts = stripped.split(maxsplit=1)
                exe = parts[0].replace("/", "\\")
                rest = f" {parts[1]}" if len(parts) > 1 else ""
                cmd = f'"{exe}"{rest}'
            return orig_system(cmd)

        ip.system = _patched_system
        ip._posix_bang_patched = True
    except Exception:
        pass


_enable_posix_bang_on_windows()


