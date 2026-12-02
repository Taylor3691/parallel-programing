#!/usr/bin/env python3
"""
Run synchronized V0 (CPU) vs V1 (Basic CUDA) end-to-end benchmarks on the same
machine & GPU using ./build-cuda-wsl/stitch (or ./stitch).

Stores panoramas and per-pair JSON timing reports under:
    output/v0_v1_rtx4050/{v0,v1}/{size}/{category}/{pair_id}_{v0|v1}_{resolution}.{jpg,json}
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark V0 vs V1 on RTX 4050")
    parser.add_argument("--stitch", type=str, default="build-cuda-wsl/stitch", help="Path to stitch binary")
    parser.add_argument("--datasets", type=str, default="datasets", help="Path to datasets/ directory")
    parser.add_argument("--out", type=str, default="output/v0_v1_rtx4050", help="Output root directory")
    parser.add_argument("--runs-small", type=int, default=5, help="Timed runs for small pairs")
    parser.add_argument("--runs-medium", type=int, default=5, help="Timed runs for medium pairs")
    parser.add_argument("--runs-large-v0", type=int, default=3, help="Timed runs for large V0 pairs")
    parser.add_argument("--runs-large-v1", type=int, default=5, help="Timed runs for large V1 pairs")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["standard", "challenging"],
        help="Categories to benchmark",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=["small", "medium", "large"],
        help="Sizes to benchmark",
    )
    parser.add_argument("--force", action="store_true", help="Re-run even if JSON already exists")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent.parent
    stitch_bin = (root / args.stitch).resolve()
    datasets_dir = (root / args.datasets).resolve()
    out_root = (root / args.out).resolve()

    if not stitch_bin.is_file():
        print(f"ERROR: stitch binary not found at {stitch_bin}", file=sys.stderr)
        return 1

    meta_path = datasets_dir / "metadata.csv"
    if not meta_path.is_file():
        print(f"ERROR: metadata.csv not found at {meta_path}", file=sys.stderr)
        return 1

    with meta_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    size_order = {"small": 0, "medium": 1, "large": 2}
    cat_order = {"standard": 0, "challenging": 1}
    rows = [
        r for r in rows
        if r["size"] in args.sizes and r["category"] in args.categories
    ]
    rows.sort(key=lambda r: (size_order.get(r["size"], 9), cat_order.get(r["category"], 9), r["pair_id"]))

    print(f"Benchmarking {len(rows)} pairs x 2 versions (V0 & V1) using {stitch_bin}")
    t0_all = time.perf_counter()

    for version in (0, 1):
        vtag = f"v{version}"
        print(f"\n==================== RUNNING {vtag.upper()} ====================", flush=True)
        for idx, row in enumerate(rows, start=1):
            size = row["size"]
            category = row["category"]
            pair_id = row["pair_id"]
            res_str = row["resolution"]

            if size == "small":
                runs = args.runs_small
            elif size == "medium":
                runs = args.runs_medium
            else:
                runs = args.runs_large_v0 if version == 0 else args.runs_large_v1

            left_path = datasets_dir / row["left_image"]
            right_path = datasets_dir / row["right_image"]
            out_dir = out_root / vtag / size / category
            out_dir.mkdir(parents=True, exist_ok=True)
            out_img = out_dir / f"{pair_id}_{vtag}_{res_str}.jpg"
            out_json = out_img.with_suffix(".json")

            if not args.force and out_img.is_file() and out_json.is_file():
                data = json.loads(out_json.read_text(encoding="utf-8"))
                print(
                    f"[{idx:02d}/{len(rows)}] {vtag.upper()} {size:6s} {category:11s} {pair_id} "
                    f"(cached) wall={data['avg']['total_kernel_ms']:.2f} ms",
                    flush=True,
                )
                continue

            cmd = [
                str(stitch_bin),
                str(left_path),
                str(right_path),
                str(out_img),
                "--version",
                str(version),
                "--runs",
                str(runs),
            ]
            t_start = time.perf_counter()
            proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
            elapsed_s = time.perf_counter() - t_start
            if proc.returncode != 0 or not out_json.is_file():
                err_tail = (proc.stderr or proc.stdout).strip()[-300:]
                print(
                    f"[{idx:02d}/{len(rows)}] FAILED {vtag.upper()} {size} {pair_id} "
                    f"(exit={proc.returncode}): {err_tail}",
                    file=sys.stderr,
                    flush=True,
                )
                fail_record = {
                    "version": version,
                    "status": "failed",
                    "pair_id": pair_id,
                    "size": size,
                    "category": category,
                    "resolution": res_str,
                    "error": err_tail,
                }
                out_json.with_name(f"{pair_id}_{vtag}_{res_str}_FAILED.json").write_text(
                    json.dumps(fail_record, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                continue

            data = json.loads(out_json.read_text(encoding="utf-8"))
            avg = data["avg"]
            comp = (
                avg["stage1_prep_ms"]
                + avg["stage2_fast_ms"]
                + avg["stage3_brief_ms"]
                + avg["stage4_matching_ms"]
                + avg["stage5_homography_ms"]
                + avg["stage6_warping_ms"]
            )
            xfer = avg.get("host_device_transfer_ms", 0.0)
            oh = avg.get("host_overhead_ms", 0.0)
            wall = avg["total_kernel_ms"]
            print(
                f"[{idx:02d}/{len(rows)}] {vtag.upper()} {size:6s} {category:11s} {pair_id} "
                f"(runs={runs}) compute={comp:7.2f} ms | xfer={xfer:5.2f} ms | oh={oh:5.2f} ms | "
                f"wall={wall:7.2f} ms | inliers={data['inliers']}/{data['raw_matches']} ({elapsed_s:.1f}s)",
                flush=True,
            )

    print(f"\nAll benchmarks completed in {time.perf_counter() - t0_all:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
