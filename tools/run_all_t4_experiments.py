#!/usr/bin/env python3
"""
One-shot Tesla T4 experiment runner:
  1. Verify GPU & dataset SHA-256, configure & build Release (sm_75 / auto compute_cap).
  2. Run fast default automated tests (or full stage tests via flags).
  3. Benchmark V0, V1, V2, V3, V4 once into output/t4_experiments/raw/.
  4. Run Nsight Systems (nsys) profiling at 4K for V1, V2, V3, V4.
  5. Execute V1_T4_experiment.ipynb, V2_T4_experiment.ipynb, V3_T4_experiment.ipynb, V4_T4_experiment.ipynb
     (with T4_EXP_REUSE_CACHE=1) and Group03_Final_Report.ipynb (with FINAL_REPORT_REUSE_CACHE=1)
     so all notebooks save full outputs from the exact same single-session GPU run.
  6. Package all executed notebooks + CSVs + charts + nsys stats into
     output/t4_all_experiments_bundle.tar.gz.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK_ROOT / "src"))

from utils import t4_experiment_utils as teu  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all T4 Colab experiments (V0..V4) once and execute V1/V2/V3/V4 notebooks."
    )
    parser.add_argument("--runs", type=int, default=5, help="Timed benchmark runs per pair (default: 5)")
    parser.add_argument("--skip-v0", action="store_true", help="Skip V0 CPU benchmark")
    parser.add_argument("--full-v1-stage-tests", action="store_true", help="Also run test_v1_stage1..6")
    parser.add_argument("--full-v3-stage-tests", action="store_true", help="Also run test_v3_stage{1,3,4,6}")
    parser.add_argument("--skip-nsys", action="store_true", help="Skip Nsight Systems profiling")
    parser.add_argument("--no-challenging", action="store_true", help="Run standard pairs only (15 instead of 24)")
    parser.add_argument("--no-exec-notebooks", action="store_true", help="Skip executing all .ipynb notebooks")
    parser.add_argument("--final-only", action="store_true", help="Execute only Group03_Final_Report.ipynb (skip V1/V2/V3/V4_T4_experiment.ipynb)")
    parser.add_argument("--skip-final-report", action="store_true", help="Skip executing Group03_Final_Report.ipynb")
    parser.add_argument("--reuse-cache", action="store_true", help="Reuse cached JSONs in output/t4_experiments/raw/")
    return parser.parse_args()


def execute_notebook(nb_path: Path, env: dict[str, str]) -> None:
    print(f"\n[NB] Executing {nb_path.relative_to(WORK_ROOT)} (saving outputs inplace)...")
    t0 = time.perf_counter()
    cmd = [
        sys.executable, "-m", "jupyter", "nbconvert",
        "--to", "notebook",
        "--execute",
        "--inplace",
        "--ExecutePreprocessor.timeout=1800",
        str(nb_path),
    ]
    proc = subprocess.run(cmd, cwd=str(WORK_ROOT), env=env, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Notebook execution failed: {nb_path} (exit={proc.returncode})")
    print(f"[NB] Completed {nb_path.name} in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    build_targets = [
        "stitch",
        "test_cuda_foundation",
        "test_benchmark",
        "test_v2_pipeline",
        "test_v3_pipeline",
        "test_v4_pipeline",
    ]
    if args.full_v1_stage_tests:
        build_targets += [f"test_v1_stage{i}" for i in range(1, 7)]
    if args.full_v3_stage_tests:
        build_targets += ["test_v3_stage1", "test_v3_stage3", "test_v3_stage4", "test_v3_stage6"]

    print("========================================================================")
    print(" STEP 1/5: Environment Check, SHA-256 & Release Build")
    print("========================================================================")
    ctx = teu.bootstrap_and_build(
        WORK_ROOT,
        build_targets=build_targets,
        runs=args.runs,
        reuse_existing=args.reuse_cache,
        run_challenging=not args.no_challenging,
        run_nsys=not args.skip_nsys,
        display_hw=False,
    )

    print("========================================================================")
    print(" STEP 2/5: Automated Unit & Integration Tests (Default Fast Mode)")
    print("========================================================================")
    test_bins = ["test_cuda_foundation", "test_benchmark", "test_v2_pipeline", "test_v3_pipeline", "test_v4_pipeline"]
    if args.full_v1_stage_tests:
        test_bins += [f"test_v1_stage{i}" for i in range(1, 7)]
    if args.full_v3_stage_tests:
        test_bins += ["test_v3_stage1", "test_v3_stage3", "test_v3_stage4", "test_v3_stage6"]
    for tname in test_bins:
        rc, out = teu.sh(str(ctx.build_dir / tname), cwd=WORK_ROOT)
        print(f"  [{tname}] exit={rc}")
        if rc != 0:
            print(out)
            raise RuntimeError(f"Test failed: {tname}")

    print("========================================================================")
    print(f" STEP 3/5: Single-Session Benchmark (--runs {args.runs}) -> {ctx.raw_dir}")
    print("========================================================================")
    versions = [1, 2, 3, 4] if args.skip_v0 else [0, 1, 2, 3, 4]
    for v in versions:
        teu.run_or_load_version(ctx, v)

    print("========================================================================")
    print(" STEP 4/5: Nsight Systems 4K Profiling (V1, V2, V3, V4)")
    print("========================================================================")
    teu.run_and_show_nsys(ctx, [1, 2, 3, 4], runs=2)

    exp_notebooks = [
        WORK_ROOT / "documents/report/V1_T4_experiment.ipynb",
        WORK_ROOT / "documents/report/V2_T4_experiment.ipynb",
        WORK_ROOT / "documents/report/V3_T4_experiment.ipynb",
        WORK_ROOT / "documents/report/V4_T4_experiment.ipynb",
    ]
    final_notebook = WORK_ROOT / "Group03_Final_Report.ipynb"

    exec_list: list[Path] = []
    if not args.no_exec_notebooks:
        print("========================================================================")
        print(" STEP 5/5: Execute Notebooks from Same-Session T4 Cache")
        print("========================================================================")
        nb_env = os.environ.copy()
        nb_env["T4_EXP_REUSE_CACHE"] = "1"
        nb_env["T4_EXP_SKIP_BUILD"] = "1"
        nb_env["T4_EXP_RUNS"] = str(args.runs)
        nb_env["FINAL_REPORT_REUSE_CACHE"] = "1"
        nb_env["FINAL_REPORT_SKIP_BUILD"] = "1"
        nb_env["FINAL_REPORT_BUILD_DIR"] = str(ctx.build_dir)
        nb_env["FINAL_REPORT_RAW_DIR"] = str(ctx.raw_dir)
        nb_env["FINAL_REPORT_RUNS"] = str(args.runs)

        if not args.final_only:
            for nb in exp_notebooks:
                execute_notebook(nb, nb_env)
                exec_list.append(nb)
        if not args.skip_final_report:
            execute_notebook(final_notebook, nb_env)
            exec_list.append(final_notebook)

    bundle_path = WORK_ROOT / "output" / "t4_all_experiments_bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tar:
        for nb in [*exp_notebooks, final_notebook]:
            if nb.exists():
                tar.add(nb, arcname=str(nb.relative_to(WORK_ROOT)))
        for sub in ["v1", "v2", "v3", "v4"]:
            p = ctx.out_root / sub
            if p.exists():
                tar.add(p, arcname=str(p.relative_to(WORK_ROOT)))
        final_out_dir = WORK_ROOT / "output" / "final_report"
        if final_out_dir.exists():
            for csv_f in sorted(final_out_dir.glob("*.csv")):
                tar.add(csv_f, arcname=str(csv_f.relative_to(WORK_ROOT)))
        prof_dir = ctx.raw_dir / "profiling"
        if prof_dir.exists():
            for pattern in ("*.nsys-rep", "*_stats.txt", "*.jpg"):
                for f in sorted(prof_dir.glob(pattern)):
                    tar.add(f, arcname=str(f.relative_to(WORK_ROOT)))

    print("\n========================================================================")
    print(f" ALL DONE in {time.perf_counter() - t_start:.1f}s")
    print(f" Bundle: {bundle_path} ({bundle_path.stat().st_size / (1024 * 1024):.2f} MB)")
    print(" Executed Notebooks:")
    for nb in exec_list:
        print(f"   - {nb.relative_to(WORK_ROOT)}")
    print("========================================================================")


if __name__ == "__main__":
    main()
