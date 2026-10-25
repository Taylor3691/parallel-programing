"""Chạy master test plan Stage 5/6 và lưu bằng chứng, không sửa source thuật toán."""

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def executable(build, name):
    suffix = ".exe" if sys.platform == "win32" else ""
    choices = [build / (name + suffix), build / "Release" / (name + suffix)]
    return next((path for path in choices if path.is_file()), choices[0])


def build_tests(root, build, stage):
    cmake = shutil.which("cmake")
    check(cmake is not None, "Chưa có CMake. Cài bằng: python -m pip install cmake")
    targets = [f"test_stage{stage}_master"]
    targets += ["test_stage5"] if stage == 5 else ["demo_stage6"]

    for command in [
        [cmake, "-S", str(root), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release"],
        [cmake, "--build", str(build), "--config", "Release", "--target", *targets, "-j", "2"],
    ]:
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
        check(result.returncode == 0, result.stdout + result.stderr)


def check_timing(timing, fields):
    for key in [*fields, "total_ms"]:
        value = timing[key]
        check(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0,
              f"Timing {key} không hợp lệ: {value}")

    # JSON làm tròn số: cho phép sai số tương đối nhỏ khi cộng các trường đã serialize.
    tolerance = max(1e-5, timing["total_ms"] * 1e-4)
    check(timing["total_ms"] + tolerance >= sum(timing[key] for key in fields),
          "Tổng timing JSON nhỏ hơn các thành phần")


def check_stage5_export(directory):
    data = json.loads((directory / "result.json").read_text())
    check(data["version"] == "V0" and data["total_matches"] == 40 and data["inlier_count"] == 40,
          "Metadata JSON Stage 5 sai")
    matrix = data["homography"]
    check(len(matrix) == 3 and all(len(row) == 3 for row in matrix), "Ma trận JSON không phải 3x3")
    flat = [value for row in matrix for value in row]
    truth = [1, 0, 12, 0, 1, -7, 0, 0, 1]
    check(all(math.isfinite(a) and abs(a - b) < 1e-4 for a, b in zip(flat, truth)),
          "Ma trận export khác ground truth")
    check(data["inlier_indices"] == list(range(40)) and data["avg_inlier_error"] < 1e-4,
          "Inliers hoặc sai số export sai")
    check_timing(data["timing"], ["sampling_ms", "dlt_solve_ms", "evaluation_ms"])

    # CSV hiện tại có hai phần: header ma trận + một hàng, rồi cột inlier_index.
    rows = list(csv.reader((directory / "result.csv").open()))
    check(rows[0] == [f"h{r}{c}" for r in range(3) for c in range(3)], "Header CSV sai")
    check(len(rows[1]) == 9 and all(abs(float(a) - b) < 1e-4 for a, b in zip(rows[1], truth)),
          "Ma trận CSV sai")
    check(rows[2] == ["inlier_index"] and [int(row[0]) for row in rows[3:]] == list(range(40)),
          "Danh sách inlier CSV sai")


def check_images(directory):
    from PIL import Image

    data = json.loads((directory / "stage6.json").read_text())
    dimensions = (data["width"], data["height"])
    check(data["version"] == "V0" and min(dimensions) > 0, "Metadata Stage 6 sai")
    images = {}
    for name in ["panorama", "warped_a", "warped_b", "mask_a", "mask_b"]:
        with Image.open(directory / f"{name}.png") as image:
            image.load()
            check(image.size == dimensions, f"Kích thước {name} sai")
            if name.startswith("mask"):
                check(image.mode == "L" and set(image.tobytes()) <= {0, 255}, f"{name} không phải mask 0/255")
            else:
                check(image.mode == "RGB", f"{name} không phải RGB")
            images[name] = image.copy()

    def rgb_pixels(image):
        stream = iter(image.tobytes())
        return zip(stream, stream, stream)

    # Đối chiếu từng vùng bằng mask, kể cả pixel nguồn có màu đen.
    for a, b, ma, mb, pixel in zip(rgb_pixels(images["warped_a"]), rgb_pixels(images["warped_b"]),
                                  images["mask_a"].tobytes(), images["mask_b"].tobytes(),
                                  rgb_pixels(images["panorama"])):
        if not ma and not mb:
            check(pixel == (0, 0, 0), "Vùng rỗng không đen")
        elif ma and not mb:
            check(pixel == a, "Vùng chỉ A bị thay màu")
        elif mb and not ma:
            check(pixel == b, "Vùng chỉ B bị thay màu")

    check_timing(data["timing"], ["canvas_ms", "warping_ms", "blending_ms"])
    return images


def run_stage(root, build, stage, case_ids=None):
    root, build = Path(root).resolve(), Path(build).resolve()
    check(stage in (5, 6), "Chỉ hỗ trợ Stage 5/6")
    total = 16 if stage == 5 else 15
    case_ids = list(range(1, total + 1)) if case_ids is None else list(case_ids)
    check(all(1 <= value <= total for value in case_ids), "Mã TC ngoài phạm vi")
    timestamp = datetime.now(timezone.utc)
    output = root / f"output/stage{stage}/testing"
    run_directory = output / timestamp.strftime("%Y%m%dT%H%M%S%fZ")
    run_directory.mkdir(parents=True)

    # Hash cả source lẫn test để bằng chứng vẫn xác định được phiên bản khi chưa commit.
    sources = [root / "CMakeLists.txt"]
    sources += sorted((root / "src").rglob("*.cpp")) + sorted((root / "src").rglob("*.hpp"))
    sources += [root / "tests/test_support.hpp", Path(__file__).resolve(),
                root / f"tests/stage{stage}/test_stage{stage}_master.cpp"]
    sources += [root / "tests/test_stage5.cpp"] if stage == 5 else [root / "tests/demo_stage6.cpp"]
    source_hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sources}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    rows = []

    for number in case_ids:
        case = f"TC-Stage{stage}-{number:02}"
        document = root / "tests/test-cases" / f"{case}.md"
        title = document.read_text().splitlines()[0].split(" - ", 1)[1]
        directory = run_directory / case
        directory.mkdir()
        logs, commands = [], []
        started = time.perf_counter()

        def invoke(command, cwd=root, expected=0, timeout=60):
            command = [str(part) for part in command]
            commands.append({"argv": command, "cwd": str(cwd)})
            completed = subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                                       encoding="utf-8", errors="replace", timeout=timeout)
            logs.append(f"$ {subprocess.list2cmdline(command)}\n"
                        f"exit_code={completed.returncode}\n{completed.stdout}{completed.stderr}")
            check(completed.returncode == expected,
                  f"Exit code {completed.returncode}, kỳ vọng {expected}")
            return completed

        try:
            if stage == 5 or number <= 13:
                invoke([executable(build, f"test_stage{stage}_master"), number, directory])

            if stage == 5 and number == 16:
                check_stage5_export(directory)
                legacy = directory / "legacy"
                (legacy / "build").mkdir(parents=True)
                invoke([executable(build, "test_stage5")], cwd=legacy)
                logs.append("JSON/CSV đã parse và khớp ground truth; suite Stage 5 cũ chạy thành công.")

            if stage == 6 and number == 14:
                from PIL import Image

                invoke([executable(build, "demo_stage6"), "--synthetic", directory])
                images = check_images(directory)
                with Image.open(directory / "ground_truth.png") as truth:
                    check(images["panorama"].size == truth.size and
                          images["panorama"].tobytes() == truth.convert("RGB").tobytes(),
                          "Synthetic không khớp ground truth từng pixel")
                for name in ["input_a", "input_b"]:
                    with Image.open(directory / f"{name}.png") as image:
                        image.verify()
                invoke([executable(build, "demo_stage6")], expected=1)
                logs.append("Synthetic: RGB khớp ground truth 100%; PNG/mask/JSON và cú pháp thiếu args đạt.")

            if stage == 6 and number == 15:
                left = root / "data/processed/small/standard/site_03_pair_01_left_1280x720.jpg"
                right = left.with_name(left.name.replace("_left_", "_right_"))
                check(left.is_file() and right.is_file(), "Thiếu cặp dataset site_03 Small; không thay bằng synthetic")
                completed = invoke([executable(build, "demo_stage6"), left, right, directory], timeout=180)
                check("Matches:" in completed.stdout and "inliers:" in completed.stdout and "error:" in completed.stdout,
                      "CLI không in thống kê match/inliers/error")
                check_images(directory)
                stage5 = json.loads((directory / "stage5.json").read_text())
                check(stage5["inlier_count"] >= 4 and stage5["total_matches"] >= stage5["inlier_count"],
                      "Stage 5 không đủ inliers")
                check(len(stage5["homography"]) == 3 and
                      all(len(row) == 3 and all(math.isfinite(v) for v in row) for row in stage5["homography"]),
                      "H trong pipeline không hợp lệ")
                timing = list(csv.DictReader((directory / "pipeline_timing.csv").open()))
                check([row["stage"] for row in timing] == ["1", "2", "3", "4", "5", "6", "total"],
                      "CSV thiếu timing một stage")
                values = [float(row["time_ms"]) for row in timing]
                check(all(math.isfinite(v) and v >= 0 for v in values) and values[-1] > 0,
                      "Timing pipeline không hợp lệ")
                check(values[-1] + max(0.01, values[-1] * 1e-4) >= sum(values[:-1]), "Timing pipeline không bao phủ các stage")
                invoke([executable(build, "demo_stage6"), directory / "missing_a.png", right,
                        directory / "invalid-input"], expected=1)
                logs.append("Đủ 8 artifacts; PNG/mask/JSON/CSV hợp lệ; đường dẫn ảnh không tồn tại trả exit=1.")

            status = "PASS"
        except (RuntimeError, OSError, ValueError, KeyError, ImportError, subprocess.TimeoutExpired) as error:
            status = "FAIL"
            logs.append(f"[FAIL] {type(error).__name__}: {error}")

        duration = (time.perf_counter() - started) * 1000
        log = "\n\n".join(logs)
        (directory / "log.txt").write_text(log, encoding="utf-8")
        artifacts = sorted(str(path.relative_to(root)) for path in directory.rglob("*") if path.is_file())
        rows.append({"case": case, "title": title, "status": status, "duration_ms": duration,
                     "commands": commands, "log": log, "artifacts": artifacts})

    report = {"stage": stage, "tested_at": timestamp.isoformat(), "environment": platform.platform(),
              "python": sys.version, "commit": commit.stdout.strip(), "source_sha256": source_hashes,
              "results": rows}
    for destination in [run_directory / "results.json", output / "results.json"]:
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case", "title", "status", "duration_ms"])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in rows)
    return report


def update_reports(root, report):
    root = Path(root)
    for row in report["results"]:
        path = root / "tests/test-cases" / f"{row['case']}.md"
        previous = path.read_text(encoding="utf-8")
        issue_links = [line for line in previous.splitlines() if line.startswith("- **GitHub Issue:**")]
        content = previous.split("## 4. Kết quả thực tế (Result)", 1)[0]
        date = report["tested_at"].split("T")[0]
        lines = content.splitlines()
        lines = [f"- **Ngày kiểm thử:** {date}" if line.startswith("- **Ngày kiểm thử:") else line
                 for line in lines]
        status = row["status"]
        lines = [f"- **Trạng thái:** [ ] Chưa thực hiện | [{'x' if status == 'PASS' else ' '}] PASS | "
                 f"[{'x' if status == 'FAIL' else ' '}] FAIL" if line.startswith("- **Trạng thái:") else line
                 for line in lines]
        content = "\n".join(lines).rstrip() + "\n\n"
        artifacts = "\n".join(f"  - `{value}`" for value in row["artifacts"])
        issue = "Xem log FAIL; chưa sửa source thuật toán trong task kiểm thử." if status == "FAIL" else "Không phát hiện lỗi trong phạm vi case này."
        content += f"""## 4. Kết quả thực tế (Result)
- **Trạng thái thực tế:** {status}
- **Môi trường:** {report['environment']}; V0 CPU, chạy local.
- **Phiên bản:** `{report['commit']}` và manifest SHA-256 trong `output/stage{report['stage']}/testing/results.json`.
- **Thời gian chạy case:** {row['duration_ms']:.3f} ms (gồm process/I/O; khác timing thuật toán).
- **Log đầu ra / Quan sát:**

```text
{row['log']}
```

- **File kết quả sinh ra:**
{artifacts}
- **Nhận xét / Lỗi phát hiện:** {issue}
"""
        if issue_links:
            content += "\n" + "\n".join(issue_links) + "\n"
        path.write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=[5, 6], required=True)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--case", type=int, action="append", dest="cases")
    parser.add_argument("--update-reports", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    build = (args.build or root / "build/stage56-testing").resolve()
    build_tests(root, build, args.stage)
    report = run_stage(root, build, args.stage, args.cases)
    if args.update_reports:
        update_reports(root, report)
    for row in report["results"]:
        print(f"[{row['status']}] {row['case']} - {row['title']}")
    return int(any(row["status"] != "PASS" for row in report["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
