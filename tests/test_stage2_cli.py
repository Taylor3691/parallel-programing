"""Tác giả: nhóm Stage 2 (có AI hỗ trợ). Kiểm tra tính hợp lệ của ảnh/cấu hình đầu vào và các tệp xuất ra."""

import csv
import json
import pathlib
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))

from make_dog_fixture import generate


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def main(binary):
    with tempfile.TemporaryDirectory(prefix="dog-cli-") as temporary:
        root = pathlib.Path(temporary)
        samples = {
            "ascii.pgm": b"P2\n# comment\n3 3\n255\n" + b"128 " * 9,
            "binary.pgm": b"P5\n3 3\n255\n" + bytes([10]) * 9,
            "wide.pgm": b"P5\n3 3\n65535\n" + struct.pack(">9H", *([32768] * 9)),
        }

        generate(root)

        for name, data in samples.items():
            (root / name).write_bytes(data)

        for name in [*samples, "blobs.pgm"]:
            output = root / (name + "-out")
            result = subprocess.run(
                [binary, str(root / name), str(output), "--runs", "1", "--image-id", 'left,"quoted"'],
                text=True, capture_output=True,
            )

            check(result.returncode == 0, result.stderr)
            metadata = json.loads((output / "metadata.json").read_text())

            check(metadata["image_id"] == 'left,"quoted"', "JSON escaping failed")

            with (output / "keypoints.csv").open() as stream:
                rows = list(csv.DictReader(stream))

            check(len(rows) == metadata["keypoints"], "CSV count disagrees with metadata")

            for row in rows:
                check(row["image_id"] == 'left,"quoted"', "CSV escaping failed")

            check(bool(rows) == (name == "blobs.pgm"), "Unexpected fixture detection")
            check((output / "response.csv").stat().st_size > 0, "Missing response map")
            check((output / "keypoints.ppm").stat().st_size > 0, "Missing visualization")

        plain = root/"blobs.pgm-out"
        traced = root/"traced"
        result = subprocess.run([binary,str(root/"blobs.pgm"),str(traced),"--runs","1","--trace","1","--image-id",'left,"quoted"'],text=True,capture_output=True)

        check(result.returncode == 0,result.stderr)
        check((plain/"keypoints.csv").read_bytes() == (traced/"keypoints.csv").read_bytes(),"Trace changed detection")

        with (traced/"trace/layers.csv").open() as stream:
            layers = list(csv.DictReader(stream))

        check(len(layers) == 44,"Missing pyramid layers")

        for layer in layers:
            with (traced/"trace"/layer["file"]).open() as stream:
                values = list(csv.reader(stream))

            check(len(values) == int(layer["height"]) and all(len(row) == int(layer["width"]) for row in values),"Invalid trace dimensions")

        counts = []

        for name in ("extrema","refined","filtered","selected"):
            with (traced/"trace"/(name+".csv")).open() as stream:
                counts.append(len(list(csv.DictReader(stream))))

        check(all(a >= b for a,b in zip(counts,counts[1:])) and counts[-1] > 0,"Invalid candidate progression")
        (root / "truncated.pgm").write_bytes(b"P5\n3 3\n255\n\x00")
        (root / "bad.conf").write_text("response_threshold=nan\n")
        (root / "unknown.conf").write_text("unknown=1\n")
        bad_commands = [
            [str(root / "truncated.pgm"), str(root / "bad")],
            [str(root / "missing.pgm"), str(root / "bad")],
            [str(root / "ascii.pgm"), str(root / "bad"), "--runs", "0"],
            [str(root / "ascii.pgm"), str(root / "bad"), "--config", str(root / "bad.conf")],
            [str(root / "ascii.pgm"), str(root / "bad"), "--config", str(root / "unknown.conf")],
        ]

        for args in bad_commands:
            result = subprocess.run([binary, *args], text=True, capture_output=True)

            check(result.returncode != 0 and bool(result.stderr.strip()), "Invalid input was accepted")

    print("CLI format and error tests passed")


if __name__ == "__main__":
    main(str(pathlib.Path(sys.argv[1]).resolve()))
