"""Tác giả: nhóm Stage 2 (có AI hỗ trợ). Tạo ảnh kiểm thử không cần thư viện ngoài."""

import argparse
import math
from pathlib import Path


def generate(directory):
    directory = Path(directory)

    directory.mkdir(parents=True, exist_ok=True)
    width, height = 192, 160
    blobs = [(35.3, 38.2, 2.8, 0.4), (105.2, 43.4, 5.0, -0.4), (70.4, 115.3, 8.0, 0.4)]
    pixels = bytearray()

    for y in range(height):
        for x in range(width):
            value = 0.5 + sum(
                amplitude * math.exp(-((x-cx)**2 + (y-cy)**2)/(2*sigma**2))
                for cx, cy, sigma, amplitude in blobs
            )

            pixels.append(round(max(0, min(1, value))*255))

    path = directory / "blobs.pgm"

    path.write_bytes(f"P5\n{width} {height}\n255\n".encode() + pixels)
    assert len(pixels) == width*height and min(pixels) >= 0 and max(pixels) <= 255
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("directory", nargs="?", default="output/fixtures")
    generate(parser.parse_args().directory)
