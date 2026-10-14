"""Tác giả: nhóm Stage 2 (có AI hỗ trợ). Chuyển ảnh thử nghiệm sang grayscale PGM.

Dùng Pillow (được cài sẵn trên Colab). Đây là bộ chuyển đổi phục vụ kiểm thử, không phải Stage 1.
"""

import argparse
from pathlib import Path
from PIL import Image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    destination = Path(args.output)

    destination.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(args.input) as image:
        image.convert("L").save(destination, format="PPM")
