"""Hiển thị dữ liệu trung gian thật do detector C++/CUDA xuất; không tính lại thuật toán."""

import csv
from pathlib import Path
import pandas as pd
from IPython.display import display
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def read_points(directory, name):
    with (Path(directory)/"trace"/f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def show_layers(directory, kind):
    directory = Path(directory)

    with (directory/"trace/layers.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["kind"] == kind]

    for octave in sorted({int(r["octave"]) for r in rows}):
        layers = [r for r in rows if int(r["octave"]) == octave]
        arrays = [np.loadtxt(directory/"trace"/r["file"], delimiter=",") for r in layers]
        limit = max(float(np.abs(a).max()) for a in arrays) if kind == "dog" else 1
        limit = max(limit, 1e-12)
        fig, axes = plt.subplots(1, len(layers), figsize=(3*len(layers), 3.5), squeeze=False)

        for axis, row, array in zip(axes[0], layers, arrays):
            image = axis.imshow(array, cmap="RdBu_r" if kind == "dog" else "gray",
                                vmin=-limit if kind == "dog" else 0, vmax=limit)

            axis.set_title(f'{kind} o={octave}, s={row["layer"]}\n{row["width"]}×{row["height"]}, σ={float(row["sigma"]):.2f}')
            axis.axis("off")

        fig.suptitle(f'DoG theo SIFT — {directory.name}: octave {octave}')
        fig.colorbar(image, ax=axes[0].tolist(), shrink=.7)
        plt.show()



def show_points(input_path, directory, name, title):
    rows = read_points(directory, name)
    fig, axis = plt.subplots(figsize=(8, 6))

    with Image.open(input_path) as image:
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)

    x = [float(r["x"]) for r in rows]
    y = [float(r["y"]) for r in rows]
    scale = [float(r["scale"]) for r in rows]
    response = [float(r["response"]) for r in rows]

    axis.scatter(x, y, c=response, cmap="RdBu_r", s=20, edgecolors="black", linewidths=.3)

    if name == "selected":
        for px, py, sigma in zip(x, y, scale):
            axis.add_patch(plt.Circle((px, py), sigma, fill=False, color="lime", linewidth=.6))

    axis.set_title(f'DoG theo SIFT — {Path(directory).name}\n{title}: {len(rows)} điểm — {Path(input_path).name}')
    axis.axis("off")
    plt.show()
    display(pd.DataFrame([{
        'Mốc xử lý': title, 'Số điểm': len(rows),
        'Scale nhỏ nhất': min(scale) if rows else None,
        'Scale lớn nhất': max(scale) if rows else None,
        'Response nhỏ nhất': min(response) if rows else None,
        'Response lớn nhất': max(response) if rows else None,
    }]).round(6))

    return rows
