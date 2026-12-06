#!/usr/bin/env python3
"""Clone the project and prepare its dataset for the final Colab notebook."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


REPOSITORY_URL = "https://github.com/Taylor3691/parallel-programing.git"
DATASET_FILE_ID = "16XZTUzyylswTULA_D8a-KE7fKgOrdL4e"


def _project_root_default() -> Path:
    if Path("/content").is_dir():
        return Path("/content/parallel-programing")
    return Path.cwd() / "parallel-programing"


def _ensure_project(project_root: Path, repository_url: str) -> None:
    if (project_root / "CMakeLists.txt").is_file():
        print(f"Using project at {project_root}")
        return
    if project_root.exists() and any(project_root.iterdir()):
        raise RuntimeError(
            f"{project_root} exists but is not a project checkout; move it or choose another root."
        )
    project_root.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "-b", "main", repository_url, str(project_root)],
        check=True,
    )


def _load_gdown():
    if importlib.util.find_spec("gdown") is None:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "gdown"],
            check=True,
        )
    import gdown

    return gdown


def _find_dataset_root(extracted_root: Path) -> Path:
    dataset_roots = [
        path.parent
        for path in extracted_root.rglob("metadata.csv")
        if (path.parent / "processed").is_dir()
    ]
    if len(dataset_roots) != 1:
        raise RuntimeError(
            "Expected one dataset folder containing metadata.csv and processed/; "
            f"found {len(dataset_roots)}."
        )
    return dataset_roots[0]


def _download_and_extract_dataset(project_root: Path, file_id: str) -> Path:
    gdown = _load_gdown()
    with tempfile.TemporaryDirectory(prefix="parallel_programing_dataset_") as temporary_directory:
        temporary_root = Path(temporary_directory)
        archive_path = temporary_root / "datasets.zip"
        downloaded_path = gdown.download(id=file_id, output=str(archive_path), quiet=False)
        if downloaded_path is None or not archive_path.is_file() or archive_path.stat().st_size == 0:
            raise RuntimeError("Google Drive did not return a valid datasets.zip download.")

        extracted_root = temporary_root / "extracted"
        extracted_root.mkdir()
        resolved_root = extracted_root.resolve()
        with zipfile.ZipFile(archive_path) as archive:
            for entry in archive.infolist():
                target = (extracted_root / entry.filename).resolve()
                try:
                    target.relative_to(resolved_root)
                except ValueError as exc:
                    raise RuntimeError(f"Unsafe path in dataset archive: {entry.filename}") from exc
            corrupt_entry = archive.testzip()
            if corrupt_entry is not None:
                raise RuntimeError(f"Corrupt entry in dataset archive: {corrupt_entry}")
            archive.extractall(extracted_root)

        dataset_source = _find_dataset_root(extracted_root)
        dataset_destination = project_root / "datasets"
        shutil.copytree(dataset_source, dataset_destination, dirs_exist_ok=True)
        if not (dataset_destination / "metadata.csv").is_file():
            raise RuntimeError(f"Dataset metadata missing after extraction: {dataset_destination}")
        if not (dataset_destination / "processed").is_dir():
            raise RuntimeError(f"Processed images missing after extraction: {dataset_destination}")
        return dataset_destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=_project_root_default())
    parser.add_argument("--repository-url", default=REPOSITORY_URL)
    parser.add_argument("--dataset-file-id", default=DATASET_FILE_ID)
    args = parser.parse_args()

    _ensure_project(args.project_root, args.repository_url)
    dataset_path = _download_and_extract_dataset(args.project_root, args.dataset_file_id)
    print(f"Project ready: {args.project_root}")
    print(f"Dataset ready: {dataset_path}")


if __name__ == "__main__":
    main()
