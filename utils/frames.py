"""Frame file discovery shared by the dataset and audit tools."""

from __future__ import annotations

from pathlib import Path


def list_jpg_frames(folder: Path) -> list[Path]:
    """Return JPG files in a folder, numeric stems first in numeric order."""
    return sorted(
        (
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
        ),
        key=lambda path: (
            (0, int(path.stem)) if path.stem.isdecimal() else (1, path.stem)
        ),
    )
