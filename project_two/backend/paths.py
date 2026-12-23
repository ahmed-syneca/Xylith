"""Where the backend keeps its data (XYLITH_DATA_DIR, default ./data)."""

import os
from pathlib import Path


def data_root() -> Path:
    """Return the data folder, following `data` when it is a git symlink.

    The repository stores `data` as a symlink to the shared data folder. On a
    checkout without symlink support (Windows without Developer Mode, or
    core.symlinks=false) git writes it as a small text file holding the target
    path instead, so that path is followed here.
    """
    path = Path(os.getenv("XYLITH_DATA_DIR", "./data"))
    if path.is_file() and path.stat().st_size < 1024:
        target = path.read_text(encoding="utf-8").strip()
        if target and "\n" not in target:
            path = path.parent / target
    return path.resolve()
