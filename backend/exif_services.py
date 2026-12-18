from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def extract_metadata(file_path: str) -> dict[str, Any]:
    """Read standard image/document metadata with ExifTool when available."""
    executable = shutil.which("exiftool")
    if not executable:
        return {"metadata_method": "exiftool_unavailable"}
    result = subprocess.run([executable, "-json", "-G1", file_path], capture_output=True,
                          text=True, check=True, timeout=30)
    records = json.loads(result.stdout or "[]")
    return records[0] if records else {}
