"""Shared application paths, database stores, and workspace helpers."""

import json
import os
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from graph_db import GraphStore
from vector_db import VectorStore


ROOT = Path(os.getenv("XYLITH_DATA_DIR", "./data")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
MANIFEST = ROOT / "manifest.json"
vector_store = VectorStore(ROOT / "vectors")
graph_store = GraphStore(ROOT / "graph.kuzu")


def read_manifest() -> dict[str, Any]:
    try:
        value = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if isinstance(value, dict):
            return value
    except (OSError, json.JSONDecodeError):
        pass
    return {"workspaces": {}}


def write_manifest(value: dict[str, Any]) -> None:
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(MANIFEST)


def workspace_dir(workspace_id: str) -> Path:
    workspace = read_manifest()["workspaces"].get(workspace_id)
    if not workspace:
        raise HTTPException(404, "Workspace not found")
    path = (ROOT / workspace["directory"]).resolve()
    if ROOT not in path.parents:
        raise HTTPException(400, "Invalid workspace path")
    return path
