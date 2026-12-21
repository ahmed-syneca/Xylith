"""Workspace creation, deletion, listing, and service health routes."""

import shutil
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter

from app_state import ROOT, graph_store, read_manifest, vector_store, write_manifest, workspace_dir
from schemas import WorkspaceCreate


router = APIRouter()


@router.get("/api/health")
def health():
    return {"status": "ok", "vector": vector_store.status(), "graph": graph_store.status()}


@router.get("/api/workspaces")
def list_workspaces():
    return list(read_manifest()["workspaces"].values())


@router.post("/api/workspaces")
def create_workspace(body: WorkspaceCreate):
    data = read_manifest()
    workspace_id = str(uuid.uuid4())
    directory = f"workspaces/{workspace_id}"
    (ROOT / directory / "assets").mkdir(parents=True, exist_ok=True)
    workspace = {
        "id": workspace_id,
        "name": body.name.strip(),
        "directory": directory,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "active",
    }
    data["workspaces"][workspace_id] = workspace
    write_manifest(data)
    graph_store.create_workspace(workspace_id, workspace["name"])
    return workspace


@router.delete("/api/workspaces/{workspace_id}")
def delete_workspace(workspace_id: str):
    path = workspace_dir(workspace_id)
    data = read_manifest()
    del data["workspaces"][workspace_id]
    write_manifest(data)
    shutil.rmtree(path, ignore_errors=True)
    graph_store.delete_workspace(workspace_id)
    vector_store.delete_workspace(workspace_id)
    return {"deleted": workspace_id}
