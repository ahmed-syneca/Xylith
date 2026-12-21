"""Upload, batch status, asset review, and visual indexing routes."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app_state import ROOT, graph_store, read_manifest, vector_store, write_manifest, workspace_dir
from image_search import image_search
from schemas import ReviewPatch
from services.ingestion import (
    get_resumable_batch_files,
    index_workspace_images,
    process_batch,
)


router = APIRouter()


@router.post("/api/workspaces/{workspace_id}/ingest")
async def ingest(
    workspace_id: str,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
):
    workspace = read_manifest()["workspaces"].get(workspace_id)
    if workspace and workspace.get("status") == "finalized":
        raise HTTPException(409, "This workspace is finalized. Create another workspace to ingest more assets.")
    ws_path = workspace_dir(workspace_id)
    if not files:
        raise HTTPException(400, "Upload at least one image or document")
    if len(files) > 600:
        raise HTTPException(413, "A batch can contain at most 600 assets.")
    allowed = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".pdf"}
    batch_id = str(uuid.uuid4())
    staged, rejected, batch_bytes = [], [], 0
    for upload in files:
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in allowed:
            rejected.append({"filename": upload.filename, "error": "Unsupported file type"})
            continue
        content = await upload.read()
        if not content or len(content) > 30 * 1024 * 1024:
            rejected.append({"filename": upload.filename, "error": "Empty file or larger than 30 MB"})
            continue
        batch_bytes += len(content)
        if batch_bytes > 2 * 1024 * 1024 * 1024:
            rejected.append({"filename": upload.filename, "error": "Batch exceeds the 2 GB upload limit"})
            break
        asset_id = str(uuid.uuid4())
        destination = ws_path / "assets" / f"upload-{asset_id}{suffix}"
        destination.write_bytes(content)
        staged.append({
            "id": asset_id,
            "path": str(destination),
            "filename": upload.filename or destination.name,
            "media_type": upload.content_type or "application/octet-stream",
        })

    data = read_manifest()
    batches = data["workspaces"][workspace_id].setdefault("batches", {})
    batches[batch_id] = {
        "id": batch_id, "status": "queued", "stage": "queued",
        "current_filename": None, "total": len(staged), "completed": 0,
        "prepared": 0, "visual_indexed": 0, "visual_failed": 0,
        "failed": len(rejected), "progress": 0, "errors": rejected,
        "items": [
            {
                "id": item["id"],
                "path": Path(item["path"]).resolve().relative_to(ROOT).as_posix(),
                "filename": item["filename"],
                "media_type": item["media_type"],
            }
            for item in staged
        ],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_manifest(data)
    if staged:
        background_tasks.add_task(process_batch, workspace_id, batch_id, staged)
    else:
        batches[batch_id]["status"] = "failed"
        write_manifest(data)
    return {"batch_id": batch_id, **batches[batch_id]}


@router.post("/api/workspaces/{workspace_id}/batches/{batch_id}/resume")
def resume_batch(workspace_id: str, batch_id: str, background_tasks: BackgroundTasks):
    workspace_dir(workspace_id)
    data = read_manifest()
    workspace = data["workspaces"][workspace_id]
    batch = workspace.get("batches", {}).get(batch_id)
    if not batch:
        raise HTTPException(404, "Batch not found")
    if batch.get("status") in ("queued", "running"):
        return batch
    files = get_resumable_batch_files(workspace_id, batch_id)
    if not files:
        raise HTTPException(409, "No unprocessed batch files could be recovered. Please select the files and start a new batch.")

    total = max(int(batch.get("total", len(files))), len(files))
    completed = total - len(files)
    batch.update({
        "status": "queued", "stage": "queued", "current_filename": None,
        "total": total, "completed": completed, "prepared": completed,
        "failed": 0, "progress": completed / max(total, 1),
        "visual_indexed": 0, "visual_failed": 0, "errors": [],
        "retry_count": batch.get("retry_count", 0) + 1,
    })
    write_manifest(data)
    background_tasks.add_task(process_batch, workspace_id, batch_id, files)
    return {"batch_id": batch_id, **batch}


@router.get("/api/workspaces/{workspace_id}/assets/{asset_id}/file")
def preview_asset(workspace_id: str, asset_id: str):
    workspace_dir(workspace_id)
    asset = graph_store.get_asset(workspace_id, asset_id)
    if not asset:
        raise HTTPException(404, "Asset not found")
    path = (ROOT / asset.get("asset_path", "")).resolve()
    if ROOT not in path.parents or not path.is_file():
        raise HTTPException(404, "Asset file not found")
    return FileResponse(
        path,
        media_type=asset.get("media_type", "application/octet-stream"),
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/api/workspaces/{workspace_id}/batches/{batch_id}")
def get_batch(workspace_id: str, batch_id: str):
    workspace_dir(workspace_id)
    batch = read_manifest()["workspaces"][workspace_id].get("batches", {}).get(batch_id)
    if not batch:
        raise HTTPException(404, "Batch not found")
    return batch


@router.get("/api/workspaces/{workspace_id}/assets")
def list_assets(workspace_id: str, status: str | None = None):
    workspace_dir(workspace_id)
    workspace = read_manifest()["workspaces"][workspace_id]
    records = graph_store.list_assets(workspace_id)
    if status:
        records = [record for record in records if record.get("status") == status]
    return {"assets": records, "batches": list(workspace.get("batches", {}).values())}


@router.patch("/api/workspaces/{workspace_id}/assets/{asset_id}")
def update_asset(workspace_id: str, asset_id: str, patch: ReviewPatch):
    workspace_dir(workspace_id)
    updated = graph_store.update_asset(workspace_id, asset_id, patch.model_dump(exclude_unset=True))
    vector_store.upsert_many([{
        "id": asset_id,
        "text": json.dumps(updated, ensure_ascii=False),
        "metadata": updated,
    }])
    return updated


@router.post("/api/workspaces/{workspace_id}/images/index")
def start_image_index(workspace_id: str, background_tasks: BackgroundTasks):
    workspace_dir(workspace_id)
    data = read_manifest()
    job = data["workspaces"][workspace_id].get("image_index", {})
    if job.get("status") in ("queued", "running") and job.get("model") == image_search.model_version:
        return job
    image_count = sum(
        str(asset.get("media_type", "")).startswith("image/")
        for asset in graph_store.list_assets(workspace_id)
    )
    job = {
        "status": "queued", "stage": "queued", "current_filename": None,
        "model": image_search.model_version, "total": image_count,
        "completed": 0, "indexed": 0, "skipped": 0, "errors": [],
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    data["workspaces"][workspace_id]["image_index"] = job
    write_manifest(data)
    background_tasks.add_task(index_workspace_images, workspace_id)
    return job


@router.get("/api/workspaces/{workspace_id}/images/index")
def get_image_index_status(workspace_id: str):
    workspace_dir(workspace_id)
    job = read_manifest()["workspaces"][workspace_id].get("image_index", {})
    if job.get("model") == image_search.model_version:
        return {**job, "needs_reindex": False}
    image_count = sum(
        str(asset.get("media_type", "")).startswith("image/")
        for asset in graph_store.list_assets(workspace_id)
    )
    return {
        "status": "not_started", "model": image_search.model_version,
        "needs_reindex": image_count > 0, "total": image_count,
        "completed": 0, "indexed": 0, "skipped": 0, "errors": [],
    }
