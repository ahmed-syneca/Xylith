"""Background workflows for batch extraction and visual indexing."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import UUID

from app_state import ROOT, graph_store, read_manifest, vector_store, write_manifest, workspace_dir
from exif_services import extract_metadata
from image_search import image_search
from ocr_service import extract_text


_BATCH_LOCK = Lock()


def get_resumable_batch_files(workspace_id: str, batch_id: str) -> list[dict[str, Any]]:
    """Recover uncommitted staged/canonical files for one interrupted batch."""
    data = read_manifest()
    workspace = data.get("workspaces", {}).get(workspace_id)
    batch = workspace.get("batches", {}).get(batch_id) if workspace else None
    if not workspace or not batch:
        return []

    workspace_root = workspace_dir(workspace_id).resolve()
    assets_dir = (workspace_root / "assets").resolve()
    committed = {item.get("id") for item in graph_store.list_assets(workspace_id)}
    specs = batch.get("items")
    candidates: list[dict[str, Any]] = []

    if isinstance(specs, list) and specs:
        for spec in specs:
            asset_id = spec.get("id")
            if not asset_id or asset_id in committed:
                continue
            relative = Path(spec.get("path", ""))
            source = (ROOT / relative).resolve() if not relative.is_absolute() else relative.resolve()
            if ROOT not in source.parents:
                continue
            if not source.is_file():
                source = (assets_dir / f"{asset_id}{Path(spec.get('filename', '')).suffix}").resolve()
            if source.is_file() and assets_dir in source.parents:
                candidates.append({
                    "id": asset_id,
                    "path": str(source),
                    "filename": spec.get("filename") or source.name,
                    "media_type": spec.get("media_type") or "application/octet-stream",
                })
        return candidates

    # Older manifests did not save each staged file. Recover safely from the
    # workspace folder when this batch is the only interrupted batch there.
    interrupted = [
        value for value in workspace.get("batches", {}).values()
        if value.get("status") in ("interrupted", "running", "queued")
    ]
    if len(interrupted) != 1 or interrupted[0].get("id") != batch_id:
        return []

    for source in assets_dir.iterdir():
        if not source.is_file():
            continue
        stem = source.stem
        if stem.startswith("upload-"):
            stem = stem[len("upload-"):]
        try:
            asset_id = str(UUID(stem))
        except ValueError:
            continue
        if asset_id in committed:
            continue
        media_type = {
            ".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg", ".webp": "image/webp", ".tif": "image/tiff",
            ".tiff": "image/tiff", ".bmp": "image/bmp",
        }.get(source.suffix.lower(), "application/octet-stream")
        candidates.append({
            "id": asset_id, "path": str(source),
            "filename": source.name, "media_type": media_type,
        })
    return sorted(candidates, key=lambda item: item["path"].casefold())


def _process_batch(
    workspace_id: str,
    batch_id: str,
    files: list[dict[str, Any]],
    batch_size: int = 16,
) -> None:
    data = read_manifest()
    batch = data["workspaces"][workspace_id]["batches"][batch_id]
    batch.update({"status": "running", "stage": "starting", "current_filename": None})

    def persist_batch() -> None:
        current = read_manifest()
        current_batch = current["workspaces"][workspace_id]["batches"][batch_id]
        current_batch.update(batch)
        write_manifest(current)

    persist_batch()
    successes, failures = 0, list(batch.get("errors", []))
    visual_failures = []
    workers = max(1, min(int(os.getenv("INGEST_WORKERS", "4")), 8))

    def extract_item(item: dict[str, Any]):
        path = Path(item["path"])
        metadata, text, ocr_meta, errors = {}, "", {}, []
        for attempt in range(3):
            try:
                metadata = extract_metadata(str(path))
                break
            except Exception as exc:
                if attempt == 2:
                    errors.append({"method": "metadata", "error": str(exc)})
                else:
                    time.sleep(0.25 * (attempt + 1))
        for attempt in range(3):
            try:
                text, ocr_meta = extract_text(str(path))
                break
            except Exception as exc:
                if attempt == 2:
                    errors.append({"method": "text_extraction", "error": str(exc)})
                else:
                    time.sleep(0.25 * (attempt + 1))
        return metadata, text, ocr_meta, errors

    for start in range(0, len(files), batch_size):
        slice_ = files[start:start + batch_size]
        graph_items, image_items = [], []
        # Run extraction concurrently and persist its progress as files finish.
        extracted_items = [None] * len(slice_)
        batch["stage"] = "extracting_metadata"
        batch["current_filename"] = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_indexes = {
                pool.submit(extract_item, item): index
                for index, item in enumerate(slice_)
            }
            for future in as_completed(future_indexes):
                index = future_indexes[future]
                item = slice_[index]
                try:
                    extracted_items[index] = future.result()
                except Exception as exc:
                    extracted_items[index] = ({}, "", {}, [{
                        "method": "extraction", "error": str(exc),
                    }])
                batch["prepared"] = batch.get("prepared", 0) + 1
                batch["current_filename"] = Path(item["path"]).name
                persist_batch()

        for item, extraction in zip(slice_, extracted_items):
            path = Path(item["path"])
            asset_id = item["id"]
            metadata, text, ocr_meta, errors = extraction
            merged = {**metadata, **ocr_meta}
            record = {
                "id": asset_id,
                "workspace_id": workspace_id,
                "filename": item.get("filename") or path.name,
                "media_type": item["media_type"],
                "metadata": merged,
                "text": text,
                "status": "needs_review",
                "approved": False,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            graph_items.append(record)
            if errors:
                failures.append({"filename": path.name, "asset_id": asset_id, "errors": errors})
                batch["failed"] = len(failures)
                batch["errors"] = list(failures)
            asset_file = workspace_dir(workspace_id) / "assets" / f"{asset_id}{path.suffix.lower()}"
            shutil.copy2(path, asset_file)
            record["asset_path"] = str(asset_file.relative_to(ROOT))
            if item["media_type"].startswith("image/"):
                image_items.append({
                    "id": asset_id,
                    "workspace_id": workspace_id,
                    "filename": record["filename"],
                    "path": str(asset_file),
                    "metadata": merged,
                    "record": record,
                })
            path.unlink(missing_ok=True)
            batch["completed"] += 1
            batch["stage"] = "preparing_assets"
            batch["current_filename"] = path.name
            batch["progress"] = round(batch["completed"] / max(batch["total"], 1), 4)
            persist_batch()

        batch["stage"] = "indexing_images" if image_items else "storing_records"
        batch["current_filename"] = image_items[0]["filename"] if image_items else None
        persist_batch()
        for attempt in range(3):
            try:
                if image_items:
                    def image_progress(event: dict) -> None:
                        nonlocal failures
                        current_item = event.get("item") or {}
                        batch["stage"] = event.get("stage", "indexing_images")
                        if current_item:
                            batch["current_filename"] = current_item.get("filename")
                        if event.get("processed") and not event.get("indexed"):
                            error = event.get("error") or {}
                            failure = {
                                "filename": current_item.get("filename", error.get("asset_id")),
                                "asset_id": current_item.get("id"),
                                "errors": [{"method": "visual_embedding",
                                            "error": error.get("error", "Image indexing failed.")}],
                            }
                            failures.append(failure)
                            visual_failures.append(failure)
                            batch["visual_failed"] = batch.get("visual_failed", 0) + 1
                            batch["failed"] = len(failures)
                            batch["errors"] = list(failures)
                        elif event.get("processed"):
                            batch["visual_indexed"] = batch.get("visual_indexed", 0) + 1
                        persist_batch()

                    image_search.index_files(
                        image_items, batch_size=batch_size, progress_callback=image_progress,
                    )
                # Visual labels are added before records are persisted to both stores.
                batch["stage"] = "storing_records"
                batch["current_filename"] = None
                persist_batch()
                vector_items = []
                for record in graph_items:
                    payload_text = " ".join([
                        record["filename"],
                        json.dumps(record["metadata"], ensure_ascii=False),
                        record.get("text", ""),
                    ]).strip()
                    vector_items.append({"id": record["id"], "text": payload_text, "metadata": record})
                graph_store.upsert_assets(workspace_id, graph_items)
                vector_store.upsert_many(vector_items)
                successes += len(slice_)
                break
            except Exception as exc:
                if attempt == 2:
                    failures.extend({"filename": item["path"], "error": str(exc)} for item in slice_)
                else:
                    time.sleep(0.5 * (attempt + 1))
        batch["failed"] = len(failures)
        batch["progress"] = round(batch["completed"] / max(batch["total"], 1), 4)
        batch["errors"] = failures
        batch["stage"] = "completed_chunk"
        batch["current_filename"] = None
        persist_batch()

    batch["status"] = "completed" if not failures else ("partial" if successes else "failed")
    batch["stage"] = "finished"
    batch["current_filename"] = None
    batch["finished_at"] = datetime.now(timezone.utc).isoformat()
    image_assets = [
        asset for asset in graph_store.list_assets(workspace_id)
        if str(asset.get("media_type", "")).startswith("image/")
    ]
    indexed_images = image_search.count_workspace(workspace_id)
    data = read_manifest()
    data["workspaces"][workspace_id]["image_index"] = {
        "status": "completed" if indexed_images == len(image_assets) else "partial",
        "model": image_search.model_version,
        "total": len(image_assets),
        "completed": len(image_assets),
        "indexed": indexed_images,
        "skipped": max(0, len(image_assets) - indexed_images),
        "errors": visual_failures,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    persist_batch()


def process_batch(
    workspace_id: str,
    batch_id: str,
    files: list[dict[str, Any]],
    batch_size: int = 16,
) -> None:
    """Run a batch under one writer lock so progress stays consistent."""
    try:
        with _BATCH_LOCK:
            _process_batch(workspace_id, batch_id, files, batch_size)
    except Exception as exc:
        data = read_manifest()
        batch = data.get("workspaces", {}).get(workspace_id, {}).get("batches", {}).get(batch_id)
        if batch is not None:
            batch.update({
                "status": "failed", "stage": "failed", "current_filename": None,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            })
            batch.setdefault("errors", []).append({"error": str(exc)})
            batch["failed"] = len(batch["errors"])
            write_manifest(data)


def _run_image_index(workspace_id: str, batch_size: int = 16) -> None:
    """Rebuild the visual index and copy refreshed labels into text/graph stores."""
    data = read_manifest()
    workspace = data["workspaces"].get(workspace_id)
    if not workspace:
        return
    assets = [
        item for item in graph_store.list_assets(workspace_id)
        if str(item.get("media_type", "")).startswith("image/")
    ]
    job = workspace.get("image_index", {})
    job.update({
        "status": "running", "stage": "preparing", "current_filename": None,
        "model": image_search.model_version, "total": len(assets),
        "completed": 0, "indexed": 0, "skipped": 0, "errors": [],
        "started_at": datetime.now(timezone.utc).isoformat(),
    })
    workspace["image_index"] = job
    write_manifest(data)

    def save_job() -> None:
        current = read_manifest()
        current["workspaces"][workspace_id]["image_index"] = dict(job)
        write_manifest(current)

    items = []
    for asset in assets:
        path = (ROOT / asset.get("asset_path", "")).resolve()
        if ROOT in path.parents and path.is_file():
            items.append({
                "id": asset["id"], "workspace_id": workspace_id,
                "filename": asset.get("filename", path.name), "path": str(path),
                "metadata": asset.get("metadata", {}), "record": asset,
            })
        else:
            job["errors"].append({"asset_id": asset.get("id"), "error": "Asset file is missing."})
    job["total"] = len(items) + len(job["errors"])
    job["completed"] = len(job["errors"])
    job["skipped"] = len(job["errors"])
    save_job()

    def report_progress(event: dict) -> None:
        job["stage"] = event.get("stage", job.get("stage", "running"))
        item = event.get("item") or {}
        if item:
            job["current_filename"] = item.get("filename")
        if event.get("processed"):
            job["completed"] += 1
            if event.get("indexed"):
                job["indexed"] += 1
            else:
                job["skipped"] += 1
                error = event.get("error") or {
                    "asset_id": item.get("id"), "error": "Image could not be indexed."
                }
                job["errors"].append({
                    **error,
                    "filename": item.get("filename", error.get("asset_id", "")),
                })
        save_job()

    for start in range(0, len(items), batch_size):
        image_batch = items[start:start + batch_size]
        try:
            result = image_search.index_files(
                image_batch, batch_size=batch_size, progress_callback=report_progress,
            )
            labeled_records = [
                item["record"] for item in image_batch
                if isinstance(item.get("record"), dict)
                and item["record"].get("metadata", {}).get("visual_labels")
            ]
            if labeled_records:
                job["stage"] = "saving_metadata"
                save_job()
                graph_store.upsert_assets(workspace_id, labeled_records)
                vector_store.upsert_many([
                    {
                        "id": record["id"],
                        "text": " ".join([
                            record["filename"],
                            json.dumps(record.get("metadata", {}), ensure_ascii=False),
                            record.get("text", ""),
                        ]).strip(),
                        "metadata": record,
                    }
                    for record in labeled_records
                ])
        except Exception as exc:
            job["errors"].append({
                "asset_id": None, "filename": "batch metadata update",
                "error": f"Could not update graph/vector metadata: {exc}",
            })
            save_job()

    try:
        job["indexed"] = image_search.count_workspace(workspace_id)
    except Exception as exc:
        job["errors"].append({"asset_id": None, "error": f"Could not count indexed images: {exc}"})
    job["skipped"] = max(0, job["total"] - job["indexed"])
    job["completed"] = job["total"]
    job["stage"] = "finished"
    job["current_filename"] = None
    job["status"] = "completed" if not job["errors"] else "partial"
    job["finished_at"] = datetime.now(timezone.utc).isoformat()
    save_job()


def index_workspace_images(workspace_id: str, batch_size: int = 16) -> None:
    """Run indexing and persist a terminal failure instead of leaving it stuck."""
    try:
        _run_image_index(workspace_id, batch_size)
    except Exception as exc:
        data = read_manifest()
        workspace = data.get("workspaces", {}).get(workspace_id)
        if not workspace:
            return
        job = workspace.setdefault("image_index", {})
        job.update({
            "status": "failed",
            "stage": "failed",
            "current_filename": None,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        })
        job.setdefault("errors", []).append({"asset_id": None, "error": str(exc)})
        write_manifest(data)


def recover_interrupted_image_indexes() -> None:
    """Mark jobs interrupted by a server restart so the user can retry them."""
    data = read_manifest()
    changed = False
    for workspace in data.get("workspaces", {}).values():
        job = workspace.get("image_index", {})
        if job.get("status") in ("queued", "running"):
            job["status"] = "interrupted"
            job["stage"] = "interrupted"
            job["current_filename"] = None
            if not isinstance(job.get("errors"), list):
                job["errors"] = []
            job["errors"].append({
                "asset_id": None,
                "error": "Indexing stopped when the backend restarted. Start indexing again to retry.",
            })
            changed = True
        for batch in workspace.get("batches", {}).values():
            if batch.get("status") in ("queued", "running"):
                batch["status"] = "interrupted"
                batch["stage"] = "interrupted"
                batch["current_filename"] = None
                if not isinstance(batch.get("errors"), list):
                    batch["errors"] = []
                batch["errors"].append({
                    "error": "Batch stopped when the backend restarted. Re-submit the selected files to continue.",
                })
                batch["failed"] = len(batch["errors"])
                changed = True
    if changed:
        write_manifest(data)
