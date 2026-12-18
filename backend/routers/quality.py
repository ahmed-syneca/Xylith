"""Evaluation, finalization, and portable export routes."""

import io
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app_state import ROOT, graph_store, read_manifest, write_manifest, workspace_dir


router = APIRouter()


def build_evaluation(workspace_id: str) -> dict:
    assets = graph_store.list_assets(workspace_id)
    issues = []
    if not assets:
        issues.append({"asset_id": None, "code": "empty_workspace"})
    required_fields = {
        "id", "workspace_id", "filename", "media_type", "metadata", "text", "status", "approved",
    }
    for item in assets:
        missing = sorted(required_fields - item.keys())
        if missing:
            issues.append({"asset_id": item.get("id"), "code": "schema_missing_fields", "fields": missing})
        if not item.get("filename"):
            issues.append({"asset_id": item["id"], "code": "missing_filename"})
        if not item.get("metadata"):
            issues.append({"asset_id": item["id"], "code": "empty_metadata"})
        if not item.get("text") and item.get("media_type", "").startswith("image/"):
            issues.append({"asset_id": item["id"], "code": "no_ocr_text"})
        if item.get("status") == "needs_review":
            issues.append({"asset_id": item["id"], "code": "pending_review"})
        metadata = item.get("metadata")
        regions = metadata.get("layout_regions", []) if isinstance(metadata, dict) else []
        confidences = [
            region.get("confidence") for region in regions
            if isinstance(region, dict) and isinstance(region.get("confidence"), (int, float))
        ]
        if confidences and sum(confidences) / len(confidences) < 0.35:
            issues.append({"asset_id": item["id"], "code": "low_ocr_confidence"})
    return {
        "workspace_id": workspace_id,
        "asset_count": len(assets),
        "issue_count": len(issues),
        "coverage": round(
            sum(bool(str(item.get("text") or "").strip()) or bool(item.get("metadata")) for item in assets)
            / max(len(assets), 1), 4,
        ),
        "schema_valid": all(
            required_fields.issubset(item) and isinstance(item.get("metadata"), dict)
            for item in assets
        ),
        "issues": issues[:500],
    }


@router.post("/api/workspaces/{workspace_id}/evaluate")
def evaluate(workspace_id: str):
    workspace_dir(workspace_id)
    return build_evaluation(workspace_id)


@router.post("/api/workspaces/{workspace_id}/finalize")
def finalize_workspace(workspace_id: str):
    workspace_dir(workspace_id)
    report = build_evaluation(workspace_id)
    if report["issue_count"] or not report["schema_valid"]:
        raise HTTPException(409, {
            "message": "Resolve evaluation findings and approve assets before finalizing.",
            "evaluation": report,
        })
    data = read_manifest()
    workspace = data["workspaces"][workspace_id]
    workspace["status"] = "finalized"
    workspace["finalized_at"] = datetime.now(timezone.utc).isoformat()
    write_manifest(data)
    return workspace


@router.get("/api/workspaces/{workspace_id}/export")
def export_workspace(workspace_id: str, format: str = "json"):
    workspace_dir(workspace_id)
    workspace = read_manifest()["workspaces"][workspace_id]
    assets = graph_store.list_assets(workspace_id)
    archive_assets = []
    for asset in assets:
        item = dict(asset)
        item["asset_path"] = f"assets/{item['id']}-{Path(item['filename']).name}"
        archive_assets.append(item)
    manifest = {
        "schema": "xylith.kb.export",
        "schema_version": "1.0.0",
        "workspace": {"id": workspace["id"], "name": workspace["name"], "status": workspace["status"]},
        "assets": archive_assets,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "entities": graph_store.list_entities(workspace_id),
        "relationships": graph_store.list_relationships(workspace_id),
    }
    if format == "json":
        return manifest
    if format != "zip":
        raise HTTPException(400, "format must be json or zip")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        archive.write(Path(__file__).parents[1] / "docs" / "export-schema.json", "schema/export-schema.json")
        for asset, exported in zip(assets, archive_assets):
            source = (ROOT / asset.get("asset_path", "")).resolve()
            if ROOT in source.parents and source.is_file():
                archive.write(source, exported["asset_path"])
    buffer.seek(0)
    filename = f"{re.sub(r'[^A-Za-z0-9._-]+', '-', workspace['name']).strip('-') or 'knowledge-base'}.xylith-kb.zip"
    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
