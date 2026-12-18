"""Hybrid retrieval and graph browsing routes."""

import re
from typing import Any

from fastapi import APIRouter

from app_state import graph_store, vector_store, workspace_dir
from image_search import image_search
from schemas import SearchRequest
from services.vision_labeler import COLOR_LABELS, OBJECT_LABELS


router = APIRouter()

_OBJECT_GROUPS = {
    "shoe": {"shoe", "sneaker", "boot", "sandal", "high heel", "slipper"},
    "shirt": {"shirt", "t-shirt", "blouse"},
    "pants": {"pants", "jeans", "shorts"},
    "handbag": {"handbag", "backpack"},
}
_COLOR_GROUPS = {"brown": {"brown", "beige"}, "gray": {"gray", "grey"}}


def _visual_query_constraints(query: str) -> tuple[str | None, str | None]:
    normalized = query.casefold()
    color = next((label for label in COLOR_LABELS
                  if re.search(rf"(?<![a-z]){re.escape(label)}s?(?![a-z])", normalized)), None)
    if color == "gray" and re.search(r"\bgrey\b", normalized):
        color = "gray"
    object_name = None
    for label in sorted(OBJECT_LABELS, key=len, reverse=True):
        variants = {label, f"{label}s"}
        if label.endswith(("s", "x", "ch", "sh")):
            variants.add(f"{label}es")
        if any(re.search(rf"(?<![a-z]){re.escape(variant)}(?![a-z])", normalized)
               for variant in variants):
            object_name = label
            break
    return color, object_name


def _matches_visual_constraints(
    record: dict[str, Any], color: str | None, object_name: str | None,
) -> bool:
    metadata = record.get("metadata") or {}
    labels = metadata.get("visual_labels") or {}
    actual_color = str(metadata.get("visual_color") or labels.get("color") or "").casefold()
    actual_object = str(metadata.get("visual_object") or labels.get("object") or "").casefold()
    if color and actual_color not in _COLOR_GROUPS.get(color, {color}):
        return False
    if object_name and actual_object not in _OBJECT_GROUPS.get(object_name, {object_name}):
        return False
    return True


@router.post("/api/workspaces/{workspace_id}/search")
def search(workspace_id: str, body: SearchRequest):
    workspace_dir(workspace_id)
    requested_color, requested_object = _visual_query_constraints(body.query)
    channels = []
    if body.mode in ("hybrid", "vector"):
        channels.append(("vector", vector_store.search(body.query, workspace_id, body.limit)))
    if body.mode in ("hybrid", "graph"):
        channels.append(("graph", graph_store.search(body.query, workspace_id, body.limit)))
    if body.mode in ("hybrid", "image", "visual"):
        image_limit = 100 if requested_color or requested_object else body.limit
        channels.append(("image", image_search.search_workspace(body.query, workspace_id, image_limit)))
    merged = {}
    for source, records in channels:
        for rank, record in enumerate(records, start=1):
            key = record["id"]
            if key not in merged:
                merged[key] = {**record, "retrieved_by": [], "fusion_score": 0.0}
            merged[key]["retrieved_by"].append(source)
            merged[key]["fusion_score"] += {"image": 2.0, "vector": 1.0, "graph": 0.75}[source] / (60 + rank)
            if source == "image" or merged[key].get("score") is None:
                merged[key]["score"] = record.get("score")
    ordered = sorted(merged.values(), key=lambda item: item["fusion_score"], reverse=True)
    if requested_color or requested_object:
        ordered = [item for item in ordered
                   if _matches_visual_constraints(item, requested_color, requested_object)]
    return {"query": body.query, "mode": body.mode, "results": ordered[:body.limit]}


@router.get("/api/workspaces/{workspace_id}/graph")
def graph(workspace_id: str, limit: int = 100):
    workspace_dir(workspace_id)
    return graph_store.snapshot(workspace_id, min(max(limit, 1), 500))
