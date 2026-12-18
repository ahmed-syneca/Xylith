"""HTTP routes for the domain-agnostic retrieval pipeline (mounted at /api/retrieval)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from threading import Lock

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field

from .examples import examples as make_examples
from .extract import colour_table, sha256_file
from .pipeline import ingest_folder, learn
from .query import Searcher, parse
from .store import Store

router = APIRouter(prefix="/api/retrieval", tags=["retrieval"])
ROOT = Path(os.getenv("XYLITH_DATA_DIR", "./data")).resolve() / "retrieval"
# Folders the server may index. Defaults to the data directory; set RETRIEVAL_ALLOWED_ROOTS (os.pathsep-separated).
ALLOWED = [Path(p).resolve() for p in os.getenv("RETRIEVAL_ALLOWED_ROOTS", str(ROOT.parent)).split(os.pathsep) if p]
# Extra folders whose */index.sqlite are listed as collections (e.g. the benchmark sets).
EXTRA = [Path(p).resolve() for p in os.getenv("RETRIEVAL_EXTRA_DIRS", str(ROOT.parent / "bench")).split(os.pathsep) if p]
THUMBS = ROOT / "thumbs"
_stores: dict[str, Store] = {}
_jobs: dict[str, dict] = {}
_lock = Lock()


def _paths() -> dict[str, Path]:
    found = {p.stem: p for p in sorted(ROOT.glob("*.sqlite"))} if ROOT.is_dir() else {}
    for d in EXTRA:
        for p in sorted(d.glob("*/index.sqlite")):
            found.setdefault(p.parent.name, p)
    return found


def _store(name: str, create: bool = False) -> Store:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise HTTPException(400, "Collection names use letters, digits, '-' and '_' only.")
    with _lock:
        if name not in _stores:
            path = _paths().get(name)
            if path is None:
                if not create:
                    raise HTTPException(404, "Collection not found")
                path = ROOT / f"{name}.sqlite"
            _stores[name] = Store(path)
        return _stores[name]


class IndexRequest(BaseModel):
    folder: str
    ocr_mode: str = Field("always", pattern="^(auto|always|never)$")
    learn_after: bool = True


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(20, ge=1, le=200)


@router.get("/collections")
def collections():
    out = []
    for name in _paths():
        s = _store(name)
        out.append({"name": name, "assets": s.count(), "learn": s.setting("learn_summary"),
                    "job": _jobs.get(name)})
    return out


@router.post("/collections/{name}/index")
def index(name: str, body: IndexRequest, background: BackgroundTasks):
    folder = Path(body.folder).resolve()
    if not folder.is_dir():
        raise HTTPException(404, "Folder not found on the server.")
    if not any(folder == a or a in folder.parents for a in ALLOWED):
        raise HTTPException(403, "Folder is outside RETRIEVAL_ALLOWED_ROOTS.")
    if _jobs.get(name, {}).get("status") == "running":
        raise HTTPException(409, "An index job is already running for this collection.")
    store = _store(name, create=True)
    _jobs[name] = {"status": "running", "folder": str(folder)}

    def run():
        try:
            stats = ingest_folder(store, folder, ocr_mode=body.ocr_mode,
                                  progress=lambda s: _jobs[name].update(progress=s))
            _jobs[name].update(status="learning" if body.learn_after else "completed", stats=stats)
            if body.learn_after:
                _jobs[name].update(status="completed", learn=learn(store))
        except Exception as exc:
            _jobs[name].update(status="failed", error=f"{type(exc).__name__}: {exc}")

    background.add_task(run)
    return _jobs[name]


@router.get("/collections/{name}/index")
def index_status(name: str):
    _store(name)
    return _jobs.get(name, {"status": "idle"})


@router.post("/collections/{name}/learn")
def relearn(name: str):
    return learn(_store(name))


@router.post("/collections/{name}/search")
def search(name: str, body: SearchRequest):
    store = _store(name)
    out = Searcher(store).search(body.query, body.limit)
    for r in out["results"]:
        r["file_url"] = f"/api/retrieval/collections/{name}/assets/{r['id']}/file"
    return out


@router.get("/parse")
def parse_only(q: str):
    return parse(q)


@router.get("/collections/{name}/assets/{aid}")
def asset(name: str, aid: int):
    store = _store(name)
    rec = store.record(aid)
    if rec is None:
        raise HTTPException(404, "Asset not found")
    tags = store.db.execute("SELECT term, conf, source FROM tags WHERE asset_id=? ORDER BY conf DESC", (aid,)).fetchall()
    cl = store.db.execute("SELECT c.cluster, n.terms FROM clusters c JOIN cluster_names n USING(cluster) "
                          "WHERE c.asset_id=?", (aid,)).fetchone()
    return {"id": aid, "record": rec, "learned_tags": [{"term": t, "conf": c, "source": s} for t, c, s in tags],
            "cluster": {"id": cl[0], "terms": cl[1]} if cl else None}


@router.get("/collections/{name}/assets/{aid}/similar")
def similar(name: str, aid: int, limit: int = 20):
    return Searcher(_store(name)).similar(aid, limit)


@router.get("/collections/{name}/assets/{aid}/verify")
def verify(name: str, aid: int):
    """Re-hash the original file and compare with the checksum recorded at ingest."""
    rec = _store(name).record(aid)
    if rec is None:
        raise HTTPException(404, "Asset not found")
    path = Path(rec["raw"]["file"]["path"])
    if not path.is_file():
        return {"ok": False, "reason": "original file missing", "path": str(path)}
    now = sha256_file(path)
    return {"ok": now == rec["raw"]["file"]["sha256"], "recorded": rec["raw"]["file"]["sha256"], "current": now}


@router.get("/collections/{name}/assets/{aid}/file")
def file(name: str, aid: int):
    rec = _store(name).record(aid)
    if rec is None or not Path(rec["raw"]["file"]["path"]).is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(rec["raw"]["file"]["path"])


@router.get("/collections/{name}/overview")
def overview(name: str):
    """Counts, date range, learned clusters (with cover images) and the colour palette."""
    store = _store(name)
    db = store.db
    lo, hi = db.execute("SELECT min(date), max(date) FROM assets").fetchone()
    clusters = []
    for cid, terms, size in db.execute("SELECT cluster, terms, size FROM cluster_names ORDER BY size DESC"):
        covers = [r[0] for r in db.execute("SELECT asset_id FROM clusters WHERE cluster=? ORDER BY sim DESC LIMIT 4",
                                           (cid,))]
        clusters.append({"id": cid, "terms": json.loads(terms), "size": size, "covers": covers})
    names, _, _ = colour_table()
    import json as _j
    palette = {}
    for cname, rgbs in _j.loads((Path(__file__).with_name("data") / "colors.json").read_text())["names"].items():
        palette[cname] = "#%02x%02x%02x" % tuple(rgbs[0])
    return {"name": name, "assets": store.count(), "date_range": [lo, hi], "learn": store.setting("learn_summary"),
            "weights": store.setting("weights"), "clusters": clusters, "palette": palette}


@router.get("/collections/{name}/examples")
def examples(name: str):
    return make_examples(_store(name))


@router.get("/collections/{name}/clusters/{cid}")
def cluster_assets(name: str, cid: int, limit: int = 60):
    store = _store(name)
    ids = [r[0] for r in store.db.execute("SELECT asset_id FROM clusters WHERE cluster=? ORDER BY sim DESC LIMIT ?",
                                          (cid, min(max(limit, 1), 500)))]
    sums = store.summaries(ids)
    return [{"id": a, "filename": sums[a]["filename"], "path": sums[a]["relative_path"], "date": sums[a]["date"]}
            for a in ids]


@router.get("/collections/{name}/assets/{aid}/thumb")
def thumb(name: str, aid: int, size: int = 480):
    """Cached JPEG thumbnail keyed by the original's checksum (the original is never modified)."""
    rec = _store(name).record(aid)
    if rec is None:
        raise HTTPException(404, "Asset not found")
    size = 960 if size > 480 else 480
    out = THUMBS / f"{rec['raw']['file']['sha256']}_{size}.jpg"
    if not out.is_file():
        src = Path(rec["raw"]["file"]["path"])
        if not src.is_file():
            raise HTTPException(404, "Original file missing")
        THUMBS.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im.draft("RGB", (size * 2, size * 2))
            im = im.convert("RGB")
            im.thumbnail((size, size * 2))
            tmp = out.with_suffix(f".{os.getpid()}.{id(im)}.tmp")  # unique per request: safe under concurrency
            im.save(tmp, "JPEG", quality=85)
            tmp.replace(out)
    return FileResponse(out, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})
