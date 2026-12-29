"""HTTP routes for the domain-agnostic retrieval pipeline (mounted at /api/retrieval)."""

from __future__ import annotations

import io
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, Thread

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from . import curation as C
from . import docqa as D
from . import documents as DOCS
from . import entities as E
from .examples import examples as make_examples
from .extract import colour_table, sha256_file
from .pipeline import CLUSTER_NAMES_VERSION, IMAGE_SUFFIXES, ingest_folder, learn, name_clusters
from .query import Searcher, parse
from .store import Store
from .vlm import label_assets, labels_for, similar_by_labels

router = APIRouter(prefix="/api/retrieval", tags=["retrieval"])
MAX_ASK_BYTES = 25 * 1024 * 1024
ROOT = Path(os.getenv("XYLITH_DATA_DIR", "./data")).resolve() / "retrieval"
# Folders the server may browse and index: by default the data directory and the home folder of the user
# running the server (a local, single-user setup). On a shared server set RETRIEVAL_ALLOWED_ROOTS to the
# archive mount points only (os.pathsep-separated, e.g. /mnt/archive:/srv/images).
_DEFAULT_ROOTS = os.pathsep.join([str(ROOT.parent), str(Path.home())])
ALLOWED = [Path(p).expanduser().resolve() for p in os.getenv("RETRIEVAL_ALLOWED_ROOTS", _DEFAULT_ROOTS).split(os.pathsep) if p]
# Extra folders whose */index.sqlite are listed as collections (e.g. the benchmark sets).
EXTRA = [Path(p).resolve() for p in os.getenv("RETRIEVAL_EXTRA_DIRS", str(ROOT.parent / "bench")).split(os.pathsep) if p]
THUMBS = ROOT / "thumbs"
_stores: dict[str, Store] = {}
_jobs: dict[str, dict] = {}
_lock = Lock()
_run_lock = Lock()  # one analysis at a time: each job already uses half the CPU cores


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
    # Folder to analyse. Leave empty to re-check every folder this collection was built from.
    folder: str | None = None
    ocr_mode: str = Field("always", pattern="^(auto|always|never)$")
    learn_after: bool = True
    # Name each image's object and colour with the vision model (Mirage by default: about 2 s an image on a CPU).
    # Already-labelled images are skipped, so a stopped run continues next time. Off with RETRIEVAL_VLM=0.
    vlm_labels: bool = Field(default_factory=lambda: os.getenv("RETRIEVAL_VLM", "1") != "0")
    # "images": object and colour naming (Image search). "documents": the Documents tab reads each image's
    # text and picks out the fields (Aadhaar ...), with no object or colour naming and no grouping.
    mode: str = Field("images", pattern="^(images|documents|mirage)$")  # mirage: documents, read by Mirage alone


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(20, ge=1, le=200)
    offset: int = Field(0, ge=0, le=1_000_000)  # 'Show more': the next page of the same search
    entities: list[int] = Field(default_factory=list, max_length=100)  # sidebar filters


class BrowseRequest(BaseModel):
    entities: list[int] = Field(default_factory=list, max_length=100)
    limit: int = Field(60, ge=1, le=500)
    offset: int = Field(0, ge=0)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _allowed(folder: Path) -> bool:
    return any(folder == a or a in folder.parents for a in ALLOWED)


def _folder(path: str) -> Path:
    folder = Path(path).expanduser().resolve()
    if not _allowed(folder):
        raise HTTPException(403, "This folder is outside the folders the server may read. "
                                 "Add it to RETRIEVAL_ALLOWED_ROOTS in backend/.env and restart the backend.")
    if not folder.is_dir():
        raise HTTPException(404, "Folder not found on the server.")
    return folder


def _job(name: str, store: Store | None = None) -> dict | None:
    """The live job for a collection, or the last finished one (kept in the collection across restarts)."""
    job = _jobs.get(name)
    if job is None and store is not None:
        job = store.setting("last_job")
    return {k: v for k, v in dict(job).items() if k != "cancel"} if job else None  # dict(): atomic copy


@router.get("/collections")
def collections():
    out = []
    for name in _paths():
        s = _store(name)
        out.append({"name": name, "assets": s.count(), "learn": s.setting("learn_summary"),
                    "sources": s.setting("sources", {}), "job": _job(name, s), "read": _read_by(s)})
    return out


def _read_by(store) -> dict[str, int]:
    """How many images each Documents tab has read in the collection: full = Mirage + PaddleOCR (the
    Documents tab), mirage = Mirage alone (the Mirage-only tab)."""
    out = {}
    for reader, table in DOCS.TABLES.items():
        has = store.db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone()
        out[reader] = store.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] if has else 0
    return out


# ----------------------------------------------------------------- folders on the server
@router.get("/folders")
def folders(path: str | None = None):
    """Browse folders the server may index: sub-folders plus the number of images directly inside."""
    if not path:
        return {"path": None, "parent": None, "roots": [str(r) for r in ALLOWED],
                "dirs": [{"name": str(r), "path": str(r)} for r in ALLOWED if r.is_dir()], "images_here": 0}
    folder = _folder(path)
    dirs, images = [], 0
    try:
        entries = sorted(os.scandir(folder), key=lambda e: e.name.lower())
    except PermissionError:
        raise HTTPException(403, "The server has no permission to read this folder.")
    for e in entries:
        try:
            if e.is_dir():
                if not e.name.startswith("."):
                    dirs.append({"name": e.name, "path": str(folder / e.name)})
            elif Path(e.name).suffix.lower() in IMAGE_SUFFIXES:
                images += 1
        except OSError:
            continue
    parent = folder.parent if folder.parent != folder and _allowed(folder.parent) else None
    return {"path": str(folder), "parent": str(parent) if parent else None, "roots": [str(r) for r in ALLOWED],
            "dirs": dirs[:3000], "more_dirs": max(0, len(dirs) - 3000), "images_here": images}


@router.get("/folders/scan")
def scan(path: str, collection: str | None = None, budget_s: float = 6.0):
    """Count every image under a folder (sub-folders included) before analysing it."""
    folder = _folder(path)
    t0, images, size, folders_with_images, by_type, truncated = time.time(), 0, 0, 0, {}, False
    for root, dnames, fnames in os.walk(folder):
        here = 0
        for f in fnames:
            ext = os.path.splitext(f)[1].lower()
            if ext in IMAGE_SUFFIXES:
                here += 1
                by_type[ext] = by_type.get(ext, 0) + 1
                try:
                    size += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        images += here
        folders_with_images += bool(here)
        if time.time() - t0 > budget_s:
            truncated = True
            break
    already = 0
    if collection and collection in _paths():
        prefix = str(folder).rstrip(os.sep) + os.sep
        already = _store(collection).db.execute(
            "SELECT count(*) FROM assets WHERE substr(path, 1, ?) = ?", (len(prefix), prefix)).fetchone()[0]
    return {"path": str(folder), "images": images, "bytes": size, "folders_with_images": folders_with_images,
            "by_type": dict(sorted(by_type.items(), key=lambda kv: -kv[1])), "truncated": truncated,
            "already_indexed": already, "seconds": round(time.time() - t0, 2)}


# ----------------------------------------------------------------- analysis jobs
@router.post("/collections/{name}/index")
def index(name: str, body: IndexRequest):
    if _jobs.get(name, {}).get("status") in ("queued", "scanning", "analysing", "labelling", "reading", "learning"):
        raise HTTPException(409, "This collection is already being analysed.")
    if body.folder:
        targets = [_folder(body.folder)]
        store = _store(name, create=True)
    else:
        store = _store(name)
        targets = [_folder(f) for f in store.setting("sources", {})]
        if not targets:
            raise HTTPException(400, "This collection has no remembered folder yet: choose a folder to analyse.")
    job = {"collection": name, "status": "queued", "folders": [str(t) for t in targets], "folder": str(targets[0]),
           "ocr_mode": body.ocr_mode, "mode": body.mode, "queued_at": _now(), "progress": None}
    documents_only = body.mode in ("documents", "mirage")
    _jobs[name] = job

    def run():
        with _run_lock:
            job["started_at"] = _now()
            total = {"total": 0, "skipped_unchanged": 0, "indexed": 0, "failed_count": 0, "ocr_run": 0, "elapsed": 0.0}
            failed: list[dict] = []
            try:
                for i, folder in enumerate(targets):
                    if job.get("cancel"):
                        break
                    job.update(status="scanning", folder=str(folder), folder_index=i)
                    base = dict(total)

                    def on_progress(p, base=base):
                        job.update(status="analysing", progress={
                            "done": p["done"], "todo": p["todo"], "elapsed": round(p["elapsed"], 1),
                            "indexed": base["indexed"] + p["indexed"], "failed_count": base["failed_count"] + len(p["failed"]),
                            "skipped_unchanged": base["skipped_unchanged"] + p["skipped_unchanged"],
                            "total": base["total"] + p["total"]})

                    stats = ingest_folder(store, folder, ocr_mode="never" if documents_only else body.ocr_mode,
                                          progress=on_progress,
                                          should_stop=lambda: bool(job.get("cancel")))
                    failed += stats["failed"]
                    for k in ("total", "skipped_unchanged", "indexed", "ocr_run"):
                        total[k] += stats[k]
                    total["failed_count"] = len(failed)
                    total["elapsed"] += stats["elapsed"]
                    sources = store.setting("sources", {})
                    sources[str(folder)] = {"last_run": _now(), "images": stats["total"], "indexed": stats["indexed"],
                                            "failed": len(stats["failed"]), "complete": not stats.get("stopped")}
                    store.set_setting("sources", sources)
                job.update(stats=total, failed=failed[:500])
                if documents_only:
                    if store.count() and not job.get("cancel"):
                        job.update(status="reading", progress=None)
                        read = DOCS.read_documents(store, progress=lambda p: job.update(progress=p),
                                                   should_stop=lambda: bool(job.get("cancel")),
                                                   reader="mirage" if body.mode == "mirage" else "full")
                        job["documents"] = {k: v for k, v in read.items() if k != "failed"} | {
                            "failed_count": len(read["failed"])}
                        failed += read["failed"]
                        job.update(failed=failed[:500])
                    job.update(status="cancelled" if job.get("cancel") else "completed")
                    return
                if body.vlm_labels and store.count() and not job.get("cancel"):
                    job.update(status="labelling", progress=None)
                    vlm = label_assets(store, progress=lambda p: job.update(progress=p),
                                       should_stop=lambda: bool(job.get("cancel")))
                    job["vlm"] = {k: v for k, v in vlm.items() if k != "failed"} | {"failed_count": len(vlm["failed"])}
                    failed += vlm["failed"]
                    job.update(failed=failed[:500])
                never_learned = store.setting("learn_summary") is None
                labelled = (job.get("vlm") or {}).get("labelled", 0)  # new labels can name the groups
                if body.learn_after and store.count() and (total["indexed"] or labelled or never_learned):
                    job.update(status="learning")
                    job["learn"] = learn(store)
                job.update(status="cancelled" if job.get("cancel") else "completed")
            except Exception as exc:  # reported to the UI; files already stored stay stored
                job.update(status="failed", error=f"{type(exc).__name__}: {exc}", failed=failed[:500])
            finally:
                job["finished_at"] = _now()
                store.set_setting("last_job", _job(name))

    Thread(target=run, name=f"index-{name}", daemon=True).start()
    return _job(name)


UPLOADS = ROOT.parent / "uploads"  # inside the data folder, so the server may analyse it
MAX_UPLOAD_FILES = 200


@router.post("/collections/{name}/upload")
def upload(name: str, files: list[UploadFile] = File(...)):
    """Save uploaded document images into the collection's upload folder (data/uploads/<name>), to be analysed
    with POST /collections/{name}/index {"folder": <folder>}. A file already there with the same content is skipped;
    a different file with the same name is saved under a new name."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise HTTPException(400, "Collection names use letters, digits, '-' and '_' only.")
    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(400, f"Upload at most {MAX_UPLOAD_FILES} files at a time")
    folder = UPLOADS / name
    folder.mkdir(parents=True, exist_ok=True)
    saved, skipped, rejected = [], [], []
    for f in files:
        data = f.file.read(MAX_ASK_BYTES + 1)
        base = re.sub(r"[^\w.\- ()]+", "_", Path(f.filename or "document").name).strip(" .")[:120] or "document"
        stem, suffix = Path(base).stem, Path(base).suffix.lower()
        if len(data) > MAX_ASK_BYTES:
            rejected.append({"file": f.filename, "reason": "larger than 25 MB"}); continue
        if suffix not in IMAGE_SUFFIXES:
            rejected.append({"file": f.filename, "reason": f"not a supported image ({', '.join(sorted(IMAGE_SUFFIXES))})"}); continue
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
        except Exception:
            rejected.append({"file": f.filename, "reason": "not an image this server can read"}); continue
        target, n = folder / f"{stem}{suffix}", 1
        while target.exists():
            if target.read_bytes() == data:
                break
            n += 1
            target = folder / f"{stem}-{n}{suffix}"
        if target.exists():
            skipped.append(target.name); continue
        target.write_bytes(data)
        saved.append(target.name)
    return {"folder": str(folder), "saved": saved, "skipped": skipped, "rejected": rejected}


@router.post("/collections/{name}/index/cancel")
def cancel(name: str):
    job = _jobs.get(name)
    if not job or job["status"] not in ("queued", "scanning", "analysing", "labelling", "reading"):
        raise HTTPException(409, "Nothing to cancel for this collection.")
    job["cancel"] = True
    return _job(name)


@router.get("/collections/{name}/index")
def index_status(name: str):
    return _job(name, _store(name)) or {"status": "idle"}


@router.post("/collections/{name}/learn")
def relearn(name: str):
    return learn(_store(name))


@router.post("/collections/{name}/search")
def search(name: str, body: SearchRequest):
    store = _store(name)
    E.ensure(store)
    DOCS.index_soon(store)  # text read by the Documents tab is searchable as soon as it is read
    allowed = E.restrict(store, body.entities)
    out = Searcher(store).search(body.query, body.limit, restrict=allowed, offset=body.offset)
    for r in out["results"]:
        r["file_url"] = f"/api/retrieval/collections/{name}/assets/{r['id']}/file"
    out.pop("candidate_ids")
    # counts describe the results the person sees (with their grouped duplicates), not every loose candidate
    shown = [i for r in out["results"] for i in [r["id"], *r["duplicates"]]]
    out["facets"] = E.facets(store, shown, body.entities)
    return out


@router.post("/collections/{name}/browse")
def browse(name: str, body: BrowseRequest):
    """Images matching the sidebar filters (no query), newest first, with counts for further filtering."""
    store = _store(name)
    E.ensure(store)
    allowed = E.restrict(store, body.entities)
    if allowed is None:
        total = store.count()
        rows = store.db.execute("SELECT id FROM assets ORDER BY date DESC, id LIMIT ? OFFSET ?",
                                (body.limit, body.offset)).fetchall()
        ids = [r[0] for r in rows]
    else:
        ordered = [r[0] for r in store.db.execute("SELECT id FROM assets WHERE id IN (SELECT value FROM json_each(?)) "
                                                  "ORDER BY date DESC, id", (json.dumps(sorted(allowed)),))]
        total, ids = len(ordered), ordered[body.offset: body.offset + body.limit]
    sums = store.summaries(ids)
    return {"total": total, "facets": E.facets(store, None if allowed is None else sorted(allowed), body.entities),
            "results": [{"id": a, "filename": sums[a]["filename"], "path": sums[a]["relative_path"],
                         "date": sums[a]["date"], "duplicates": []} for a in ids]}


@router.get("/collections/{name}/entities")
def entity_list(name: str, type: str, q: str = "", limit: int = 200):
    store = _store(name)
    E.ensure(store)
    return E.entity_list(store, type, q, min(max(limit, 1), 1000))


@router.get("/collections/{name}/entities/{eid}")
def entity(name: str, eid: int):
    store = _store(name)
    E.ensure(store)
    page = E.entity_page(store, eid)
    if page is None:
        raise HTTPException(404, "Entity not found")
    return page


@router.post("/collections/{name}/entities/rebuild")
def rebuild_entities(name: str):
    return E.build(_store(name))


# ----------------------------------------------------------------- curation (people's corrections, audited)
class Who(BaseModel):
    actor: str | None = Field(None, max_length=80)  # the name the person typed; shown in the history


class FactsRequest(Who):
    asset_ids: list[int] = Field(min_length=1, max_length=C.MAX_ASSETS)
    entity_id: int | None = None   # confirm / reject an existing fact
    type: str | None = Field(None, max_length=40)    # or add a new one
    label: str | None = Field(None, max_length=200)


class RenameRequest(Who):
    label: str = Field(min_length=1, max_length=200)


class MergeRequest(Who):
    into: int


class KindRequest(Who):
    label: str | None = Field(None, max_length=80)  # '' clears a name
    hidden: bool | None = None


class ColumnsRequest(Who):
    facet_columns: list[str] = Field(default_factory=list, max_length=200)


class CatalogueRequest(Who):
    filename: str = Field("catalogue.csv", max_length=200)
    text: str = Field(min_length=1, max_length=50_000_000)
    key: str | None = None
    facet_columns: list[str] = Field(default_factory=list)


from contextlib import contextmanager


@contextmanager
def _exclusive():
    if not _run_lock.acquire(blocking=False):
        raise HTTPException(409, "An analysis is running. Try again when it has finished.")
    try:
        yield
    finally:
        _run_lock.release()


def _curate(fn, *args):
    try:
        return fn(*args)
    except C.CurationError as exc:
        raise HTTPException(400, str(exc))


@router.get("/collections/{name}/types")
def entity_types(name: str):
    store = _store(name)
    E.ensure(store)
    return E.types(store)


@router.post("/collections/{name}/facts/add")
def facts_add(name: str, body: FactsRequest):
    if not body.type or not body.label:
        raise HTTPException(400, "Choose a kind of fact and type its value.")
    return _curate(C.add_fact, _store(name), body.asset_ids, body.type, body.label, body.actor)


@router.post("/collections/{name}/facts/confirm")
def facts_confirm(name: str, body: FactsRequest):
    if body.entity_id is None:
        raise HTTPException(400, "Which fact should be confirmed?")
    return _curate(C.confirm, _store(name), body.asset_ids, body.entity_id, body.actor)


@router.post("/collections/{name}/facts/reject")
def facts_reject(name: str, body: FactsRequest):
    if body.entity_id is None:
        raise HTTPException(400, "Which fact should be removed?")
    return _curate(C.reject, _store(name), body.asset_ids, body.entity_id, body.actor)


@router.post("/collections/{name}/facts/common")
def facts_common(name: str, body: FactsRequest):
    store = _store(name)
    E.ensure(store)
    return _curate(C.common_facts, store, body.asset_ids)


@router.post("/collections/{name}/entities/{eid}/rename")
def entity_rename(name: str, eid: int, body: RenameRequest):
    return _curate(C.rename, _store(name), eid, body.label, body.actor)


@router.post("/collections/{name}/entities/{eid}/merge")
def entity_merge(name: str, eid: int, body: MergeRequest):
    return _curate(C.merge, _store(name), eid, body.into, body.actor)


@router.post("/collections/{name}/entities/{eid}/hide")
def entity_hide(name: str, eid: int, body: Who):
    return _curate(C.hide, _store(name), eid, body.actor)


@router.post("/collections/{name}/entities/{eid}/unhide")
def entity_unhide(name: str, eid: int, body: Who):
    return _curate(C.unhide, _store(name), eid, body.actor)


@router.get("/collections/{name}/hidden")
def hidden_entities(name: str):
    return C.hidden_list(_store(name))


@router.post("/collections/{name}/types/{typ}")
def kind_update(name: str, typ: str, body: KindRequest):
    return _curate(C.update_kind, _store(name), typ, body.actor, body.label, body.hidden)


@router.get("/collections/{name}/export.csv")
def export_facts(name: str, people: bool = False):
    text = C.export_csv(_store(name), people)
    fname = f"{re.sub(r'[^A-Za-z0-9_-]+', '-', name)}-{'changes' if people else 'facts'}.csv"
    return Response(text, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@router.get("/collections/{name}/review-images")
def review_by_image(name: str, offset: int = 0, limit: int = 40):
    return C.review_images(_store(name), max(offset, 0), min(max(limit, 1), 200))


@router.get("/collections/{name}/review")
def review(name: str):
    return C.review_groups(_store(name))


@router.get("/collections/{name}/review/{eid}")
def review_entity(name: str, eid: int, limit: int = 120):
    return _curate(C.review_items, _store(name), eid, min(max(limit, 1), 500))


@router.get("/collections/{name}/history")
def audit_history(name: str, limit: int = 200, offset: int = 0):
    return C.history(_store(name), min(max(limit, 1), 1000), max(offset, 0))


@router.post("/collections/{name}/history/{audit_id}/undo")
def audit_undo(name: str, audit_id: int, body: Who):
    return _curate(C.undo, _store(name), audit_id, body.actor)


@router.get("/collections/{name}/catalogues")
def catalogue_list(name: str):
    return C.catalogues(_store(name))


@router.post("/collections/{name}/catalogues/preview")
def catalogue_preview(name: str, body: CatalogueRequest):
    return _curate(C.preview_catalogue, _store(name), body.filename, body.text)


@router.post("/collections/{name}/catalogues")
def catalogue_import(name: str, body: CatalogueRequest):
    if not body.key:
        raise HTTPException(400, "Choose which column holds the number that appears on the images.")
    with _exclusive():  # a rebuild; never alongside an analysis
        return _curate(C.import_catalogue, _store(name), body.filename, body.text, body.key, body.facet_columns,
                       body.actor)


@router.get("/collections/{name}/catalogues/{cid}/unmatched")
def catalogue_unmatched(name: str, cid: int, limit: int = 200):
    return C.unmatched_rows(_store(name), cid, min(max(limit, 1), 2000))


@router.post("/collections/{name}/catalogues/{cid}/columns")
def catalogue_columns(name: str, cid: int, body: ColumnsRequest):
    with _exclusive():
        return _curate(C.set_catalogue_columns, _store(name), cid, body.facet_columns, body.actor)


@router.post("/collections/{name}/catalogues/{cid}/remove")
def catalogue_remove(name: str, cid: int, body: Who):
    with _exclusive():
        return _curate(C.remove_catalogue, _store(name), cid, body.actor)


@router.get("/parse")
def parse_only(q: str):
    return parse(q)


@router.post("/ask")
def ask_document(question: str = Form(""), files: list[UploadFile] = File(default=[]),
                 collection: str = Form(""), asset_id: int = Form(0), show_full_numbers: bool = Form(False),
                 lines: str = Form("")):
    """Answer a question about an ID card or document from the text Mirage reads on it.
    Uploaded images are read in memory and never saved; up to 4 images (front and back).
    `lines` (the lines an earlier answer returned) answers a follow-up without reading again."""
    if lines:
        try:
            read = json.loads(lines)
            assert isinstance(read, list)
        except (ValueError, AssertionError):
            raise HTTPException(400, "lines must be the list an earlier answer returned")
        return D.ask([], question.strip(), show_full_numbers, lines=read)
    images = []
    if collection and asset_id:
        rec = _store(collection).record(asset_id)
        if rec is None:
            raise HTTPException(404, "Asset not found")
        images.append(Image.open(rec["raw"]["file"]["path"]))
    if len(files) > 4:
        raise HTTPException(400, "Upload at most 4 images (for example the front and back of a card)")
    for f in files:
        data = f.file.read(MAX_ASK_BYTES + 1)
        if len(data) > MAX_ASK_BYTES:
            raise HTTPException(400, f"{f.filename} is larger than 25 MB")
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception:
            raise HTTPException(400, f"{f.filename} is not an image this server can read (JPEG, PNG, WebP, TIFF, BMP)")
        images.append(ImageOps.exif_transpose(im))  # phone photos: honour the rotation flag
    if not images:
        raise HTTPException(400, "Add an image of the card or document")
    try:
        return D.ask(images, question.strip(), show_full_numbers)
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@router.get("/collections/{name}/assets/{aid}")
def asset(name: str, aid: int):
    store = _store(name)
    rec = store.record(aid)
    if rec is None:
        raise HTTPException(404, "Asset not found")
    tags = store.db.execute("SELECT term, conf, source FROM tags WHERE asset_id=? ORDER BY conf DESC", (aid,)).fetchall()
    cl = store.db.execute("SELECT c.cluster, n.terms FROM clusters c JOIN cluster_names n USING(cluster) "
                          "WHERE c.asset_id=?", (aid,)).fetchone()
    E.ensure(store)
    return {"id": aid, "record": rec, "learned_tags": [{"term": t, "conf": c, "source": s} for t, c, s in tags],
            "cluster": {"id": cl[0], "terms": cl[1]} if cl else None, "entities": E.asset_entities(store, aid),
            "vlm_labels": labels_for(store, aid), "document": _document(store, aid), "doc_text": _doc_text(store, aid)}


def _doc_text(store, aid):
    """The lines the Documents tab read (with their boxes) and Mirage's description, for the detail view."""
    try:
        row = None
        for table in DOCS.TABLES.values():  # Mirage + PaddleOCR's reading first, else Mirage alone's
            if store.db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
                row = store.db.execute(f"SELECT text FROM {table} WHERE asset_id=?", (aid,)).fetchone()
                if row:
                    break
        if not row:
            return None
        lines = [{"text": t.get("text") or "", "bbox": t.get("bbox"), "score": t.get("score") or 0,
                  "read_by": t.get("read_by") or "mirage"} for t in json.loads(row[0] or "[]") if (t.get("text") or "").strip()]
        return {"lines": lines, **(DOCS.caption(store, aid) or {})}
    except Exception:  # the detail view still opens
        return None


def _document(store, aid):
    try:
        DOCS.index_assets(store, [aid]) if not store.db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='doc_info'").fetchone() or not store.db.execute(
            "SELECT 1 FROM doc_info WHERE asset_id=? AND version=?", (aid, DOCS.VERSION)).fetchone() else None
        return DOCS.for_asset(store, aid)
    except Exception:  # the detail view still opens
        return None


class AskCollection(BaseModel):
    question: str = ""
    show_full_numbers: bool = False
    limit: int = 20


@router.post("/collections/{name}/ask")
def ask_collection(name: str, body: AskCollection):
    """A question across the collection's documents: "Priya Nair's address", "documents of Anjali Mehta"."""
    return DOCS.ask_collection(_store(name), body.question.strip(), body.show_full_numbers, min(max(body.limit, 1), 100))


@router.get("/collections/{name}/documents")
def documents(name: str, q: str = "", limit: int = 50, offset: int = 0, show_full_numbers: bool = False,
              reader: str = Query("full", pattern="^(full|mirage)$")):
    """The collection's documents with everything read from each (name, address, people, dates ...);
    q keeps those naming a person, of a type, or containing the words. reader=mirage: the Mirage-only tab's."""
    return DOCS.list_documents(_store(name), q.strip()[:200], min(max(limit, 1), 200), max(offset, 0),
                               show_full_numbers, reader)


class AskOne(BaseModel):
    question: str = Field("", max_length=500)
    show_full_numbers: bool = False
    reader: str = Field("full", pattern="^(full|mirage)$")


@router.post("/collections/{name}/assets/{aid}/ask")
def ask_one(name: str, aid: int, body: AskOne):
    """A question about one document, answered from its own text."""
    store = _store(name)
    if store.record(aid) is None:
        raise HTTPException(404, "Asset not found")
    return DOCS.ask_document(store, aid, body.question.strip(), body.show_full_numbers, body.reader)


@router.get("/collections/{name}/people")
def people(name: str):
    """Everyone named in the collection's documents, with their roles and how many documents name them."""
    return [{"name": p["name"], "roles": p["roles"], "count": len(p["ids"]), "documents": sorted(set(p["documents"]))}
            for p in DOCS.people_index(_store(name))]


@router.get("/collections/{name}/assets/{aid}/similar")
def similar(name: str, aid: int, limit: int = 20):
    """More like this, from Mirage's labels only (same object, colour, detected things, relations)."""
    return similar_by_labels(_store(name), aid, min(max(limit, 1), 100))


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
    if store.setting("cluster_names_version") != CLUSTER_NAMES_VERSION and _run_lock.acquire(blocking=False):
        try:  # collections analysed before names skipped filler and glued words
            E.ensure(store)
            name_clusters(store)
        finally:
            _run_lock.release()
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
