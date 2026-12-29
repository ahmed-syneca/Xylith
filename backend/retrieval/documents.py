"""Documents in a collection: who is named in each one, and questions asked across all of them.

After an image's text has been read (Mirage, plus Tesseract when it is installed), the text is run
through docqa.fields(): document type (Aadhaar, PAN, rental agreement, affidavit ...), every person
named with their part in it (holder, tenant, deponent, witness ...), dates, amounts and addresses.
The type and the people are saved per image in `doc_info`, and the names are added as search tags,
so typing a person's name in Image search finds their documents.

ask_collection("what is Priya Nair's address") finds the person among the saved names (tolerant of
misread letters), takes every document that names them, and answers the rest of the question from
each document's own text. The text itself is not copied again: it is read from where it is stored.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import re
from difflib import SequenceMatcher
from typing import Any

from . import docqa as Q
from . import ner as N
from .store import Store
from .text import fold_ident, identifiers, word_tokens

VERSION = 17  # bump when docqa's rules change, so every image is checked again
SOURCE = "doc"
SCHEMA = """
CREATE TABLE IF NOT EXISTS doc_info(asset_id INTEGER PRIMARY KEY, document TEXT, people TEXT,
  text_from TEXT, text_hash TEXT, version INTEGER, id_key TEXT);
CREATE INDEX IF NOT EXISTS doc_info_document ON doc_info(document);
CREATE TABLE IF NOT EXISTS doc_text(asset_id INTEGER PRIMARY KEY, text TEXT, describe TEXT, version INTEGER,
  read_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS doc_text_mirage(asset_id INTEGER PRIMARY KEY, text TEXT, describe TEXT, version INTEGER,
  read_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""
# Two ways of reading a document, kept apart so they can be compared on the same images:
# "full" (the Documents tab): Mirage + PaddleOCR; "mirage" (the Mirage-only tab): Mirage alone.
TABLES = {"full": "doc_text", "mirage": "doc_text_mirage"}
TEXT_VERSION = 3  # bump when the way documents are read changes, so they are read again
ID_FIELDS = ("id_number", "pan_number", "vid")
ASIDE = {"documents", "document", "docs", "papers", "files", "records", "list", "all", "show", "find", "get",
         "details", "detail", "info", "information", "about", "everything", "s", "of"}


def ensure_schema(store: Store) -> None:
    with store.lock, store.db:
        store.db.executescript(SCHEMA)
        cols = {r[1] for r in store.db.execute("PRAGMA table_info(doc_info)")}
        if "id_key" not in cols:
            store.db.execute("ALTER TABLE doc_info ADD COLUMN id_key TEXT")
        store.db.execute("CREATE INDEX IF NOT EXISTS doc_info_id ON doc_info(id_key)")


def id_key(f_full: dict) -> str | None:
    """A fingerprint of the card's number (the number itself is not stored here): the front and back
    of one Aadhaar card, read as two images, share it and are linked as one person's card."""
    for k in ID_FIELDS:
        v = re.sub(r"\s", "", str(f_full.get(k) or "")).upper()
        whole = Q.PAN_RE.fullmatch(v) if k == "pan_number" else v.isdigit()  # a printed 'XXXX XXXX 1234' is not
        if v and whole:
            return hashlib.sha256(f"{k}:{v}".encode()).hexdigest()[:24]
    return None


def _has(store: Store, table: str) -> bool:
    return bool(store.db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone())


def read_documents(store: Store, progress=None, should_stop=None, reader: str = "full") -> dict[str, Any]:
    """The Documents tab's job: read the text of every image not read yet, and nothing else (no
    object or colour naming). Each image: Mirage looks at it (its description, and a sideways photo
    is turned upright), PaddleOCR finds and reads every piece of text on it (lineocr.read_page),
    Mirage's reading fills in what PaddleOCR missed, then the fields are picked out (index_pending).
    Without PaddleOCR's detector, Mirage's lines are read close up and again line by line instead.
    reader="mirage" (the Mirage-only tab): Mirage alone reads, its parts close up; no PaddleOCR."""
    import time
    from PIL import Image, ImageOps
    from services.vision_labeler import get_labeler
    from .lineocr import available, full_speed, merge, page_available, read_page, reread

    ensure_schema(store)
    table = TABLES[reader]
    todo = store.db.execute(
        f"SELECT a.id, a.path FROM assets a LEFT JOIN {table} t ON t.asset_id = a.id "
        "WHERE t.asset_id IS NULL OR t.version < ? ORDER BY a.id", (TEXT_VERSION,)).fetchall()
    stats: dict[str, Any] = {"todo": len(todo), "done": 0, "read": 0, "failed": [], "elapsed": 0.0}
    t0 = time.time()

    first: list[float] = []  # when the first image was done: models load before it, so it is slow

    def report():
        now = time.time()
        stats["elapsed"] = round(now - t0, 1)
        if stats["done"] and not first:
            first.append(now)
        if progress:
            p = {"done": stats["done"], "todo": stats["todo"], "read": stats["read"],
                 "failed_count": len(stats["failed"]), "elapsed": stats["elapsed"]}
            if stats["done"] >= 3:  # the pace since then, for an honest "time left"
                p["steady"] = {"done": stats["done"] - 1, "elapsed": round(now - first[0], 1)}
            progress(p)

    if todo:
        full_speed()  # not on the slow cores while you work in another window
        labeler = get_labeler()
        if getattr(labeler, "tag", "") != "mirage":
            raise RuntimeError("Reading documents needs Mirage as the vision model")
        try:
            describe = labeler._load().describe
        except ModuleNotFoundError as exc:  # the server was started with a Python that lacks Mirage
            import sys
            raise RuntimeError(f"Mirage is not installed in the Python running the backend ({sys.executable}). "
                               "Stop the backend and start it with backend\\start.ps1 (it uses the project's .venv)") from exc
        use_paddle = reader == "full" and available()
        whole_page = reader == "full" and page_available()
        report()

        def second_read(aid, path, image, scene, lines, used, page_mode):
            """PaddleOCR's reading; runs while Mirage looks at the next image. A full page: PaddleOCR
            finds and reads every piece of text. A card: each line Mirage found is read again (the
            reading the card rules were tuned on), then any text Mirage missed altogether is added."""
            changed = 0
            page = read_page(image) if page_mode else None
            if page:
                lines = merge(page, lines)
                changed = sum(1 for t in lines if t.get("read_by") == "paddleocr")
            else:
                if len(lines) >= 3 and use_paddle:
                    lines, changed = reread(image, lines)
                if whole_page:
                    missed = [p for p in read_page(image, skip=lines) or []
                              if p["score"] >= 0.6 and len(re.sub(r"[^A-Za-z0-9]", "", p["text"])) >= 3]
                    lines = lines + [{**p, "added": "missed by Mirage"} for p in missed]
                    changed += len(missed)
            lines = [{**t, "bbox": [round(float(v), 1) for v in t["bbox"]], "score": round(float(t["score"]), 3)}
                     for t in lines]
            slim = {**scene, "objects": [{k: v for k, v in o.items() if k != "mask"}
                                         for o in scene.get("objects") or []],
                    "close_read": used, "line_ocr": changed}
            return aid, path, lines, slim

        def save(future):
            try:
                aid, path, lines, slim = future.result()
                with store.lock, store.db:  # one short write: the page's reads never wait on this
                    store.db.execute(f"INSERT OR REPLACE INTO {table}(asset_id, text, describe, version) "
                                     "VALUES(?,?,?,?)", (aid, json.dumps(lines), json.dumps(slim), TEXT_VERSION))
                    store.db.execute("DELETE FROM doc_info WHERE asset_id=?", (aid,))
                stats["read"] += 1
            except Exception as exc:  # reported; the image is tried again next run
                stats["failed"].append({"path": future.path, "error": f"{type(exc).__name__}: {exc}"})
            stats["done"] += 1
            report()

        from concurrent.futures import ThreadPoolExecutor
        waiting = None
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="doc-ocr") as pool:
            for aid, path in todo:
                if should_stop and should_stop():
                    stats["stopped"] = True
                    break
                try:
                    with Image.open(path) as im:
                        image = ImageOps.exif_transpose(im).convert("RGB")
                    image, scene, turned = Q.upright(describe, image, describe(image))
                    scene = {**scene, "turned": turned}
                    lines = Q.text_items(scene)
                    used = 0
                    W, H = image.size  # a full page: many real words, or a tall page scanned or photographed
                    page_mode = whole_page and (Q._real_words(lines) >= 40 or (H >= 1.2 * W and max(W, H) >= 1000))
                    if not page_mode and len(lines) < 25:  # a card or form on a page: read its parts close up; a full page gains nothing
                        closer, used = Q.close_read(describe, image, scene)
                        if closer is not None:
                            lines = closer
                except Exception as exc:  # reported; the image is tried again next run
                    stats["failed"].append({"path": path, "error": f"{type(exc).__name__}: {exc}"})
                    stats["done"] += 1
                    report()
                    continue
                if waiting is not None:
                    save(waiting)
                waiting = pool.submit(second_read, aid, path, image, scene, lines, used, page_mode)
                waiting.path = path
            if waiting is not None:
                save(waiting)
    stats["documents"] = index_pending(store)
    report()
    return stats


def tables_for(store: Store, aid: int, reader: str = "full") -> list[dict]:
    """Tables on the document ([{columns, rows}]), rebuilt from where each piece of text sits (layout.py)."""
    return _page(store, aid, reader)[1]


def _page(store: Store, aid: int, reader: str = "full", tables_only: bool = True) -> tuple[list[dict], list[dict]]:
    """(the stored pieces of text, the tables made of them). Without tables_only, the pieces are the
    running text: each table's cells are taken out and each of its rows put back as one line where the
    table is, so a parts list printed beside numbered notes does not run into them."""
    table = TABLES[reader]
    if not _has(store, table):
        return [], []
    row = store.db.execute(f"SELECT text FROM {table} WHERE asset_id=?", (aid,)).fetchone()
    if not row or not row[0]:
        return [], []
    key = hashlib.sha1(row[0].encode()).digest()
    if key not in _PAGES:  # the list asks for the same page's tables and text several times
        if len(_PAGES) > 500:
            _PAGES.clear()
        _PAGES[key] = _page_of(json.loads(row[0]))
    got, text, found = _PAGES[key]
    return (got if tables_only else text), found


_PAGES: dict[bytes, tuple[list[dict], list[dict], list[dict]]] = {}


def _page_of(stored: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """(the pieces, the running text's pieces, the tables)."""
    from .layout import _dedupe, tables
    got = [t for t in stored if (t.get("text") or "").strip() and t.get("bbox") and len(t["bbox"]) == 4]
    pieces = _dedupe(got)  # the page was looked at twice: a piece repeating another in place
    cells: list[list[dict]] = []
    found = tables(pieces, cells)
    if not found:
        return got, pieces, found
    inside = {id(c) for group in cells for c in group}
    out = [p for p in pieces if id(p) not in inside]
    for n, (t, group) in enumerate(zip(found, cells)):
        box = [min(c["bbox"][0] for c in group), min(c["bbox"][1] for c in group),
               max(c["bbox"][2] for c in group), max(c["bbox"][3] for c in group)]
        for k, r in enumerate([t["columns"]] + t["rows"]):  # one line a row, cells split by " | "
            out.append({"text": " | ".join(c if c else "-" for c in r), "bbox": box, "score": 1.0,
                        "table_row": (n, k)})
    return got, out, found


def lines_for(store: Store, aid: int, reader: str = "full") -> tuple[list[dict], str]:
    """The image's text as lines in reading order, and which reader it came from: the Documents
    tab's careful reading (doc_text) when there is one, else the Mirage-only tab's, else what image
    labelling read (vlm_labels), else Tesseract's page text. reader="mirage": the Mirage-only tab's
    reading and nothing else."""
    for table in (["doc_text_mirage"] if reader == "mirage" else ["doc_text", "doc_text_mirage"]):
        if not _has(store, table):
            continue
        row = store.db.execute(f"SELECT text FROM {table} WHERE asset_id=?", (aid,)).fetchone()
        if row and row[0]:
            got = json.loads(row[0])
            items = _page(store, aid, "mirage" if table == "doc_text_mirage" else "full", tables_only=False)[0]
            lines = [{"text": ln["text"]} for ln in Q.reading_order(items)]
            if lines:
                return lines, "mirage + paddleocr" if any(t.get("read_by") == "paddleocr" for t in got) else "mirage"
    if reader == "mirage":
        return [], "none"
    mirage: list[dict] = []
    reread = False
    if _has(store, "vlm_labels"):
        row = store.db.execute("SELECT text FROM vlm_labels WHERE asset_id=?", (aid,)).fetchone()
        if row and row[0]:
            items = [{"text": t.get("text") or "", "bbox": t.get("bbox") or [0, 0, 0, 0], "score": t.get("score") or 0}
                     for t in json.loads(row[0]) if (t.get("text") or "").strip()]
            mirage = [{"text": ln["text"]} for ln in Q.reading_order(items)]
            reread = any(t.get("read_by") == "paddleocr" for t in json.loads(row[0]))
    rec = store.record(aid) or {}
    ocr = (((rec.get("derived") or {}).get("ocr") or {}).get("text") or "")
    tess = [{"text": " ".join(t.split())} for t in ocr.splitlines() if t.strip()]
    words = lambda ls: sum(len(ln["text"].split()) for ln in ls)
    if tess and words(tess) >= 1.5 * words(mirage):
        return tess, "tesseract"
    return mirage, ("mirage + paddleocr" if reread else "mirage") if mirage else "none"


def _looks_like_document(f: dict, lines: list[dict]) -> bool:
    words = sum(len(ln["text"].split()) for ln in lines)
    # a recognised type, a person named, or simply a page of text (forms, letters, scans): all are documents
    return f["document"] != "Document" or (bool(f.get("people")) and words >= 10) or words >= 25


def caption(store: Store, aid: int) -> dict | None:
    """What Mirage said about the picture when the Documents tab read it: its one-line description
    ("white document with blue bar, black text blocks, barcode"), the scene and the regions it saw."""
    row = next((r for t in TABLES.values() if _has(store, t)
                and (r := store.db.execute(f"SELECT describe FROM {t} WHERE asset_id=?", (aid,)).fetchone()) and r[0]), None)
    if not row:
        return None
    from .vlm import reasoning_parts
    d = json.loads(row[0])
    scene = d.get("scene") if isinstance(d.get("scene"), dict) else {}
    return {"caption": reasoning_parts(d.get("reasoning"))[0],
            "scene": {k: v for k, v in scene.items() if isinstance(v, str)},
            "regions": [r.get("name") for r in d.get("regions") or [] if isinstance(r, dict) and r.get("name")]}


def _index_words(store: Store, aid: int, lines: list[dict], f: dict) -> None:
    """Every word read from the image, the details pulled out of it ("patient name Vikram Reddy") and
    Mirage's description of it go into the search index's text columns, so searching for any word
    printed on a document, or in its description, finds it. Called inside index_assets' transaction."""
    rec = store.record(aid) or {}
    parts = [(((rec.get("derived") or {}).get("ocr") or {}).get("text") or "")]
    parts += [ln["text"] for ln in lines]
    for k, v in f.items():
        if isinstance(v, (str, int, float)) and not isinstance(v, bool) and str(v).strip():
            parts.append(f"{k.replace('_', ' ')} {v}")
    about = caption(store, aid) or {}
    parts += [about.get("caption") or "", " ".join((about.get("scene") or {}).values()), " ".join(about.get("regions") or [])]
    text = "\n".join(p for p in parts if p and p.strip())
    ids = identifiers(text)
    store.db.execute("UPDATE fts SET ocr=?, ident_ocr=? WHERE rowid=?",
                     (" ".join(word_tokens(text)), " ".join(ids + [fold_ident(x) for x in ids]), aid))
    store.db.execute("UPDATE tri SET raw_ocr=? WHERE rowid=?", (text, aid))


def index_assets(store: Store, ids: list[int]) -> int:
    """Check each image's text for a document; save its type and people and tag it with the names.
    Returns how many are documents."""
    ensure_schema(store)
    found, changed = 0, []
    for aid in ids:
        lines, src = lines_for(store, aid)
        digest = hashlib.sha1("\n".join(ln["text"] for ln in lines).encode()).hexdigest()
        f = Q.fields(lines, True, tables_for(store, aid), N.cached(store, aid, "full", lines)) if lines \
            else {"document": "Document", "people": []}
        is_doc = bool(lines) and _looks_like_document(f, lines)
        people = [{"name": p["name"], "role": p.get("role")} for p in f.get("people") or []]
        with store.lock, store.db:
            store.db.execute("INSERT OR REPLACE INTO doc_info(asset_id, document, people, text_from, text_hash, "
                             "version, id_key) VALUES(?,?,?,?,?,?,?)",
                             (aid, f["document"] if is_doc else None, json.dumps(people) if is_doc else None,
                              src, digest, VERSION, id_key(f) if is_doc else None))
            store.db.execute("DELETE FROM tags WHERE asset_id=? AND source=?", (aid, SOURCE))
            if lines:
                _index_words(store, aid, lines, f if is_doc else {})
            if is_doc:
                terms = {f["document"].lower(): 1.0}
                for p in people:
                    terms[p["name"].lower()] = 1.0 if p.get("role") not in Q.MINOR_ROLES else 0.6
                store.db.executemany("INSERT OR REPLACE INTO tags VALUES(?,?,?,?)",
                                     [(aid, t, c, SOURCE) for t, c in terms.items()])
        changed.append(aid)
        found += is_doc
    store.refresh_tag_text(changed)
    return found


def index_pending(store: Store) -> int:
    """Index images not checked yet (or checked by older rules). Cheap when nothing is new."""
    ensure_schema(store)
    ids = [r[0] for r in store.db.execute(
        "SELECT a.id FROM assets a LEFT JOIN doc_info d ON d.asset_id = a.id "
        "WHERE d.asset_id IS NULL OR d.version < ? ORDER BY a.id", (VERSION,))]
    if not ids:
        return 0
    # images with no text read at all (most photos) are marked checked without opening their records
    texty = {r[0] for r in store.db.execute("SELECT rowid FROM fts WHERE ocr != ''")}
    if _has(store, "vlm_labels"):
        texty |= {r[0] for r in store.db.execute(
            "SELECT asset_id FROM vlm_labels WHERE text IS NOT NULL AND text NOT IN ('', '[]')")}
    for table in TABLES.values():
        texty |= {r[0] for r in store.db.execute(
            f"SELECT asset_id FROM {table} WHERE text IS NOT NULL AND text NOT IN ('', '[]')")}
    blank = [aid for aid in ids if aid not in texty]
    with store.lock, store.db:
        store.db.executemany("INSERT OR REPLACE INTO doc_info(asset_id, document, people, text_from, text_hash, "
                             "version, id_key) VALUES(?, NULL, NULL, 'none', '', ?, NULL)",
                             [(aid, VERSION) for aid in blank])
        store.db.executemany("DELETE FROM tags WHERE asset_id=? AND source=?", [(aid, SOURCE) for aid in blank])
    return index_assets(store, [aid for aid in ids if aid in texty])


def index_soon(store: Store) -> None:
    """index_pending for a page being shown: if a running analysis is writing just then, the page
    shows what is already indexed instead of failing; the analysis indexes the rest when it ends."""
    try:
        index_pending(store)
    except sqlite3.OperationalError:
        pass


def for_asset(store: Store, aid: int, show_full_numbers: bool = False) -> dict | None:
    """What the detail view shows: document type, people with roles, and every field read."""
    if not _has(store, "doc_info"):
        return None
    row = store.db.execute("SELECT document FROM doc_info WHERE asset_id=?", (aid,)).fetchone()
    if not row or not row[0]:
        return None
    lines, src = lines_for(store, aid)
    f = Q.fields(lines, show_full_numbers, tables_for(store, aid), N.cached(store, aid, "full", lines))
    keep = ("name", "relation", "date_of_birth", "age", "gender", "address", "pincode", "id_number", "vid",
            "pan_number", "phone")
    return {"document": row[0], "text_from": src,
            "people": [{"name": p["name"], "role": p.get("role"), "address": p.get("address")} for p in f["people"]],
            "fields": [{"label": Q.LABELS[k], "value": f[k]} for k in keep if f.get(k) not in (None, "")],
            "labels": f.get("labels") or {}, "dates": f.get("dates") or [], "amounts": f.get("amounts") or [],
            "tables": tables_for(store, aid)}


def people_index(store: Store) -> list[dict]:
    """Every person named in the collection's documents: name, roles, and the images naming them.
    Readings of one name that differ by a letter or two ('Priya Nai', 'Priya Nair') are one person."""
    index_soon(store)
    out: list[dict] = []
    for aid, doc, people in store.db.execute(
            "SELECT asset_id, document, people FROM doc_info WHERE document IS NOT NULL ORDER BY asset_id"):
        for p in json.loads(people or "[]"):
            key = _key(p["name"])
            same = next((o for o in out if _same(key, o["key"])), None)
            if same is None:
                same = {"name": p["name"], "key": key, "roles": [], "ids": [], "documents": []}
                out.append(same)
            if len(p["name"]) > len(same["name"]):
                same["name"] = p["name"]
            if p.get("role") and p["role"] not in same["roles"]:
                same["roles"].append(p["role"])
            if aid not in same["ids"]:
                same["ids"].append(aid)
                same["documents"].append(doc)
    linked: dict[int, list[int]] = {}
    for key, ids in store.db.execute("SELECT id_key, json_group_array(asset_id) FROM doc_info "
                                     "WHERE id_key IS NOT NULL GROUP BY id_key HAVING count(*) > 1"):
        for aid in json.loads(ids):
            linked[aid] = json.loads(ids)
    docs = dict(store.db.execute("SELECT asset_id, document FROM doc_info WHERE document IS NOT NULL"))
    for person in out:
        person["linked"] = []
        for aid in list(person["ids"]):
            for other in linked.get(aid, []):
                if other not in person["ids"]:
                    person["ids"].append(other)
                    person["documents"].append(docs.get(other))
                    person["linked"].append(other)
    out.sort(key=lambda o: (-len(o["ids"]), o["name"]))
    return out


def _key(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def _same(a: str, b: str) -> bool:
    return a == b or SequenceMatcher(None, a, b).ratio() >= 0.85


def _token_match(name_token: str, word: str) -> bool:
    if len(name_token) >= 3 and len(word) > len(name_token) and word.startswith(name_token) and len(word) - len(name_token) <= 2:
        return True  # read short: 'nai' for 'nair'
    if len(name_token) < 3 or len(word) < 3:
        return name_token == word
    return name_token == word or (min(len(name_token), len(word)) >= 4 and
                                  SequenceMatcher(None, name_token, word).ratio() >= 0.85)


def find_people(question: str, everyone: list[dict]) -> tuple[list[dict], set[str]]:
    """The people the question names (all name words matched beat some), and the question words used."""
    words = [w for w in re.findall(r"[a-z]+", question.lower())
             if w not in Q.SKIP_WORDS and w not in Q.FIELD_WORDS and w not in Q.ROLES and w not in ASIDE]
    best, chosen, used = 0.0, [], set()
    for person in everyone:
        tokens = [t for t in re.findall(r"[a-z]+", person["name"].lower()) if len(t) >= 2]
        hit = {w for w in words for t in tokens if _token_match(t, w)}
        matched = sum(1 for t in tokens if any(_token_match(t, w) for w in words))
        if not matched:
            continue
        score = matched / len(tokens) + 0.1 * matched
        if score > best + 1e-9:
            best, chosen, used = score, [person], set(hit)
        elif abs(score - best) < 1e-9:
            chosen.append(person)
            used |= hit
    return chosen, used


def ask_collection(store: Store, question: str, show_full_numbers: bool = False, limit: int = 20) -> dict[str, Any]:
    """Answer a question across the collection's documents, e.g. "Priya Nair's address",
    "documents of Anjali Mehta", "who is the tenant in the rental agreement"."""
    everyone = people_index(store)
    chosen, used = find_people(question, everyone)
    # the rest of the question, with the person's name taken out
    rest = " ".join(w for w in re.findall(r"[A-Za-z0-9/']+|[^\sA-Za-z0-9]", question)
                    if not any(_token_match(u, re.sub(r"'s$", "", w.lower())) for u in used))
    rest = re.sub(r"(?<![A-Za-z])'s\b", "", rest).strip()
    content = [w for w in re.findall(r"[a-z0-9]+", rest.lower()) if w not in Q.SKIP_WORDS and w not in ASIDE]

    rows = {aid: (doc, json.loads(people or "[]")) for aid, doc, people in store.db.execute(
        "SELECT asset_id, document, people FROM doc_info WHERE document IS NOT NULL")}
    mode = "person" if chosen else "documents"
    if chosen:
        ids = list(dict.fromkeys(i for p in chosen for i in p["ids"]))
    else:  # no name: documents of the type asked for, else the ones whose text has the question's words
        kind = next((k for k, _ in Q.DOC_TYPES if k.lower() in question.lower() or
                     k.split()[0].lower() in question.lower().split()), None)
        ids = [aid for aid, (doc, _) in rows.items() if kind is None or doc == kind]
    results = []
    for aid in ids:
        if aid not in rows:
            continue
        lines, _ = lines_for(store, aid)
        f = Q.fields(lines, show_full_numbers, tables_for(store, aid), N.cached(store, aid, "full", lines))
        mine = [p for p in f["people"] for c in chosen if _same(_key(p["name"]), c["key"])]
        role = mine[0].get("role") if mine else None
        if not mine and any(aid in c.get("linked", []) for c in chosen):
            role = "other side of the same card"
        if chosen and not content:  # "Priya Nair" / "documents of Priya Nair": what each one is and says about them
            a = Q.answer("", f, lines) if f["document"] in Q.CARD_TYPES else {"answer": "", "found": []}
            if f["document"] not in Q.CARD_TYPES:
                bits = [f"Named as {role}" if role else "Named in it"]
                if mine and mine[0].get("address"):
                    bits.append(f"Address: {mine[0]['address']}")
                if f.get("dates"):
                    bits.append(f"Dated {f['dates'][0]}")
                a = {"answer": "\n".join(bits), "found": [{"field": "summary"}]}
        else:
            a = Q.answer(rest, f, lines)
            # "Anjali's address" in a rental agreement: Anjali's own, not every address in it
            if mine and re.search(r"address|where|live|resid", rest.lower()) and mine[0].get("address"):
                a = {"answer": f"Address: {mine[0]['address']}",
                     "found": [{"field": "person", "label": "Address", "value": mine[0]["address"]}]}
            elif mine and f["document"] not in Q.CARD_TYPES and re.search(r"\bname\b", rest.lower()) \
                    and not re.search(r"father|mother|husband|wife|tenant|landlord", rest.lower()):
                a = {"answer": f"Name: {mine[0]['name']}" + (f" ({role})" if role else ""),
                     "found": [{"field": "name"}]}
        hit = bool(a.get("found"))
        if mode == "documents" and content and not hit:
            continue  # no name in the question: only documents that answer it
        rec = store.record(aid) or {}
        results.append({"id": aid, "filename": ((rec.get("raw") or {}).get("file") or {}).get("filename"),
                        "document": f["document"], "role": role, "answer": a["answer"], "answered": hit})
    results.sort(key=lambda r: not r["answered"])
    if chosen and content and any(r["answered"] for r in results):
        results = [r for r in results if r["answered"]]  # the documents that hold the answer
    total = len(results)
    if chosen:
        names = ", ".join(p["name"] for p in chosen)
        head = (f"{len(results)} document{'s' if len(results) != 1 else ''} naming {names}" if results
                else f"No documents name {names}")
    elif rows:
        head = (f"{total} document{'s' if total != 1 else ''} answer this" if total else
                "No document answers this. Name the person, or ask about a word printed on the documents")
    else:
        head = "No documents found in this collection yet"
    return {"question": question, "mode": mode, "summary": head, "asked": rest,
            "people": [{"name": p["name"], "roles": p["roles"], "count": len(p["ids"])} for p in chosen],
            "results": results[:limit], "total": total, "documents": len(rows)}


# ---------------------------------------------------------------- the documents list and asking one document

DETAIL_ORDER = ("name", "surname", "given_names", "relation", "date_of_birth", "age", "gender", "nationality",
                "place_of_birth", "passport_no", "place_of_issue", "date_of_issue", "date_of_expiry", "address",
                "pincode", "id_number", "vid", "pan_number", "phone")
SHOWN_ELSEWHERE = {"name", "full name", "address", "dob", "date of birth", "gender", "sex", "vid", "s/o", "d/o",
                   "w/o", "c/o", "father's name", "father name"}


RESUME_ORDER = ("headline", "location", "linkedin", "github", "years_experience", "current_role", "current_company",
                "summary", "experience", "education", "skills", "projects", "certifications", "achievements",
                "languages", "interests")
OTHER_ORDER = ("patient", "doctor", "hospital", "mrn", "diagnosis", "admission_date", "discharge_date", "medications",
               "drawing_title", "drawing_no", "project", "company", "client", "drawn_by", "designed_by", "checked_by",
               "approved_by", "drawing_date", "scale", "sheet", "revision", "material", "finish", "tolerance",
               "parts_count", "materials", "notes", "revisions",
               "case_title", "court", "from", "to", "cc", "sent", "subject", "attachments", "body", "messages")
GENERAL = ("emails", "phones", "websites", "organisations", "places", "us_addresses", "references", "dates", "amounts")
ONE_A_LINE = {"medications", "notes", "revisions", "messages", "experience", "education", "projects", "certifications", "achievements"}
PERSON_KEYS = ("from", "drawn_by", "designed_by", "checked_by", "approved_by")
_MON = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}


def _relation(v: str) -> tuple[str, str]:
    return Q.relation_label(v)


def _date_keys(s: str) -> set[tuple]:
    """Every date written in s, as (year, month, day): '4/23/1998', '1998-Apr-23' and '23 April 1998' agree."""
    keys = set()
    for m in re.finditer(r"\b((?:19|20)\d\d)[-/.]([A-Za-z]{3}|\d{1,2})[a-z]*[-/.](\d{1,2})(?=\D|\d\d:|$)", s):
        mo = _MON.get(m[2][:3].lower()) if m[2].isalpha() else int(m[2])
        keys.add((int(m[1]), mo, int(m[3])))
    for m in re.finditer(r"\b(\d{1,2})[/.-](\d{1,2})[/.-]((?:19|20)?\d\d)\b", s):
        y = int(m[3]) + (1900 if len(m[3]) == 2 and int(m[3]) > 40 else 2000 if len(m[3]) == 2 else 0)
        keys |= {(y, int(m[2]), int(m[1])), (y, int(m[1]), int(m[2]))}  # day first or month first
    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3})[a-z]*\.?,?\s+((?:19|20)\d\d)\b", s):
        if m[2][:3].lower() in _MON:
            keys.add((int(m[3]), _MON[m[2][:3].lower()], int(m[1])))
    for m in re.finditer(r"\b([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+((?:19|20)\d\d)\b", s):
        if m[1][:3].lower() in _MON:
            keys.add((int(m[3]), _MON[m[1][:3].lower()], int(m[2])))
    return keys


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


SIGN_KEYS = ("drawn_by", "designed_by", "checked_by", "approved_by")


def _signers(f: dict) -> dict[str, dict]:
    """The title block's people, one row each: 'Drawn and approved by: K. Chang' when one person
    signed twice. Keyed by the first of their parts, where the row goes."""
    groups: list[tuple[list[str], str]] = []
    for k in SIGN_KEYS:
        v = f.get(k)
        if not v:
            continue
        g = next((g for g in groups if _norm(g[1]) == _norm(v) or Q._same_person(g[1], v)), None)
        if g:
            g[0].append(k)
        else:
            groups.append(([k], v))
    out = {}
    for keys, who in groups:
        verbs = [k.split("_")[0] for k in keys]
        label = (", ".join(verbs[:-1]) + " and " + verbs[-1] if len(verbs) > 1 else verbs[0]) + " by"
        out[keys[0]] = {"label": label[:1].upper() + label[1:], "value": who}
    return out


def _details(f: dict) -> list[dict]:
    """Everything read from one document as label/value pairs, most useful first, each fact once:
    a name, number or date already shown under its own label is not listed again among the
    people, reference numbers or dates."""
    out: list[dict] = []
    # the e-mail's sender or the drawing's draughtsman is shown under From / Drawn by, not as 'Name' too
    name_elsewhere = f.get("name") and any(f.get(k) and Q._same_person(f["name"], str(f[k]))
                                           for k in PERSON_KEYS + ("patient",))
    for k in DETAIL_ORDER:
        v = f.get(k)
        if v in (None, "") or (k == "name" and name_elsewhere):
            continue
        label, v = _relation(v) if k == "relation" else (Q.LABELS[k], v)
        out.append({"label": label, "value": v})
    signed = _signers(f)
    for k in RESUME_ORDER + OTHER_ORDER:
        if k in SIGN_KEYS:
            if k in signed:
                out.append(signed[k])
            continue
        v = f.get(k)
        if not v or (k == "messages" and isinstance(v, list) and len(v) < 2):
            continue  # one message: its From and To are shown already
        if k == "headline" and any(_norm(v) == _norm(f.get(x) or "") for x in ("current_role",)):
            continue
        text = ("\n".join(map(str, v)) if k in ONE_A_LINE else ", ".join(map(str, v))) if isinstance(v, list) else v
        # the same person may draw, check and approve a sheet: each of those is shown
        if k in PERSON_KEYS + ("to", "cc", "designed_by") or all(_norm(text) != _norm(x["value"]) for x in out):
            out.append({"label": Q.LABELS[k], "value": text})
    for k, v in (f.get("sections") or {}).items():
        out.append({"label": k[:1].upper() + k[1:], "value": v})
    # printed labels not already shown: not under the same name ('Drawn by' twice), not the same value
    shown_labels = {x["label"].lower() for x in out}
    aliases = {n for field, names in Q.DRAWING_LABELS.items() if f.get(field) for n in names}
    shown = " | ".join(str(x["value"]).lower() for x in out)
    shown_dates = set().union(*(_date_keys(str(x["value"])) for x in out)) if out else set()
    for k, v in (f.get("labels") or {}).items():
        if k in SHOWN_ELSEWHERE or k.lower() in shown_labels or k.lower() in aliases \
                or str(v).lower().strip(" .,") in shown or (len(_norm(v)) >= 5 and _norm(v) in _norm(shown)):
            continue
        if (f.get("document") in Q.MAIL_TYPES or f.get("sent") or any("sent" in x for x in f.get("labels") or {})) \
                and re.search(r"date|\bdae\b|\bdat\b|receiv|modi", k, re.I) and _date_keys(str(v)) and _date_keys(str(v)) & shown_dates:
            continue  # 'Primary date: 4/23/1998 12:59 PM' when Sent says the same day
        out.append({"label": k[:1].upper() + k[1:], "value": v})
        shown_labels.add(k.lower())
        shown += " | " + str(v).lower()
        shown_dates |= _date_keys(str(v))
    # the people not named under a label above
    shown = " | ".join(str(x["value"]) for x in out)
    others = [p for p in f.get("people") or [] if not any(Q._same_person(p["name"], part)
              for part in re.split(r"\s*[|;\n]\s*|\s*,\s+(?=[A-Z])", shown) if part)]
    if others:
        out.append({"label": "People named",
                    "value": "; ".join(p["name"] + (f" ({p['role']})" if p.get("role") else "") +
                                       (f", {p['address']}" if p.get("address") else "") for p in others)})
    # lists of what any document holds (dates, amounts, reference numbers ...): only what is not shown already
    plain = _norm(" ".join(str(x["value"]) for x in out))
    shown_dates = set().union(*(_date_keys(str(x["value"])) for x in out)) if out else set()
    for k in GENERAL:
        v = f.get(k)
        if k == "us_addresses" and isinstance(v, list) and f.get("address") in v:
            v = [x for x in v if x != f["address"]]
        if not v:
            continue
        items = v if isinstance(v, list) else [v]
        keep = []
        for x in items:
            key = _norm(re.sub(r"^.*?\bno\.\s*", "", str(x)) if k == "references" else x)
            if k == "dates" and _date_keys(str(x)) and _date_keys(str(x)) & shown_dates:
                continue
            if k == "dates" and not _date_keys(str(x)) and key and key in plain:
                continue
            if k != "dates" and key and key in plain:
                continue
            keep.append(str(x))
        if keep:
            out.append({"label": Q.LABELS[k], "value": ", ".join(keep)})
    return out


def _scalar(v: Any) -> bool:
    return isinstance(v, (str, int, float, bool)) and not (isinstance(v, str) and len(v) > 300)


def _raw(store: Store, aid: int, rec: dict, f: dict, show_full: bool, reader: str = "full") -> dict[str, Any]:
    """Everything known about one image, unprocessed: the file, its EXIF, what Mirage saw and read
    (each line with Mirage's confidence), and every field picked out of it."""
    raw = rec.get("raw") or {}
    fi, im, info = raw.get("file") or {}, raw.get("image") or {}, raw.get("info") or {}
    out: dict[str, Any] = {"file": {k: fi.get(k) for k in ("filename", "bytes", "mtime", "sha256") if fi.get(k)}}
    out["image"] = {**{k: v for k, v in im.items() if _scalar(v)}, **({"dpi": info["dpi"]} if info.get("dpi") else {})}
    exif = {k: v for k, v in (raw.get("exif") or {}).items()
            if _scalar(v) and not str(k).startswith("Tag") and k != "ExifOffset"}
    if exif:
        out["exif"] = exif
    if raw.get("iptc"):
        out["iptc"] = {k: v for k, v in raw["iptc"].items() if _scalar(v)}
    table = TABLES[reader]
    model = "Cactus-Compute/mirage" if reader == "mirage" else "Cactus-Compute/mirage + PaddleOCR"
    row = store.db.execute(f"SELECT ?, NULL, describe, text FROM {table} WHERE asset_id = ?",
                           (model, aid)).fetchone() if _has(store, table) else None
    if not row and reader == "full" and _has(store, "vlm_labels"):
        row = store.db.execute("SELECT model, caption, describe, text FROM vlm_labels WHERE asset_id = ?",
                               (aid,)).fetchone()
    if row:
        desc = json.loads(row[2] or "{}")
        out["mirage"] = {
            "model": row[0], "caption": row[1], "scene": desc.get("scene"),
            "objects": [{k: o.get(k) for k in ("name", "score", "position", "description")}
                        for o in desc.get("objects") or []],
            "close_read_areas": desc.get("close_read"), "lines_reread_by_paddleocr": desc.get("line_ocr"),
            "text": [{k: t[k] for k in ("text", "score", "read_by", "mirage_text") if t.get(k) is not None}
                     for t in json.loads(row[3] or "[]")]}
    out["fields"] = {k: v for k, v in f.items() if k not in ("sentences", "tables") and v not in (None, "", [], {})}
    if tables := tables_for(store, aid, reader):
        out["tables"] = tables
    return out


def _matches(query: str, doc: str, f: dict, text: str, filename: str) -> bool:
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in Q.SKIP_WORDS and w not in ASIDE]
    if not words:
        return True
    people = [{"name": p["name"]} for p in f.get("people") or []]
    if people and find_people(query, people)[0]:
        return True  # a person's name, misread letters allowed
    have = Q._stem_set(" ".join([doc, filename, text]))
    return all(Q._stem(w) in have or any(h.startswith(w) for h in have if len(w) >= 3) for w in words)


def list_documents(store: Store, query: str = "", limit: int = 50, offset: int = 0,
                   show_full_numbers: bool = False, reader: str = "full") -> dict[str, Any]:
    """Every document in the collection with what was read from it; `query` keeps the ones naming
    that person, of that type, or containing those words. reader="mirage": the images the Mirage-only
    tab read, with what Mirage alone read from each."""
    index_soon(store)
    ensure_schema(store)
    N.soon(store)
    out = []
    if reader == "mirage":
        rows = [(r[0], None) for r in store.db.execute("SELECT asset_id FROM doc_text_mirage ORDER BY asset_id DESC")]
    else:
        read_here = "OR asset_id IN (SELECT asset_id FROM doc_text)" if _has(store, "doc_text") else ""
        # images only the Mirage-only tab has read are not listed here: this tab shows its own reading,
        # so the two tabs can be compared (search still finds them)
        mirage_only = ("AND (asset_id IN (SELECT asset_id FROM doc_text) OR asset_id NOT IN "
                       "(SELECT asset_id FROM doc_text_mirage))")
        rows = store.db.execute(f"SELECT asset_id, document FROM doc_info WHERE (document IS NOT NULL {read_here}) "
                                f"{mirage_only} ORDER BY asset_id DESC").fetchall()
    for aid, doc in rows:
        lines, src = lines_for(store, aid, reader)
        tables = tables_for(store, aid, reader)
        f = Q.fields(lines, show_full_numbers, tables, N.cached(store, aid, reader, lines))
        if reader == "mirage":
            doc = f["document"] if lines and _looks_like_document(f, lines) else None
        doc = doc or "Not recognised"  # loaded in the Documents tab, but too little could be read
        rec = store.record(aid) or {}
        filename = ((rec.get("raw") or {}).get("file") or {}).get("filename") or ""
        text = "\n".join(ln["text"] if show_full_numbers else Q.mask_text(ln["text"]) for ln in lines)
        if query and not _matches(query, doc, f, text, filename):
            continue
        out.append({"id": aid, "filename": filename, "document": doc, "text_from": src,
                    "details": _details(f), "tables": tables, "text": text,
                    "raw": _raw(store, aid, rec, f, show_full_numbers, reader)})
    total = len(out)
    return {"query": query, "total": total, "documents": out[offset:offset + limit]}


OVERVIEW_RE = re.compile(
    r"^\W*(?:please\s+)?(?:(?:give|show|tell|list|get|what\s+are)\s+(?:me\s+)?)?(?:all\s+)?(?:the\s+)?"
    r"(?:(?:key|main|important|full)\s+)?(?:details|information|info|everything|fields|metadata|data|summary|overview)"
    r"(?:\s+(?:of|about|in|on|from)\s+(?:this|it|the)(?:\s+\w+)?)?\W*$"
    r"|summari[sz]e|\ball (?:the )?(?:details|information|info|fields)\b|tell me (?:about|everything)"
    r"|what(?:'s| is) (?:in|on) (?:this|it)\b|what does (?:this|it) (?:document |card )?(?:say|contain)", re.I)


def overview(f: dict) -> dict[str, Any]:
    """'Give me all details', 'summarize': an e-mail in a sentence or two; anything else, what was read from it."""
    if f.get("document") in Q.MAIL_TYPES and (f.get("subject") or f.get("body")):
        parts = [f"From {f['from']}" if f.get("from") else "", f"to {f['to']}" if f.get("to") else "",
                 f"sent {f['sent']}" if f.get("sent") else ""]
        head = ", ".join(p for p in parts if p)
        text = (f"{f['document']}" + (f" {head}." if head else ".") + (f"\nSubject: {f['subject']}" if f.get("subject") else "")
                + (f"\nIt says: {f['body'][:400]}" if f.get("body") else ""))
    else:
        rows = [x for x in _details(f) if x["label"] not in ("Dates", "Amounts", "Places", "Organisations")][:16]
        if not rows:
            return {"answer": "Nothing recognisable was read from this image.", "found": []}
        text = f"{f.get('document', 'Document')}:" + "".join(
            f"\n  • {x['label']}: " + (str(x['value']).replace("\n", "; ")[:220]) for x in rows)
    return {"answer": text, "found": [{"field": "overview", "label": "Overview", "value": text}], "asked_for": ["overview"]}


def ask_document(store: Store, aid: int, question: str, show_full_numbers: bool = False,
                 reader: str = "full") -> dict[str, Any]:
    """Answer a question from one document's text ("what are the names", "what is the rent")."""
    lines, _ = lines_for(store, aid, reader)
    if not lines:
        return {"answer": "No text was read from this image.", "found": [], "question": question}
    f = Q.fields(lines, show_full_numbers, tables_for(store, aid, reader), N.cached(store, aid, reader, lines))
    out = overview(f) if OVERVIEW_RE.search(question.strip()) else Q.answer(question, f, lines)
    if not show_full_numbers:
        out["answer"] = Q.mask_text(out["answer"])
    return {**out, "question": question, "document": f["document"]}
