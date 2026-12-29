"""Names, organisations and roles found in a document's text by GLiNER, a small local model that marks
the words fitting labels it is given ("patient name", "hospital", "job title") without being trained on
them. It runs on this computer; nothing is sent anywhere.

The rules in docqa.py stay first: GLiNER only fills what they left empty (a hospital record's patient,
doctor, hospital, diagnosis and medicines; a resume's role, employer, college and skills; the people and
organisations of any other document). ID cards, drawings and e-mails are left to the rules, which read
them better.

GLiNER is slow to load (seconds to a minute) and takes about a second a page, so it never runs while a
page waits: `soon()` starts one background thread per collection that reads each document once and
saves what it found in the doc_ner table, keyed by the text it read. The documents list and the answers
use the saved results (`cached()`); a document read again is looked at again.

Set XYLITH_NER=0 to switch it off, XYLITH_NER_MODEL to use another GLiNER model.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
from typing import Any

log = logging.getLogger(__name__)

MODEL = os.getenv("XYLITH_NER_MODEL", "urchade/gliner_small-v2.1")
ENABLED = os.getenv("XYLITH_NER", "1") != "0"
VERSION = 1  # bump when the labels asked for change, so every document is looked at again
THRESHOLD = 0.4
CHUNK = 1200  # characters a piece: GLiNER reads a few hundred words at a time

SCHEMA = """CREATE TABLE IF NOT EXISTS doc_ner(asset_id INTEGER, reader TEXT, text_hash TEXT, version INTEGER,
  document TEXT, ents TEXT, PRIMARY KEY(asset_id, reader))"""

# what to ask GLiNER for, by kind of document; kinds not listed here are left to the rules
MEDICAL = ["patient name", "doctor", "hospital", "diagnosis", "medication"]
LABELS = {
    "Discharge summary": MEDICAL, "Medical bill": MEDICAL, "Medical report": MEDICAL, "Lab report": MEDICAL,
    "Prescription": MEDICAL,
    "Resume": ["person", "job title", "company", "university", "skill", "city"],
    "Engineering drawing": ["company", "project name"], "Bill of materials": ["company", "project name"],
}
GENERAL = ["person", "organization"]
SKIP = {"Aadhaar card", "PAN card", "Voter ID", "Driving licence", "Passport", "E-mail", "Letter", "Not recognised"}

_model = None
_model_lock = threading.Lock()
_failed = False
_running: set[str] = set()
_running_lock = threading.Lock()


def labels_for(document: str | None) -> list[str]:
    if not document or document in SKIP:
        return []
    return LABELS.get(document, GENERAL)


def available() -> bool:
    if not ENABLED or _failed:
        return False
    try:
        import gliner  # noqa: F401
        return True
    except ImportError:
        return False


def _load():
    global _model, _failed
    with _model_lock:
        if _model is None and not _failed:
            try:
                from gliner import GLiNER
                _model = GLiNER.from_pretrained(MODEL)
            except Exception:  # no network for the first download, a broken install ...
                log.exception("GLiNER could not be loaded; documents are labelled by the rules alone")
                _failed = True
        return _model


def extract(text: str, labels: list[str]) -> list[dict[str, Any]]:
    """[{label, text, score}] for every piece of the text fitting a label, the surest first, each once."""
    model = _load() if labels and text.strip() else None
    if model is None:
        return []
    chunks, cur = [], ""
    for line in text.split("\n"):
        if cur and len(cur) + len(line) > CHUNK:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    if cur.strip():
        chunks.append(cur)
    found: dict[tuple, dict] = {}
    with _model_lock:  # one page at a time: the model is not shared safely between threads
        for c in chunks:
            for e in model.predict_entities(c, labels, threshold=THRESHOLD):
                t = " ".join(str(e["text"]).split())
                k = (e["label"], t.lower())
                if t and (k not in found or e["score"] > found[k]["score"]):
                    found[k] = {"label": e["label"], "text": t, "score": round(float(e["score"]), 3)}
    return sorted(found.values(), key=lambda e: -e["score"])


def text_of(lines: list[dict]) -> str:
    """The running text GLiNER reads: not the table rows, which hold parts and charges, not names."""
    return "\n".join(ln["text"] for ln in lines if " | " not in ln["text"])


def digest(lines: list[dict]) -> str:
    return hashlib.sha1("\n".join(ln["text"] for ln in lines).encode()).hexdigest()


def ensure_schema(store) -> None:
    with store.lock, store.db:
        store.db.execute(SCHEMA)


def cached(store, aid: int, reader: str, lines: list[dict]) -> list[dict] | None:
    """What GLiNER found in this document as read now, if it has looked at it yet."""
    try:
        row = store.db.execute("SELECT text_hash, version, ents FROM doc_ner WHERE asset_id=? AND reader=?",
                               (aid, reader)).fetchone()
    except sqlite3.OperationalError:  # no doc_ner table yet
        return None
    if not row or row[0] != digest(lines) or row[1] != VERSION:
        return None
    return json.loads(row[2] or "[]")


def soon(store) -> None:
    """Look at every document of the collection not looked at yet, in a background thread."""
    if not available():
        return
    key = str(store.path)
    with _running_lock:
        if key in _running:
            return
        _running.add(key)
    threading.Thread(target=_run, args=(store, key), name=f"ner:{store.path.stem}", daemon=True).start()


def _run(store, key: str) -> None:
    from . import docqa as Q
    from . import documents as D
    try:
        ensure_schema(store)
        for reader, table in D.TABLES.items():
            if not D._has(store, table):
                continue
            done = {r[0]: (r[1], r[2]) for r in store.db.execute(
                "SELECT asset_id, text_hash, version FROM doc_ner WHERE reader=?", (reader,))}
            ids = [r[0] for r in store.db.execute(
                f"SELECT asset_id FROM {table} WHERE text IS NOT NULL AND text NOT IN ('', '[]') ORDER BY asset_id")]
            for aid in ids:
                lines, _ = D.lines_for(store, aid, reader)
                if not lines:
                    continue
                h = digest(lines)
                if done.get(aid) == (h, VERSION):
                    continue
                doc = Q.fields(lines, True, D.tables_for(store, aid, reader))["document"]
                ents = extract(text_of(lines), labels_for(doc))
                if _failed:
                    return
                for attempt in range(5):  # an analysis may be writing to the collection just then
                    try:
                        with store.lock, store.db:
                            store.db.execute("INSERT OR REPLACE INTO doc_ner VALUES(?,?,?,?,?,?)",
                                             (aid, reader, h, VERSION, doc, json.dumps(ents)))
                        break
                    except sqlite3.OperationalError:
                        threading.Event().wait(2)
                if ents and reader == "full":  # its search tags: the names GLiNER found are searchable too
                    try:
                        D.index_assets(store, [aid])
                    except sqlite3.OperationalError:
                        pass
    except Exception:
        log.exception("GLiNER labelling stopped for %s", key)
    finally:
        with _running_lock:
            _running.discard(key)
