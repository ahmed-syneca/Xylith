"""SQLite store for one collection: lossless records + full-text, identifier
and substring indexes + vectors + learned vocabulary/tags/clusters."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from threading import RLock
from typing import Any, Iterable

import numpy as np

from .text import fold_ident, identifiers, word_tokens

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS assets(
  id INTEGER PRIMARY KEY, path TEXT UNIQUE, sha256 TEXT, date TEXT,
  record TEXT NOT NULL, vec BLOB, model TEXT, indexed_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS assets_date ON assets(date);
CREATE INDEX IF NOT EXISTS assets_sha ON assets(sha256);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
  name, folder, meta, ocr, tags, ident, ident_ocr, tokenize='porter unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE IF NOT EXISTS tri USING fts5(raw, raw_ocr, tokenize='trigram');
CREATE TABLE IF NOT EXISTS tags(asset_id INTEGER, term TEXT, conf REAL, source TEXT,
  PRIMARY KEY(asset_id, term, source));
CREATE INDEX IF NOT EXISTS tags_term ON tags(term);
CREATE TABLE IF NOT EXISTS vocab(term TEXT PRIMARY KEY, df INTEGER, idf REAL, fields TEXT,
  visual REAL, kind TEXT);
CREATE TABLE IF NOT EXISTS clusters(asset_id INTEGER PRIMARY KEY, cluster INTEGER, sim REAL);
CREATE TABLE IF NOT EXISTS cluster_names(cluster INTEGER PRIMARY KEY, terms TEXT, size INTEGER);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
"""


def flatten_values(obj: Any, prefix: str = "") -> Iterable[tuple[str, str]]:
    """(key path, value) for every scalar in a nested metadata dict; binary blobs are skipped
    for indexing only (they remain in the stored record)."""
    if isinstance(obj, dict):
        if set(obj) >= {"base64"} or "binary_bytes" in obj:
            return
        for k, v in obj.items():
            yield from flatten_values(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for v in obj:
            yield from flatten_values(v, prefix)
    elif obj is not None and obj != "":
        yield prefix, str(obj)


def index_texts(record: dict[str, Any]) -> dict[str, str]:
    raw, d = record["raw"], record["derived"]
    f = raw["file"]
    meta_pairs = []
    for section in ("exif", "iptc", "info", "image", "extra"):
        for k, v in flatten_values(raw.get(section, {}), section):
            meta_pairs.append(f"{k.split('.')[-1]} {v}")
    meta_pairs += [c["name"] for c in d.get("colours", {}).get("foreground", []) if c["share"] >= 0.2]
    meta = "\n".join(meta_pairs)
    name = Path(f["filename"]).stem
    ocr = d.get("ocr", {}).get("text", "")
    file_text = "\n".join([f["filename"], f["folder"], meta])
    return {
        "name": " ".join(word_tokens(name)),
        "folder": " ".join(word_tokens(f["folder"])),
        "meta": " ".join(word_tokens(meta)),
        "ocr": " ".join(word_tokens(ocr)),
        "ident": " ".join(identifiers(file_text) + [fold_ident(x) for x in identifiers(file_text)]),
        "ident_ocr": " ".join(identifiers(ocr) + [fold_ident(x) for x in identifiers(ocr)]),
        "raw": file_text,
        "raw_ocr": ocr,
    }


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # One SQLite connection per thread: the API serves requests from a thread pool, and a single
        # shared connection fails under parallel reads (e.g. a page loading dozens of thumbnails).
        # WAL lets readers run alongside the single writer; writes are still serialised by self.lock.
        self._local = threading.local()
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.lock = RLock()
        self._migrate()
        self._mat = None  # cached (ids, matrix)

    @property
    def db(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(str(self.path), timeout=30)
            self._local.conn = conn
        return conn

    @staticmethod
    def summary(record: dict[str, Any]) -> str:
        """Small per-asset digest used at query time (the full record stays in ``record``)."""
        f, d = record["raw"]["file"], record["derived"]
        return json.dumps({"filename": f["filename"], "relative_path": f["relative_path"], "sha256": f["sha256"],
                           "phash": d.get("phash"), "date": d.get("date"),
                           "colours": d.get("colours", {}).get("foreground", [])})

    def _migrate(self):
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(assets)")}
        if "summary" not in cols:
            with self.db:
                self.db.execute("ALTER TABLE assets ADD COLUMN summary TEXT")
        missing = self.db.execute("SELECT id, record FROM assets WHERE summary IS NULL").fetchall()
        if missing:
            with self.db:
                self.db.executemany("UPDATE assets SET summary=? WHERE id=?",
                                    [(self.summary(json.loads(r)), i) for i, r in missing])

    def summaries(self, ids: list[int]) -> dict[int, dict[str, Any]]:
        out = {}
        for i in range(0, len(ids), 900):
            chunk = ids[i:i + 900]
            q = f"SELECT id, summary FROM assets WHERE id IN ({','.join('?' * len(chunk))})"
            out.update({a: json.loads(s) for a, s in self.db.execute(q, chunk)})
        return out

    # ------------------------------------------------------------ writes
    def upsert(self, record: dict[str, Any], vec: np.ndarray | None, model: str) -> int:
        f = record["raw"]["file"]
        texts = index_texts(record)
        with self.lock, self.db:
            cur = self.db.execute("SELECT id FROM assets WHERE path=?", (f["path"],)).fetchone()
            blob = vec.astype(np.float16).tobytes() if vec is not None else None
            if cur:
                aid = cur[0]
                self.db.execute("UPDATE assets SET sha256=?, date=?, record=?, vec=?, model=?, summary=? WHERE id=?",
                                (f["sha256"], record["derived"].get("date"), json.dumps(record), blob, model,
                                 self.summary(record), aid))
                self.db.execute("DELETE FROM fts WHERE rowid=?", (aid,))
                self.db.execute("DELETE FROM tri WHERE rowid=?", (aid,))
            else:
                aid = self.db.execute("INSERT INTO assets(path, sha256, date, record, vec, model, summary) "
                                      "VALUES(?,?,?,?,?,?,?)",
                                      (f["path"], f["sha256"], record["derived"].get("date"), json.dumps(record),
                                       blob, model, self.summary(record))).lastrowid
            tags = " ".join(dict.fromkeys([r[0] for r in self.db.execute("SELECT term FROM tags WHERE asset_id=?", (aid,))]
                                          + self._fact_words([aid]).get(aid, [])))
            self.db.execute("INSERT INTO fts(rowid, name, folder, meta, ocr, tags, ident, ident_ocr) "
                            "VALUES(?,?,?,?,?,?,?,?)", (aid, texts["name"], texts["folder"], texts["meta"],
                                                        texts["ocr"], tags, texts["ident"], texts["ident_ocr"]))
            self.db.execute("INSERT INTO tri(rowid, raw, raw_ocr) VALUES(?,?,?)", (aid, texts["raw"], texts["raw_ocr"]))
        self._mat = None
        return aid

    def set_tags(self, rows: list[tuple[int, str, float, str]]):
        """Replace learned tags and refresh the tag column of the index. People's tags ('manual') and the
        vision model's labels ('vlm' and 'vlm_more', see vlm.py) and the names read from documents ('doc',
        see documents.py) are kept: learning does not produce them."""
        with self.lock, self.db:
            self.db.execute("DELETE FROM tags WHERE source NOT IN ('manual', 'vlm', 'vlm_more', 'doc')")
            self.db.executemany("INSERT OR REPLACE INTO tags VALUES(?,?,?,?)", rows)
            self.refresh_tag_text()

    def _fact_words(self, ids: list[int] | None) -> dict[int, list[str]]:
        """Labels that a person or an imported catalogue attached to each asset (searchable as tags)."""
        if not self.db.execute("SELECT 1 FROM sqlite_master WHERE name='asset_entities'").fetchone():
            return {}
        q = ("SELECT a.asset_id, e.label FROM asset_entities a JOIN entities e ON e.id = a.entity_id "
             "WHERE a.source IN ('manual', 'catalogue') AND NOT EXISTS (SELECT 1 FROM rejections r "
             "WHERE r.asset_id = a.asset_id AND r.entity_id = a.entity_id)")
        args: tuple = ()
        if ids is not None:
            q += " AND a.asset_id IN (SELECT value FROM json_each(?))"
            args = (json.dumps(ids),)
        out: dict[int, list[str]] = {}
        for aid, label in self.db.execute(q, args):
            out.setdefault(aid, []).extend(word_tokens(label))
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='catalogue_text'").fetchone():
            q, args = "SELECT asset_id, text FROM catalogue_text", ()
            if ids is not None:
                q, args = q + " WHERE asset_id IN (SELECT value FROM json_each(?))", (json.dumps(ids),)
            for aid, text in self.db.execute(q, args):  # every column of the matched catalogue row
                out.setdefault(aid, []).extend(word_tokens(text))
        return out

    def refresh_tag_text(self, ids: list[int] | None = None):
        """Rewrite the index's tag column (learned tags + people's and catalogue labels) for ``ids`` (None = all)."""
        if ids is not None and not ids:
            return
        with self.lock, self.db:
            by_asset: dict[int, list[str]] = {}
            q, args = "SELECT asset_id, term FROM tags WHERE 1", ()
            if (self.db.execute("SELECT 1 FROM sqlite_master WHERE name='hidden_ids'").fetchone()
                    and self.db.execute("SELECT 1 FROM hidden_ids LIMIT 1").fetchone()):
                q += (" AND NOT (source != 'manual' AND term IN (SELECT key FROM entities WHERE type='concept' "
                      "AND id IN (SELECT id FROM hidden_ids)))")  # learned words a person hid
            if ids is not None:
                q, args = q + " AND asset_id IN (SELECT value FROM json_each(?))", (json.dumps(ids),)
            for aid, term in self.db.execute(q, args).fetchall():
                by_asset.setdefault(aid, []).append(term)
            for aid, words in self._fact_words(ids).items():
                by_asset.setdefault(aid, []).extend(words)
            q, args = "SELECT rowid, name, folder, meta, ocr, ident, ident_ocr FROM fts", ()
            if ids is not None:
                q, args = q + " WHERE rowid IN (SELECT value FROM json_each(?))", (json.dumps(ids),)
            for aid, name, folder, meta, ocr, ident, ident_ocr in self.db.execute(q, args).fetchall():
                self.db.execute("DELETE FROM fts WHERE rowid=?", (aid,))
                self.db.execute("INSERT INTO fts(rowid, name, folder, meta, ocr, tags, ident, ident_ocr) "
                                "VALUES(?,?,?,?,?,?,?,?)", (aid, name, folder, meta, ocr,
                                                            " ".join(dict.fromkeys(by_asset.get(aid, []))), ident, ident_ocr))

    def set_setting(self, key: str, value: Any):
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO settings VALUES(?,?)", (key, json.dumps(value)))

    def setting(self, key: str, default: Any = None) -> Any:
        row = self.db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    # ------------------------------------------------------------ reads
    def known(self) -> dict[str, str]:
        return dict(self.db.execute("SELECT path, sha256 FROM assets"))

    def record(self, aid: int) -> dict[str, Any] | None:
        row = self.db.execute("SELECT record FROM assets WHERE id=?", (aid,)).fetchone()
        return json.loads(row[0]) if row else None

    def count(self) -> int:
        return self.db.execute("SELECT count(*) FROM assets").fetchone()[0]

    def matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """Image vectors (SigLIP2). Empty when that model is off (the default: Mirage only), even if
        older runs stored vectors, so nothing ranks or groups by picture similarity."""
        from .embed import ENABLED

        if not ENABLED:
            return np.zeros(0, np.int64), np.zeros((0, 1), np.float32)
        if self._mat is None:
            rows = self.db.execute("SELECT id, vec FROM assets WHERE vec IS NOT NULL ORDER BY id").fetchall()
            ids = np.array([r[0] for r in rows], dtype=np.int64)
            mat = np.stack([np.frombuffer(r[1], dtype=np.float16) for r in rows]).astype(np.float32) \
                if rows else np.zeros((0, 1), np.float32)
            self._mat = (ids, mat)
        return self._mat
