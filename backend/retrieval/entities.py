"""Entities: the things a collection's images are about, each fact with its provenance.

Built from the lossless records that ingest already stored, so it never changes them and can be
rebuilt at any time. No fixed labels and no LLM: every entity comes from something the collection
itself contains, a catalogue someone imported, or a person.

  type        comes from                                         source(s)
  folder      every folder level of the file's path               folder
  identifier  tokens with digits in the file name or image text   filename, image_text
  pattern     the shape of those identifiers (S-235 -> A-999),     filename, image_text
              so each collection discovers its own number kinds
  year        the asset's resolved date                           filename, metadata, file_time
  colour      measured dominant colours (>= 20% of the subject)   pixels
  concept     words the image model confirmed as visual            filename, folder, image_text, propagated
              (learned vocabulary), found in the file's own text
              or propagated from look-alike images
  camera, creator, copyright, software, keyword, place
              standard EXIF / IPTC / XMP fields                   metadata

Each link row keeps where the fact came from (source), how sure it is (conf, 0..1) and the exact
evidence (the file name token, the OCR word, the metadata field). Other sources:
  catalogue   a row of an imported catalogue whose key matches a number on the image
  manual      added or confirmed by a person (never touched by a rebuild)
  suggested   looks like images a person tagged; shown for review, never counted until confirmed
People's rejections, merges and renames live in their own tables and are re-applied after every rebuild.
"""

from __future__ import annotations

import base64
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import PurePosixPath
from typing import Any

from .store import Store
from .text import dates_in, norm_ident, word_tokens

try:  # common English function words: language, not domain labels
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP
except ImportError:  # pragma: no cover
    STOP = frozenset()

VERSION = 4
MIN_CONF = 0.5  # facts below this are kept and shown on entity pages, but not used for filters and counts

SCHEMA = """
CREATE TABLE IF NOT EXISTS entities(id INTEGER PRIMARY KEY, type TEXT NOT NULL, key TEXT NOT NULL,
  label TEXT NOT NULL, attr TEXT, n INTEGER DEFAULT 0, UNIQUE(type, key));
CREATE TABLE IF NOT EXISTS asset_entities(asset_id INTEGER NOT NULL, entity_id INTEGER NOT NULL,
  source TEXT NOT NULL, conf REAL NOT NULL, evidence TEXT, PRIMARY KEY(asset_id, entity_id, source));
CREATE INDEX IF NOT EXISTS ae_entity ON asset_entities(entity_id);
CREATE INDEX IF NOT EXISTS ae_asset ON asset_entities(asset_id);
-- people's corrections: a separate layer, never written into the extracted facts or the raw records
CREATE TABLE IF NOT EXISTS rejections(asset_id INTEGER NOT NULL, entity_id INTEGER NOT NULL, actor TEXT, at TEXT,
  PRIMARY KEY(asset_id, entity_id));
CREATE TABLE IF NOT EXISTS merges(type TEXT NOT NULL, key TEXT NOT NULL, into_id INTEGER NOT NULL, actor TEXT, at TEXT,
  PRIMARY KEY(type, key));
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, at TEXT NOT NULL, actor TEXT, action TEXT NOT NULL,
  detail TEXT NOT NULL, undone_by INTEGER);
-- imported catalogues (product / part master data) are kept whole, matched or not
CREATE TABLE IF NOT EXISTS catalogues(id INTEGER PRIMARY KEY, filename TEXT, imported_at TEXT, actor TEXT,
  key_column TEXT, columns TEXT, facet_columns TEXT, rows INTEGER, matched_rows INTEGER DEFAULT 0,
  linked_images INTEGER DEFAULT 0, deleted_at TEXT);
CREATE TABLE IF NOT EXISTS catalogue_rows(catalogue_id INTEGER NOT NULL, row_no INTEGER, key_norm TEXT, raw_key TEXT,
  row TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS cat_key ON catalogue_rows(key_norm);
-- every column of a matched catalogue row, so any of them can be searched
CREATE TABLE IF NOT EXISTS catalogue_text(asset_id INTEGER PRIMARY KEY, text TEXT NOT NULL);
-- junk a person hid: kept and restorable, but left out of filters, counts, review and learning
CREATE TABLE IF NOT EXISTS hidden(entity_id INTEGER PRIMARY KEY, actor TEXT, at TEXT);
-- a person's name for a kind of entity, or the whole kind hidden
CREATE TABLE IF NOT EXISTS kinds(type TEXT PRIMARY KEY, label TEXT, hidden INTEGER DEFAULT 0, actor TEXT, at TEXT);
CREATE VIEW IF NOT EXISTS hidden_ids AS SELECT entity_id AS id FROM hidden
  UNION SELECT e.id FROM entities e JOIN kinds k ON k.type = e.type WHERE k.hidden = 1;
"""

# Which facts count: not a suggestion, confident enough (or added by a person), not rejected by a person,
# and not about something a person hid.
def good(a: str = "a") -> str:
    return (f"{a}.source != 'suggested' AND ({a}.conf >= {MIN_CONF} OR {a}.source = 'manual') AND NOT EXISTS "
            f"(SELECT 1 FROM rejections r WHERE r.asset_id = {a}.asset_id AND r.entity_id = {a}.entity_id) "
            f"AND {a}.entity_id NOT IN (SELECT id FROM hidden_ids)")


# Facts the system inferred that nobody has checked yet (the review queue).
PENDING = ("a.source IN ('propagated', 'suggested') AND NOT EXISTS (SELECT 1 FROM rejections r WHERE "
           "r.asset_id = a.asset_id AND r.entity_id = a.entity_id) AND NOT EXISTS (SELECT 1 FROM asset_entities m "
           "WHERE m.asset_id = a.asset_id AND m.entity_id = a.entity_id AND m.source = 'manual') "
           "AND a.entity_id NOT IN (SELECT id FROM hidden_ids)")

# Review status: a filter group of its own, with fixed negative ids so they never clash with entities.
STATUS = {-1: "Checked by a person", -2: "Has suggestions", -3: "Has removed facts", -4: "Not checked"}


def _status_sets(store: Store) -> dict[int, set[int]]:
    db = store.db
    removed = {r[0] for r in db.execute("SELECT DISTINCT asset_id FROM rejections")}
    checked = {r[0] for r in db.execute("SELECT DISTINCT asset_id FROM asset_entities WHERE source='manual'")} | removed
    pending = {r[0] for r in db.execute(f"SELECT DISTINCT a.asset_id FROM asset_entities a WHERE {PENDING}")}
    if not (checked or pending):
        return {}
    unchecked = {r[0] for r in db.execute("SELECT id FROM assets")} - checked
    return {-1: checked, -2: pending, -3: removed, -4: unchecked}


def hidden_concepts(store: Store) -> set[str]:
    """Concept words a person hid (one by one or the whole kind): never propagated or used to name groups."""
    ensure_schema(store)
    return {k for (k,) in store.db.execute(
        "SELECT key FROM entities WHERE type = 'concept' AND id IN (SELECT id FROM hidden_ids)")}


BUILTIN_TYPES = {"year", "folder", "concept", "colour", "identifier", "pattern", "camera", "creator", "copyright",
                 "keyword", "place", "software"}
# types where "looks like" says nothing, so they get no look-alike suggestions
NO_SUGGEST = {"year", "folder", "colour", "identifier", "pattern", "camera", "software"}


def type_slug(name: str) -> str:
    """'articleType' / 'Article type' / 'ARTICLE_TYPE' -> 'article_type'."""
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", (name or "").strip())
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or "tag"


def _ident_index(keys) -> tuple[dict, dict]:
    """identifier key -> itself, and the number inside short-prefixed keys (img4801 -> 4801), so catalogue
    keys match files that a camera or a person renamed."""
    exact, suffix = {}, {}
    for k in keys:
        exact[k] = k
        m = re.fullmatch(r"[a-z]{1,4}(\d{3,})", k)
        if m:
            suffix.setdefault(m[1], k)
    return exact, suffix

_YEAR = re.compile(r"(19|20)\d\d")
_ORDINAL = re.compile(r"\d+(st|nd|rd|th)", re.I)
_CHUNK = re.compile(r"[_\s()\[\]{},;]+")
_EDGE = re.compile(r"^[^0-9A-Za-z]+|[^0-9A-Za-z]+$")

# Standard metadata fields promoted to entities. These are names from the EXIF / IPTC / XMP standards,
# the same in every industry, not labels about the content.
EXIF_FIELDS = {"Artist": "creator", "Copyright": "copyright", "Software": "software"}
IPTC_FIELDS = {"2:80": "creator", "2:116": "copyright", "2:25": "keyword", "2:90": "place", "2:95": "place",
               "2:101": "place", "2:110": "creator"}
XMP_FIELDS = {"dc:creator": "creator", "dc:rights": "copyright", "dc:subject": "keyword",
              "xmp:CreatorTool": "software", "photoshop:City": "place", "photoshop:State": "place",
              "photoshop:Country": "place", "Iptc4xmpCore:Location": "place"}
DATE_SOURCE = {"file.mtime": "file_time", "file.ctime": "file_time"}


def ensure_schema(store: Store):
    with store.lock, store.db:
        store.db.executescript(SCHEMA)
        if "pinned" not in {r[1] for r in store.db.execute("PRAGMA table_info(entities)")}:
            store.db.execute("ALTER TABLE entities ADD COLUMN pinned INTEGER DEFAULT 0")  # label set by a person


def shape(token: str) -> str:
    """'S-235' -> 'A-999', 'IMG_4821' -> 'AAA_9999', 'HSS8x8x1/2' -> 'AAA9A9A9/9'. Letter runs longer
    than three collapse to 'A+' so word-like prefixes do not split one kind of number into many."""
    out = []
    for run in re.findall(r"[A-Za-z]+|[0-9]+|[^0-9A-Za-z]", token):
        if run.isdigit():
            out.append("9" * len(run))
        elif run.isalpha():
            out.append("A" * len(run) if len(run) <= 3 else "A+")
        else:
            out.append(run)
    return "".join(out)


def _ident_ok(tok: str) -> bool:
    return (len(tok) >= 3 and any(c.isdigit() for c in tok) and not _YEAR.fullmatch(tok)
            and not _ORDINAL.fullmatch(tok) and not dates_in(tok))  # a date is a date, not a part number


def filename_identifiers(stem: str) -> list[str]:
    """Identifier tokens in a file name. Underscores and spaces separate chunks; '-' and '.' stay inside
    (S-235, 4.5.2). A short upper-case prefix is joined to the number after it (IMG_4821, DSC_0042),
    an ordinary word is not ('Watch_25638' gives 25638)."""
    chunks = [c for c in (_EDGE.sub("", x) for x in _CHUNK.split(stem)) if c]
    out, i = [], 0
    while i < len(chunks):
        c = chunks[i]
        if c.isalpha() and c.isupper() and len(c) <= 4 and i + 1 < len(chunks) and chunks[i + 1].isdigit():
            c = f"{c}_{chunks[i + 1]}"
            i += 1
        if _ident_ok(c):
            out.append(c)
        i += 1
    return out


def _decode(v: Any) -> str:
    if isinstance(v, dict) and "base64" in v:
        raw = base64.b64decode(v["base64"])
        for enc in ("utf-8", "latin-1"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
    if isinstance(v, (list, tuple)):
        return "; ".join(_decode(x) for x in v)
    return "" if v is None else str(v)


def _xmp_values(xmp: str) -> list[tuple[str, str]]:
    out = []
    for field in XMP_FIELDS:
        for m in re.finditer(rf'{re.escape(field)}="([^"]+)"', xmp):  # attribute form
            out.append((field, m[1]))
        m = re.search(rf"<{re.escape(field)}>(.*?)</{re.escape(field)}>", xmp, re.S)  # element form, rdf:li items
        if m:
            items = re.findall(r"<rdf:li[^>]*>(.*?)</rdf:li>", m[1], re.S) or [m[1]]
            out += [(field, re.sub(r"<[^>]+>", "", x).strip()) for x in items]
    return [(f, v) for f, v in out if v]


def _gps(exif: dict) -> str | None:
    g = exif.get("GPSInfo") or {k[3:]: v for k, v in exif.items() if k.startswith("GPS")}
    try:
        def deg(vals, ref):
            d, m, s = (float(x) for x in vals)
            v = d + m / 60 + s / 3600
            return -v if ref in ("S", "W") else v
        lat = deg(g["GPSLatitude"], g.get("GPSLatitudeRef", "N"))
        lon = deg(g["GPSLongitude"], g.get("GPSLongitudeRef", "E"))
        return f"{lat:.2f}, {lon:.2f}"  # about 1 km: groups photos from one place
    except (KeyError, TypeError, ValueError):
        return None


def asset_facts(rec: dict, visual: set[str]) -> list[tuple[str, str, str, str, float, str, str | None]]:
    """(type, key, label, source, conf, evidence, attr) for one record."""
    raw, d = rec["raw"], rec["derived"]
    f = raw["file"]
    facts = []

    folder = f.get("folder") or "."
    if folder not in (".", ""):
        parts = PurePosixPath(folder.replace("\\", "/")).parts
        for i in range(len(parts)):
            path = "/".join(parts[: i + 1])
            facts.append(("folder", path.lower(), path, "folder", 1.0, folder, None))

    stem = PurePosixPath(f["filename"]).stem
    for tok in filename_identifiers(stem):
        facts.append(("identifier", norm_ident(tok), tok, "filename", 1.0, f["filename"], shape(tok)))
        facts.append(("pattern", shape(tok), shape(tok), "filename", 1.0, tok, None))
    for w in d.get("ocr", {}).get("words", []):
        tok = _EDGE.sub("", w["text"])
        if _ident_ok(tok) and norm_ident(tok):
            conf = round(min(1.0, max(0.0, w["conf"] / 100)), 3)
            facts.append(("identifier", norm_ident(tok), tok, "image_text", conf, w["text"], shape(tok)))
            facts.append(("pattern", shape(tok), shape(tok), "image_text", conf, tok, None))

    if d.get("date"):
        src = d.get("date_source") or ""
        facts.append(("year", d["date"][:4], d["date"][:4],
                      DATE_SOURCE.get(src, "filename" if src.startswith("file") else "metadata"), 1.0, src, None))

    for c in d.get("colours", {}).get("foreground", []):
        if c["share"] >= 0.2:
            facts.append(("colour", c["name"], c["name"], "pixels", round(c["share"], 3),
                          f"{round(c['share'] * 100)}% of the subject", None))

    if visual:
        ocr_conf = " ".join(w["text"] for w in d.get("ocr", {}).get("words", []) if w["conf"] >= 70)
        for source, text in (("filename", stem), ("folder", folder), ("image_text", ocr_conf)):
            for t in sorted(set(word_tokens(text)) & visual):
                facts.append(("concept", t, t, source, 1.0, text if source != "image_text" else t, None))

    exif = raw.get("exif") or {}
    make, model = _decode(exif.get("Make")).strip(" \x00"), _decode(exif.get("Model")).strip(" \x00")
    if model:
        cam = model if make and model.lower().startswith(make.split()[0].lower()) else f"{make} {model}".strip()
        facts.append(("camera", cam.lower(), cam, "metadata", 1.0, "exif.Make / exif.Model", None))
    for field, typ in EXIF_FIELDS.items():
        v = _decode(exif.get(field)).strip(" \x00\t")
        if v:
            facts.append((typ, v.lower(), v, "metadata", 1.0, f"exif.{field}", None))
    gps = _gps(exif)
    if gps:
        facts.append(("place", gps, gps, "metadata", 1.0, "exif GPS", None))
    for field, typ in IPTC_FIELDS.items():
        v = (raw.get("iptc") or {}).get(field)
        for item in (v if isinstance(v, list) else [v] if v is not None else []):
            s = _decode(item).strip(" \x00")
            if s:
                facts.append((typ, s.lower(), s, "metadata", 1.0, f"iptc {field}", None))
    xmp = _decode((raw.get("info") or {}).get("xmp"))
    if xmp:
        for field, v in _xmp_values(xmp):
            v = v.strip(" \x00")
            facts.append((XMP_FIELDS[field], v.lower(), v, "metadata", 1.0, f"xmp {field}", None))
    return facts


def build(store: Store) -> dict:
    """Rebuild every extracted entity from the stored records, then re-apply catalogues, merges and people's
    corrections. Entity ids stay stable across rebuilds (keyed by type + key), so links keep working."""
    t0 = time.time()
    ensure_schema(store)
    db = store.db
    visual = {r[0] for r in db.execute("SELECT term FROM vocab WHERE kind='visual'")} - STOP
    labels: dict[tuple[str, str], Counter] = defaultdict(Counter)
    attrs: dict[tuple[str, str], str | None] = {}
    links: dict[tuple[int, tuple[str, str], str], tuple[float, str]] = {}
    for aid, rec in db.execute("SELECT id, record FROM assets"):
        for typ, key, label, source, conf, evidence, attr in asset_facts(json.loads(rec), visual):
            k = (typ, key)
            labels[k][label] += 1
            if attr:
                attrs[k] = attr
            prev = links.get((aid, k, source))
            if prev is None or conf > prev[0]:  # the same fact read twice keeps its best reading
                links[(aid, k, source)] = (conf, evidence)
    for aid, term, conf, source in db.execute("SELECT asset_id, term, conf, source FROM tags WHERE source != 'manual'"):
        if term in visual:
            k = ("concept", term)
            labels[k][term] += 1
            links[(aid, k, "propagated")] = (round(conf, 3), "look-alike images carry this word")

    # catalogues: a matching number on the image links the image to that catalogue row's columns
    ident_assets: dict[str, dict[int, float]] = defaultdict(dict)
    for (aid, (typ, key), src), (conf, _) in links.items():
        if typ == "identifier" and src in ("filename", "image_text") and conf >= MIN_CONF:
            ident_assets[key][aid] = max(conf, ident_assets[key].get(aid, 0))
    exact, suffix = _ident_index(ident_assets)
    cat_stats = {}
    cat_text: dict[int, list[str]] = defaultdict(list)
    for cid, filename, key_col, facet_cols in db.execute(
            "SELECT id, filename, key_column, facet_columns FROM catalogues WHERE deleted_at IS NULL ORDER BY id"):
        cols = json.loads(facet_cols or "[]")
        matched, linked = 0, set()
        for key_norm, raw_key, row in db.execute("SELECT key_norm, raw_key, row FROM catalogue_rows WHERE catalogue_id=?",
                                                 (cid,)):
            ik = exact.get(key_norm) or suffix.get(key_norm)
            if not ik:
                continue
            matched += 1
            row = json.loads(row)
            words = " ".join(str(v) for v in row.values() if str(v).strip())
            for aid, conf in ident_assets[ik].items():
                linked.add(aid)
                cat_text[aid].append(words)
                for col in cols:
                    val = str(row.get(col, "")).strip()
                    if not val:
                        continue
                    typ = catalogue_type(col)
                    k = (typ, val.lower())
                    labels[k][val] += 1
                    links[(aid, k, "catalogue")] = (round(conf, 3), f"{key_col} {raw_key} in {filename}")
        cat_stats[cid] = (matched, len(linked))

    merged = {(t, k): i for t, k, i in db.execute("SELECT type, key, into_id FROM merges")}
    with store.lock, db:
        before = {r[0] for r in db.execute("SELECT DISTINCT asset_id FROM asset_entities WHERE source='catalogue'")}
        before |= {r[0] for r in db.execute("SELECT asset_id FROM catalogue_text")}
        db.execute("DELETE FROM catalogue_text")
        db.executemany("INSERT INTO catalogue_text VALUES(?,?)", [(a, " ".join(t)) for a, t in cat_text.items()])
        db.execute("DELETE FROM asset_entities WHERE source != 'manual'")
        existing = {(t, k): i for i, t, k in db.execute("SELECT id, type, key FROM entities")}
        pinned = {i for (i,) in db.execute("SELECT id FROM entities WHERE pinned=1")}
        ids = {}
        for k, counter in labels.items():
            if k in merged and merged[k] in pinned | set(existing.values()):
                ids[k] = merged[k]  # merged by a person into another entity
                continue
            label = counter.most_common(1)[0][0]
            if k in existing:
                ids[k] = existing[k]
                if existing[k] not in pinned:
                    db.execute("UPDATE entities SET label=?, attr=? WHERE id=?", (label, attrs.get(k), existing[k]))
            else:
                ids[k] = db.execute("INSERT INTO entities(type, key, label, attr) VALUES(?,?,?,?)",
                                    (k[0], k[1], label, attrs.get(k))).lastrowid
        best: dict[tuple[int, int, str], tuple[float, str]] = {}
        for (aid, k, src), (conf, ev) in links.items():
            key = (aid, ids[k], src)
            if key not in best or conf > best[key][0]:  # two merged keys on one image: keep the best reading
                best[key] = (conf, ev)
        db.executemany("INSERT OR REPLACE INTO asset_entities VALUES(?,?,?,?,?)",
                       [(aid, eid, src, conf, ev) for (aid, eid, src), (conf, ev) in best.items()])
        db.execute("DELETE FROM entities WHERE id NOT IN (SELECT DISTINCT entity_id FROM asset_entities) "
                   "AND id NOT IN (SELECT into_id FROM merges) AND pinned = 0")
        for cid, (m, n) in cat_stats.items():
            db.execute("UPDATE catalogues SET matched_rows=?, linked_images=? WHERE id=?", (m, n, cid))
        after = set(cat_text)
    refresh_counts(store)
    store.refresh_tag_text(sorted(before | after))
    suggestions = suggest(store)
    by_type = dict(db.execute("SELECT type, count(*) FROM entities GROUP BY type"))
    summary = {"version": VERSION, "entities": sum(by_type.values()), "by_type": by_type, "facts": len(links),
               "suggestions": suggestions, "assets": store.count(), "seconds": round(time.time() - t0, 2)}
    store.set_setting("entities_summary", summary)
    return summary


def catalogue_type(column: str) -> str:
    t = type_slug(column)
    return f"{t}_catalogue" if t in BUILTIN_TYPES else t


def refresh_counts(store: Store):
    with store.lock, store.db:
        store.db.execute(f"UPDATE entities SET n = (SELECT count(DISTINCT a.asset_id) FROM asset_entities a "
                         f"WHERE a.entity_id = entities.id AND {good()})")


def suggest(store: Store, min_examples: int = 2) -> int:
    """Corrections teach the system: for every entity a person tagged on at least ``min_examples`` images,
    suggest look-alike images (closest to the tagged images' mean, and closer to them than to images the
    person rejected). Suggestions are never counted or filtered on; they wait in the review queue."""
    import numpy as np

    db = store.db
    ids, V = store.matrix()
    rows = []
    if len(ids):
        index = {int(a): i for i, a in enumerate(ids)}
        manual: dict[int, set[int]] = defaultdict(set)
        for aid, eid, typ in db.execute("SELECT a.asset_id, a.entity_id, e.type FROM asset_entities a JOIN entities e "
                                        f"ON e.id = a.entity_id WHERE a.source = 'manual' AND {good()}"):
            if typ not in NO_SUGGEST and aid in index:
                manual[eid].add(aid)
        rejected: dict[int, set[int]] = defaultdict(set)
        for aid, eid in db.execute("SELECT asset_id, entity_id FROM rejections"):
            rejected[eid].add(aid)
        for eid, pos in manual.items():
            if len(pos) < min_examples:
                continue
            have = {r[0] for r in db.execute(f"SELECT asset_id FROM asset_entities a WHERE a.entity_id=? AND {good()}",
                                              (eid,))} | rejected[eid]
            pi = [index[a] for a in pos]
            c = V[pi].mean(0)
            c /= np.linalg.norm(c) + 1e-9
            s = V @ c
            z = (s - s.mean()) / (s.std() + 1e-6)
            neg = [index[a] for a in rejected[eid] if a in index]
            sn = V @ (V[neg].mean(0) / (np.linalg.norm(V[neg].mean(0)) + 1e-9)) if neg else None
            budget = max(12, 4 * len(pi))
            for i in np.argsort(-z):
                if z[i] < 1.5 or budget == 0:
                    break
                aid = int(ids[i])
                if aid in have or (sn is not None and sn[i] >= s[i]):
                    continue
                conf = round(float(1 / (1 + np.exp(-(z[i] - 2.5)))), 3)
                rows.append((aid, eid, "suggested", conf, f"looks like the {len(pos)} images a person tagged"))
                budget -= 1
    with store.lock, db:
        db.execute("DELETE FROM asset_entities WHERE source = 'suggested'")
        db.executemany("INSERT OR REPLACE INTO asset_entities VALUES(?,?,?,?,?)", rows)
    return len(rows)


def ensure(store: Store):
    """Build entities for collections analysed before entities existed (or by an older builder)."""
    ensure_schema(store)
    s = store.setting("entities_summary")
    if (s is None or s.get("version") != VERSION) and store.count():
        with store.lock:
            s = store.setting("entities_summary")
            if s is None or s.get("version") != VERSION:
                build(store)


def concept_feedback(store: Store) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    """Concepts people confirmed (positives) and rejected (negatives), for tag propagation in learn()."""
    ensure_schema(store)
    pos, neg = defaultdict(set), defaultdict(set)
    for aid, key in store.db.execute("SELECT a.asset_id, e.key FROM asset_entities a JOIN entities e ON e.id = a.entity_id "
                                     f"WHERE e.type = 'concept' AND a.source = 'manual' AND {good()}"):
        pos[key].add(aid)
    for aid, key in store.db.execute("SELECT r.asset_id, e.key FROM rejections r JOIN entities e ON e.id = r.entity_id "
                                     "WHERE e.type = 'concept'"):
        neg[key].add(aid)
    return pos, neg


# ----------------------------------------------------------------- queries
def restrict(store: Store, entity_ids: list[int]) -> set[int] | None:
    """Asset ids matching the selected entities: any value within a type, every type (OR inside, AND across)."""
    if not entity_ids:
        return None
    db = store.db
    out = None
    status = [i for i in entity_ids if i in STATUS]
    if status:
        sets = _status_sets(store)
        out = set().union(*(sets.get(i, set()) for i in status))
    entity_ids = [i for i in entity_ids if i not in STATUS]
    if not entity_ids:
        return out
    marks = ",".join("?" * len(entity_ids))
    groups: dict[str, list[int]] = defaultdict(list)
    for eid, typ in db.execute(f"SELECT id, type FROM entities WHERE id IN ({marks})", entity_ids):
        groups[typ].append(eid)
    if not groups:
        return set()
    for ids in groups.values():
        rows = {r[0] for r in db.execute(f"SELECT DISTINCT asset_id FROM asset_entities a WHERE {good()} AND "
                                         f"entity_id IN ({','.join('?' * len(ids))})", ids)}
        out = rows if out is None else out & rows
    return out


FACET_TYPES = ["year", "folder", "concept", "colour", "identifier", "pattern", "camera", "creator", "copyright",
               "keyword", "place", "software"]


def facets(store: Store, asset_ids: list[int] | None, selected: list[int] = (), per_type: int = 8) -> list[dict]:
    """Entity counts per type over a set of assets (None = the whole collection). Identifiers are listed
    only when they recur (a number on two or more images is a product, part or drawing, not a file counter).
    Types people or catalogues added come right after folders. Selected entities are always included."""
    db = store.db
    if asset_ids is None:
        rows = db.execute("SELECT id, type, label, n FROM entities WHERE n > 0").fetchall()
    else:
        if not asset_ids:
            rows = []
        else:
            rows = db.execute(f"SELECT e.id, e.type, e.label, count(DISTINCT a.asset_id) c FROM asset_entities a "
                              f"JOIN entities e ON e.id = a.entity_id WHERE {good()} AND a.asset_id IN "
                              "(SELECT value FROM json_each(?)) GROUP BY e.id", (json.dumps(asset_ids),)).fetchall()
    by_type: dict[str, list[tuple]] = defaultdict(list)
    for eid, typ, label, c in rows:
        if typ == "identifier" and c < 2:
            continue
        by_type[typ].append((eid, label, c))
    sel = set(selected)
    status = []
    sets = _status_sets(store)
    if sets:  # only once people have started checking, or the system has something to suggest
        within = None if asset_ids is None else set(asset_ids)
        for sid, label in STATUS.items():
            c = len(sets[sid] if within is None else sets[sid] & within)
            if c or sid in sel:
                status.append({"id": sid, "label": label, "count": c, "selected": sid in sel})
    if sel:
        have = {r[0] for r in rows}
        for eid, typ, label in db.execute(f"SELECT id, type, label FROM entities WHERE id IN "
                                          f"({','.join('?' * len(sel))})", list(sel)):
            if eid not in have:
                by_type[typ].append((eid, label, 0))
    custom = sorted((t for t in by_type if t not in BUILTIN_TYPES), key=lambda t: -sum(v[2] for v in by_type[t]))
    order = FACET_TYPES[:2] + custom + FACET_TYPES[2:]
    out = []
    for typ in order:
        vals = by_type.get(typ)
        if not vals:
            continue
        if typ == "year":
            vals.sort(key=lambda v: v[1], reverse=True)
        else:
            vals.sort(key=lambda v: (-v[2], v[1]))
        top = vals[:per_type] + [v for v in vals[per_type:] if v[0] in sel]
        out.append({"type": typ, "total": len(vals), "custom": typ not in BUILTIN_TYPES,
                    "values": [{"id": e, "label": lab, "count": c, "selected": e in sel} for e, lab, c in top]})
    if status:
        out.append({"type": "status", "total": len(status), "custom": False, "status": True, "values": status})
    return out


def entity_list(store: Store, typ: str, q: str = "", limit: int = 200) -> list[dict]:
    rows = store.db.execute("SELECT id, label, n FROM entities WHERE type=? AND n > 0 AND label LIKE ? "
                            "ORDER BY n DESC, label LIMIT ?", (typ, f"%{q}%", limit)).fetchall()
    return [{"id": i, "label": lab, "count": n} for i, lab, n in rows]


def types(store: Store) -> list[dict]:
    """Every kind with its counts and the name and hidden flag a person gave it (hidden kinds included,
    so they can be shown again)."""
    ensure_schema(store)
    kinds = {t: (lab, h) for t, lab, h in store.db.execute("SELECT type, label, hidden FROM kinds")}
    out = []
    for t, c, used, images in store.db.execute(
            "SELECT e.type, count(*), sum(e.n > 0), (SELECT count(DISTINCT a.asset_id) FROM asset_entities a "
            "JOIN entities x ON x.id = a.entity_id WHERE x.type = e.type AND a.source != 'suggested') "
            "FROM entities e GROUP BY e.type ORDER BY count(*) DESC"):
        lab, hidden = kinds.get(t, (None, 0))
        if not (used or hidden):
            continue
        out.append({"type": t, "entities": used or 0, "all_entities": c, "images": images, "custom": t not in BUILTIN_TYPES,
                    "label": lab, "hidden": bool(hidden)})
    return out


def entity_page(store: Store, eid: int, limit: int = 200) -> dict | None:
    db = store.db
    row = db.execute("SELECT id, type, key, label, attr, n, pinned FROM entities WHERE id=?", (eid,)).fetchone()
    if not row:
        return None
    ent = dict(zip(("id", "type", "key", "label", "attr", "count", "pinned"), row))
    rejected = {aid: (actor, at) for aid, actor, at in db.execute(
        "SELECT asset_id, actor, at FROM rejections WHERE entity_id=?", (eid,))}
    links = db.execute("SELECT a.asset_id, a.source, a.conf, a.evidence, s.date FROM asset_entities a "
                       "JOIN assets s ON s.id = a.asset_id WHERE a.entity_id=? ORDER BY a.conf DESC, s.date",
                       (eid,)).fetchall()
    per_asset: dict[int, dict] = {}
    sources = Counter()
    for aid, source, conf, evidence, date in links:
        if aid not in rejected and source != "suggested" and (conf >= MIN_CONF or source == "manual"):
            sources[source] += 1  # where the counted facts come from
        a = per_asset.setdefault(aid, {"id": aid, "date": date, "conf": 0.0, "evidence": [], "counted": False,
                                       "confirmed": False})
        a["conf"] = max(a["conf"], conf)
        a["evidence"].append({"source": source, "conf": conf, "evidence": evidence})
        if aid not in rejected and source != "suggested" and (conf >= MIN_CONF or source == "manual"):
            a["counted"] = True
        a["confirmed"] |= source == "manual"
    strong = [a for a in per_asset.values() if a["counted"]]
    rest = [a for a in per_asset.values() if not a["counted"] and a["id"] not in rejected]
    suggested = sorted((a for a in rest if any(e["source"] == "suggested" for e in a["evidence"])), key=lambda a: -a["conf"])
    weak = [a for a in rest if not any(e["source"] == "suggested" for e in a["evidence"])]
    gone = [per_asset.get(aid, {"id": aid, "date": None, "conf": 0, "evidence": []}) | {"rejected_by": who, "rejected_at": at}
            for aid, (who, at) in rejected.items()]
    dates = sorted(a["date"] for a in strong if a["date"])
    timeline = Counter(d[:4] for d in dates)
    ids = [a["id"] for a in strong]
    related = []
    if ids:
        related = db.execute(
            f"SELECT e.id, e.type, e.label, count(DISTINCT a.asset_id) c FROM asset_entities a JOIN entities e "
            f"ON e.id = a.entity_id WHERE {good()} AND a.entity_id != ? AND e.type NOT IN ('pattern') AND "
            "a.asset_id IN (SELECT value FROM json_each(?)) GROUP BY e.id ORDER BY c DESC, e.n LIMIT 40",
            (eid, json.dumps(ids))).fetchall()
    variants = []
    if ent["type"] == "identifier":
        variants = sorted({ev["evidence"] for a in per_asset.values() for ev in a["evidence"]
                           if ev["source"] == "image_text"} | {ent["label"]})
    members = []
    if ent["type"] == "pattern":
        members = [{"id": i, "label": lab, "count": n} for i, lab, n in db.execute(
            "SELECT id, label, n FROM entities WHERE type='identifier' AND attr=? AND n > 0 ORDER BY n DESC, label "
            "LIMIT 60", (ent["key"],))]
    catalogue = []
    if ent["type"] == "identifier":
        keys = [ent["key"]]
        m = re.fullmatch(r"[a-z]{1,4}(\d{3,})", ent["key"])
        if m:
            keys.append(m[1])
        catalogue = [{"catalogue": f, "key_column": kc, "row": json.loads(r)} for f, kc, r in db.execute(
            f"SELECT c.filename, c.key_column, r.row FROM catalogue_rows r JOIN catalogues c ON c.id = r.catalogue_id "
            f"WHERE c.deleted_at IS NULL AND r.key_norm IN ({','.join('?' * len(keys))})", keys)]
    merged_from = [{"key": k, "at": at, "actor": who} for k, who, at in db.execute(
        "SELECT key, actor, at FROM merges WHERE into_id=? ORDER BY at", (eid,))]
    sums = store.summaries([a["id"] for a in strong[:limit] + suggested[:60] + weak[:50] + gone[:60]])
    def card(a):
        s = sums.get(a["id"], {})
        return a | {"filename": s.get("filename"), "path": s.get("relative_path"), "date": a.get("date") or s.get("date")}
    strong.sort(key=lambda a: (a["date"] or "", a["id"]))
    return ent | {
        "sources": dict(sources.most_common()),
        "first": dates[0] if dates else None, "last": dates[-1] if dates else None,
        "timeline": sorted(timeline.items()),
        "related": [{"id": i, "type": t, "label": lab, "count": c} for i, t, lab, c in related],
        "variants": variants, "members": members, "catalogue": catalogue, "merged_from": merged_from,
        "custom": ent["type"] not in BUILTIN_TYPES,
        "hidden": bool(db.execute("SELECT 1 FROM hidden WHERE entity_id=?", (eid,)).fetchone()),
        "kind_hidden": bool(db.execute("SELECT 1 FROM kinds WHERE type=? AND hidden=1", (ent["type"],)).fetchone()),
        "assets": [card(a) for a in strong[:limit]], "more": max(0, len(strong) - limit),
        "suggested": [card(a) for a in suggested[:60]], "suggested_total": len(suggested),
        "low_confidence": [card(a) for a in weak[:50]], "low_confidence_total": len(weak),
        "rejected": [card(a) for a in gone[:60]], "rejected_total": len(gone),
    }


def asset_entities(store: Store, aid: int) -> list[dict]:
    rejected = {r[0] for r in store.db.execute("SELECT entity_id FROM rejections WHERE asset_id=?", (aid,))}
    hidden = {r[0] for r in store.db.execute("SELECT id FROM hidden_ids")}
    rows = store.db.execute("SELECT e.id, e.type, e.label, a.source, a.conf, a.evidence FROM asset_entities a "
                            "JOIN entities e ON e.id = a.entity_id WHERE a.asset_id=? ORDER BY e.type, a.conf DESC",
                            (aid,)).fetchall()
    out = [dict(zip(("id", "type", "label", "source", "conf", "evidence"), r))
           | {"rejected": r[0] in rejected, "hidden": r[0] in hidden} for r in rows]
    have = {o["id"] for o in out}
    for eid, typ, label in store.db.execute("SELECT e.id, e.type, e.label FROM rejections r JOIN entities e "
                                            "ON e.id = r.entity_id WHERE r.asset_id=?", (aid,)):
        if eid not in have:  # a fact a person removed that no source produces any more
            out.append({"id": eid, "type": typ, "label": label, "source": "manual", "conf": 0, "evidence": "",
                        "rejected": True})
    return out
