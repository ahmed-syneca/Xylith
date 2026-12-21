"""People's corrections, audited: add and confirm facts, reject wrong ones, rename and merge entities,
import catalogues, and undo any of it.

Nothing here edits the raw records or the extracted facts. Every change is a row in its own layer
(source='manual' facts, rejections, merges, pinned labels, catalogues) plus an entry in the audit log
that says who did what, when, and holds what is needed to undo it.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from datetime import datetime, timezone

from . import entities as E
from .store import Store
from .text import norm_ident

MAX_ASSETS = 5000  # per action


class CurationError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _actor(actor: str | None) -> str:
    return (actor or "").strip()[:80] or "unknown"


def _audit(store: Store, actor: str, action: str, detail: dict) -> int:
    with store.lock, store.db:
        return store.db.execute("INSERT INTO audit(at, actor, action, detail) VALUES(?,?,?,?)",
                                (_now(), actor, action, json.dumps(detail))).lastrowid


def _entity(store: Store, eid: int) -> dict:
    row = store.db.execute("SELECT id, type, key, label, pinned FROM entities WHERE id=?", (eid,)).fetchone()
    if not row:
        raise CurationError("That entity no longer exists. Reload the page.")
    return dict(zip(("id", "type", "key", "label", "pinned"), row))


def _assets(store: Store, asset_ids: list[int]) -> list[int]:
    ids = sorted({int(a) for a in asset_ids})
    if not ids:
        raise CurationError("Select at least one image.")
    if len(ids) > MAX_ASSETS:
        raise CurationError(f"At most {MAX_ASSETS} images per change.")
    known = {r[0] for r in store.db.execute("SELECT id FROM assets WHERE id IN (SELECT value FROM json_each(?))",
                                            (json.dumps(ids),))}
    if len(known) != len(ids):
        raise CurationError("Some selected images are not in this collection.")
    return ids


def _after(store: Store, eids: list[int], aids: list[int]):
    """Keep counts, learned tags, the search index and suggestions in step with a change."""
    E.refresh_counts(store)
    db = store.db
    with store.lock, db:
        for eid in eids:
            row = db.execute("SELECT type, key FROM entities WHERE id=?", (eid,)).fetchone()
            if not row or row[0] != "concept":
                continue
            term = row[1]
            for aid in aids:
                if db.execute("SELECT 1 FROM rejections WHERE asset_id=? AND entity_id=?", (aid, eid)).fetchone():
                    db.execute("DELETE FROM tags WHERE asset_id=? AND term=?", (aid, term))
                elif db.execute("SELECT 1 FROM asset_entities WHERE asset_id=? AND entity_id=? AND source='manual'",
                                (aid, eid)).fetchone():
                    db.execute("INSERT OR REPLACE INTO tags VALUES(?,?,?,?)", (aid, term, 1.0, "manual"))
                else:
                    db.execute("DELETE FROM tags WHERE asset_id=? AND term=? AND source='manual'", (aid, term))
    store.refresh_tag_text(aids)
    E.suggest(store)


# ----------------------------------------------------------------- facts
def _set_manual(store: Store, eid: int, aids: list[int], actor: str, note: str) -> tuple[list[int], list[dict]]:
    """Add person facts and lift rejections; returns (assets newly given the fact, rejections lifted)."""
    db = store.db
    added, lifted = [], []
    with store.lock, db:
        for aid in aids:
            r = db.execute("SELECT actor, at FROM rejections WHERE asset_id=? AND entity_id=?", (aid, eid)).fetchone()
            if r:
                lifted.append({"asset": aid, "actor": r[0], "at": r[1]})
                db.execute("DELETE FROM rejections WHERE asset_id=? AND entity_id=?", (aid, eid))
            if not db.execute("SELECT 1 FROM asset_entities WHERE asset_id=? AND entity_id=? AND source='manual'",
                              (aid, eid)).fetchone():
                db.execute("INSERT INTO asset_entities VALUES(?,?,?,?,?)",
                           (aid, eid, "manual", 1.0, f"{note} by {actor} on {_now()[:10]}"))
                added.append(aid)
    return added, lifted


def add_fact(store: Store, asset_ids: list[int], typ: str, label: str, actor: str | None) -> dict:
    """Attach a fact to images, e.g. Campaign: Diwali 2025. The type may be new (people define their own)."""
    E.ensure_schema(store)
    actor, aids = _actor(actor), _assets(store, asset_ids)
    typ, label = E.type_slug(typ), re.sub(r"\s+", " ", (label or "").strip())[:200]
    if not label:
        raise CurationError("Type a value for the fact.")
    if typ in ("pattern",):
        raise CurationError("Number patterns are worked out from the numbers themselves and cannot be added by hand.")
    key = label.lower()
    db = store.db
    created = False
    with store.lock, db:
        merged = db.execute("SELECT into_id FROM merges WHERE type=? AND key=?", (typ, key)).fetchone()
        row = merged or db.execute("SELECT id FROM entities WHERE type=? AND key=?", (typ, key)).fetchone()
        if row:
            eid = row[0]
        else:
            eid = db.execute("INSERT INTO entities(type, key, label, pinned) VALUES(?,?,?,1)", (typ, key, label)).lastrowid
            created = True
    added, lifted = _set_manual(store, eid, aids, actor, "added")
    unhid = _unhide_quietly(store, eid)  # a person using a hidden value means it is not junk
    ent = _entity(store, eid)
    audit = _audit(store, actor, "add", {"entity": ent, "assets": added, "lifted": lifted, "created": created,
                                         "requested": len(aids), "unhid": unhid})
    _after(store, [eid], aids)
    if unhid:
        _refresh_hidden(store, [eid])
    return {"audit": audit, "entity": ent, "added": len(added), "already": len(aids) - len(added)}


def confirm(store: Store, asset_ids: list[int], eid: int, actor: str | None) -> dict:
    E.ensure_schema(store)
    actor, aids, ent = _actor(actor), _assets(store, asset_ids), _entity(store, eid)
    added, lifted = _set_manual(store, eid, aids, actor, "confirmed")
    audit = _audit(store, actor, "confirm", {"entity": ent, "assets": added, "lifted": lifted, "requested": len(aids)})
    _after(store, [eid], aids)
    return {"audit": audit, "entity": ent, "confirmed": len(added)}


def reject(store: Store, asset_ids: list[int], eid: int, actor: str | None) -> dict:
    """A person says the fact is wrong for these images. The extracted fact stays stored (and visible as
    rejected); it just stops counting, and learning will not put it back."""
    E.ensure_schema(store)
    actor, aids, ent = _actor(actor), _assets(store, asset_ids), _entity(store, eid)
    db = store.db
    new, removed = [], []
    with store.lock, db:
        for aid in aids:
            m = db.execute("SELECT conf, evidence FROM asset_entities WHERE asset_id=? AND entity_id=? AND "
                           "source='manual'", (aid, eid)).fetchone()
            if m:
                removed.append({"asset": aid, "conf": m[0], "evidence": m[1]})
                db.execute("DELETE FROM asset_entities WHERE asset_id=? AND entity_id=? AND source='manual'", (aid, eid))
            if not db.execute("SELECT 1 FROM rejections WHERE asset_id=? AND entity_id=?", (aid, eid)).fetchone():
                db.execute("INSERT INTO rejections VALUES(?,?,?,?)", (aid, eid, actor, _now()))
                new.append(aid)
    audit = _audit(store, actor, "reject", {"entity": ent, "assets": new, "removed_manual": removed,
                                            "requested": len(aids)})
    _after(store, [eid], aids)
    return {"audit": audit, "entity": ent, "rejected": len(new)}


def common_facts(store: Store, asset_ids: list[int]) -> list[dict]:
    """Facts that count on any of the selected images, with how many of them carry each (for 'Remove a fact')."""
    aids = _assets(store, asset_ids)
    rows = store.db.execute(
        f"SELECT e.id, e.type, e.label, count(DISTINCT a.asset_id) FROM asset_entities a JOIN entities e "
        f"ON e.id = a.entity_id WHERE {E.good()} AND e.type NOT IN ('pattern') AND a.asset_id IN "
        "(SELECT value FROM json_each(?)) GROUP BY e.id ORDER BY count(DISTINCT a.asset_id) DESC, e.type, e.label "
        "LIMIT 300", (json.dumps(aids),)).fetchall()
    return [{"id": i, "type": t, "label": lab, "count": c} for i, t, lab, c in rows]


# ----------------------------------------------------------------- hiding junk
def _unhide_quietly(store: Store, eid: int) -> dict | None:
    row = store.db.execute("SELECT actor, at FROM hidden WHERE entity_id=?", (eid,)).fetchone()
    if not row:
        return None
    with store.lock, store.db:
        store.db.execute("DELETE FROM hidden WHERE entity_id=?", (eid,))
    return {"actor": row[0], "at": row[1]}


def _entity_assets(store: Store, eids: list[int]) -> list[int]:
    return [r[0] for r in store.db.execute("SELECT DISTINCT asset_id FROM asset_entities WHERE entity_id IN "
                                           "(SELECT value FROM json_each(?))", (json.dumps(eids),))]


def _refresh_hidden(store: Store, eids: list[int]):
    """Counts, search tag text and suggestions after something was hidden or shown again."""
    E.refresh_counts(store)
    store.refresh_tag_text(_entity_assets(store, eids))
    E.suggest(store)


def hide(store: Store, eid: int, actor: str | None) -> dict:
    """Junk like a stray word or a scanner name: kept, but out of filters, counts, review and learning.
    Search still finds the images by their own words."""
    E.ensure_schema(store)
    actor, ent = _actor(actor), _entity(store, eid)
    with store.lock, store.db:
        if store.db.execute("SELECT 1 FROM hidden WHERE entity_id=?", (eid,)).fetchone():
            raise CurationError("This is already hidden.")
        store.db.execute("INSERT INTO hidden VALUES(?,?,?)", (eid, actor, _now()))
    audit = _audit(store, actor, "hide", {"entity": ent})
    _refresh_hidden(store, [eid])
    return {"audit": audit, "entity": ent}


def unhide(store: Store, eid: int, actor: str | None) -> dict:
    E.ensure_schema(store)
    actor, ent = _actor(actor), _entity(store, eid)
    before = _unhide_quietly(store, eid)
    if not before:
        raise CurationError("This is not hidden.")
    audit = _audit(store, actor, "unhide", {"entity": ent, "before": before})
    _refresh_hidden(store, [eid])
    return {"audit": audit, "entity": ent}


def hidden_list(store: Store) -> list[dict]:
    E.ensure_schema(store)
    rows = store.db.execute(
        "SELECT e.id, e.type, e.label, h.actor, h.at, (SELECT count(DISTINCT asset_id) FROM asset_entities "
        "WHERE entity_id = e.id) FROM hidden h JOIN entities e ON e.id = h.entity_id ORDER BY h.at DESC").fetchall()
    return [{"id": i, "type": t, "label": lab, "actor": a, "at": at, "images": n} for i, t, lab, a, at, n in rows]


# ----------------------------------------------------------------- kinds
def _kind(store: Store, typ: str) -> dict:
    if not store.db.execute("SELECT 1 FROM entities WHERE type=? LIMIT 1", (typ,)).fetchone():
        raise CurationError("That kind no longer exists. Reload the page.")
    row = store.db.execute("SELECT label, hidden FROM kinds WHERE type=?", (typ,)).fetchone()
    return {"type": typ, "label": row[0] if row else None, "hidden": bool(row and row[1])}


def _set_kind(store: Store, typ: str, label: str | None, hidden: bool, actor: str):
    with store.lock, store.db:
        if label is None and not hidden:
            store.db.execute("DELETE FROM kinds WHERE type=?", (typ,))
        else:
            store.db.execute("INSERT OR REPLACE INTO kinds VALUES(?,?,?,?,?)", (typ, label, int(hidden), actor, _now()))


def update_kind(store: Store, typ: str, actor: str | None, label: str | None = None, hidden: bool | None = None) -> dict:
    """Name a kind the way the team says it ('article_type' -> 'Product type'), or hide the whole kind.
    Only the display changes; the stored facts keep their kind."""
    E.ensure_schema(store)
    actor, before = _actor(actor), _kind(store, typ)
    after = dict(before)
    if label is not None:
        after["label"] = re.sub(r"\s+", " ", label.strip())[:80] or None
    if hidden is not None:
        after["hidden"] = bool(hidden)
    if after == before:
        raise CurationError("Nothing changed.")
    _set_kind(store, typ, after["label"], after["hidden"], actor)
    audit = _audit(store, actor, "kind", {"type": typ, "before": before, "after": after})
    if before["hidden"] != after["hidden"]:
        _refresh_hidden(store, [r[0] for r in store.db.execute("SELECT id FROM entities WHERE type=?", (typ,))])
    return {"audit": audit, "kind": after}


# ----------------------------------------------------------------- entities
def rename(store: Store, eid: int, label: str, actor: str | None) -> dict:
    E.ensure_schema(store)
    actor, ent = _actor(actor), _entity(store, eid)
    label = re.sub(r"\s+", " ", (label or "").strip())[:200]
    if not label:
        raise CurationError("Type the new name.")
    with store.lock, store.db:
        store.db.execute("UPDATE entities SET label=?, pinned=1 WHERE id=?", (label, eid))
    audit = _audit(store, actor, "rename", {"entity": ent, "before": ent["label"], "after": label,
                                            "before_pinned": ent["pinned"]})
    affected = [r[0] for r in store.db.execute("SELECT DISTINCT asset_id FROM asset_entities WHERE entity_id=?", (eid,))]
    store.refresh_tag_text(affected)
    return {"audit": audit, "entity": _entity(store, eid)}


def merge(store: Store, eid: int, into: int, actor: str | None) -> dict:
    """'NIKE' and 'Nike Inc' are the same thing: every fact of ``eid`` now belongs to ``into``, and future
    rebuilds keep sending that key there."""
    E.ensure_schema(store)
    actor, a, b = _actor(actor), _entity(store, eid), _entity(store, into)
    if a["id"] == b["id"]:
        raise CurationError("Pick a different entity to merge into.")
    if a["type"] != b["type"]:
        raise CurationError("Only entities of the same kind can be merged.")
    db = store.db
    with store.lock, db:
        manual = [{"asset": r[0], "conf": r[1], "evidence": r[2]} for r in db.execute(
            "SELECT asset_id, conf, evidence FROM asset_entities WHERE entity_id=? AND source='manual'", (eid,))]
        rejected = [{"asset": r[0], "actor": r[1], "at": r[2]} for r in db.execute(
            "SELECT asset_id, actor, at FROM rejections WHERE entity_id=?", (eid,))]
        db.execute("INSERT OR IGNORE INTO asset_entities SELECT asset_id, ?, source, conf, evidence FROM asset_entities "
                    "WHERE entity_id=?", (into, eid))
        db.execute("DELETE FROM asset_entities WHERE entity_id=?", (eid,))
        db.execute("INSERT OR IGNORE INTO rejections SELECT asset_id, ?, actor, at FROM rejections WHERE entity_id=?",
                   (into, eid))
        db.execute("DELETE FROM rejections WHERE entity_id=?", (eid,))
        earlier = [r[0] for r in db.execute("SELECT key FROM merges WHERE into_id=?", (eid,))]
        db.execute("UPDATE merges SET into_id=? WHERE into_id=?", (into, eid))
        db.execute("INSERT OR REPLACE INTO merges VALUES(?,?,?,?,?)", (a["type"], a["key"], into, actor, _now()))
        db.execute("DELETE FROM entities WHERE id=?", (eid,))
    audit = _audit(store, actor, "merge", {"entity": a, "into": b, "manual": manual, "rejected": rejected,
                                           "earlier_keys": earlier})
    affected = [r[0] for r in db.execute("SELECT DISTINCT asset_id FROM asset_entities WHERE entity_id=?", (into,))]
    _after(store, [into], affected)
    return {"audit": audit, "entity": _entity(store, into)}


# ----------------------------------------------------------------- catalogues
def _read_csv(text: str) -> tuple[list[str], list[dict]]:
    text = text.lstrip("﻿")
    if not text.strip():
        raise CurationError("The file is empty.")
    try:
        dialect = csv.Sniffer().sniff(text[:20000], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    reader = csv.reader(io.StringIO(text), dialect)
    rows = [r for r in reader if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise CurationError("The file needs a header row and at least one data row.")
    header, seen = [], Counter()
    for i, h in enumerate(rows[0]):
        h = h.strip() or f"column {i + 1}"
        seen[h] += 1
        header.append(h if seen[h] == 1 else f"{h} ({seen[h]})")
    out = []
    for r in rows[1:]:
        r = r + [""] * (len(header) - len(r))
        d = dict(zip(header, (c.strip() for c in r[: len(header)])))
        if len(r) > len(header):  # nothing is dropped: extra cells are kept under their position
            d.update({f"extra {i + 1}": c for i, c in enumerate(r[len(header):]) if c.strip()})
        out.append(d)
    return header, out


def preview_catalogue(store: Store, filename: str, text: str) -> dict:
    E.ensure(store)
    header, rows = _read_csv(text)
    keys = [r[0] for r in store.db.execute("SELECT key FROM entities WHERE type='identifier'")]
    exact, suffix = E._ident_index(keys)
    cols = []
    for h in header:
        vals = [r.get(h, "") for r in rows]
        filled = [v for v in vals if v]
        distinct = len(set(filled))
        matches = sum(1 for v in set(filled) if norm_ident(v) and (norm_ident(v) in exact or norm_ident(v) in suffix))
        avg = sum(map(len, filled)) / max(1, len(filled))
        cols.append({"name": h, "filled": len(filled), "distinct": distinct, "matches": matches,
                     "samples": list(dict.fromkeys(filled))[:4],
                     "facet": 2 <= distinct <= max(2, min(200, len(rows) // 2)) and avg <= 40})
    key = max(cols, key=lambda c: (c["matches"], c["distinct"]))
    for c in cols:
        c["facet"] = c["facet"] and c["name"] != key["name"]
    return {"filename": filename, "rows": len(rows), "columns": cols, "key": key["name"] if key["matches"] else None,
            "key_matches": key["matches"], "sample": rows[:5]}


def import_catalogue(store: Store, filename: str, text: str, key: str, facet_columns: list[str],
                     actor: str | None) -> dict:
    E.ensure(store)
    actor = _actor(actor)
    header, rows = _read_csv(text)
    if key not in header:
        raise CurationError("Choose which column holds the number that appears on the images.")
    facet_columns = [c for c in facet_columns if c in header and c != key]
    db = store.db
    with store.lock, db:
        cid = db.execute("INSERT INTO catalogues(filename, imported_at, actor, key_column, columns, facet_columns, rows) "
                         "VALUES(?,?,?,?,?,?,?)", (filename[:200] or "catalogue.csv", _now(), actor, key,
                                                   json.dumps(header), json.dumps(facet_columns), len(rows))).lastrowid
        db.executemany("INSERT INTO catalogue_rows VALUES(?,?,?,?,?)",
                       [(cid, i, norm_ident(r.get(key, "")), r.get(key, ""), json.dumps(r)) for i, r in enumerate(rows)])
    summary = E.build(store)
    cat = catalogue_info(store, cid)
    audit = _audit(store, actor, "import_catalogue", {"catalogue": cid, "filename": cat["filename"], "rows": len(rows),
                                                      "matched_rows": cat["matched_rows"],
                                                      "linked_images": cat["linked_images"]})
    return {"audit": audit, "catalogue": cat, "build": summary}


def catalogue_info(store: Store, cid: int) -> dict:
    row = store.db.execute("SELECT id, filename, imported_at, actor, key_column, columns, facet_columns, rows, "
                           "matched_rows, linked_images, deleted_at FROM catalogues WHERE id=?", (cid,)).fetchone()
    if not row:
        raise CurationError("Catalogue not found.")
    d = dict(zip(("id", "filename", "imported_at", "actor", "key_column", "columns", "facet_columns", "rows",
                  "matched_rows", "linked_images", "deleted_at"), row))
    d["columns"], d["facet_columns"] = json.loads(d["columns"]), json.loads(d["facet_columns"])
    d["facet_types"] = {c: E.catalogue_type(c) for c in d["facet_columns"]}
    return d


def catalogues(store: Store) -> list[dict]:
    E.ensure_schema(store)
    return [catalogue_info(store, r[0]) for r in store.db.execute(
        "SELECT id FROM catalogues WHERE deleted_at IS NULL ORDER BY id DESC")]


def unmatched_rows(store: Store, cid: int, limit: int = 200) -> list[dict]:
    """Catalogue rows whose key appears on no image (kept, listed so they can be checked)."""
    keys = [r[0] for r in store.db.execute("SELECT key FROM entities WHERE type='identifier'")]
    exact, suffix = E._ident_index(keys)
    out = []
    for raw, row in store.db.execute("SELECT raw_key, row FROM catalogue_rows WHERE catalogue_id=? ORDER BY row_no", (cid,)):
        k = norm_ident(raw)
        if not (k in exact or k in suffix):
            out.append({"key": raw, "row": json.loads(row)})
            if len(out) >= limit:
                break
    return out


def set_catalogue_columns(store: Store, cid: int, facet_columns: list[str], actor: str | None) -> dict:
    """Change which catalogue columns become filters. Every column stays searchable either way."""
    actor, cat = _actor(actor), catalogue_info(store, cid)
    if cat["deleted_at"]:
        raise CurationError("This catalogue was removed.")
    cols = [c for c in dict.fromkeys(facet_columns) if c in cat["columns"] and c != cat["key_column"]]
    if cols == cat["facet_columns"]:
        raise CurationError("Nothing changed.")
    with store.lock, store.db:
        store.db.execute("UPDATE catalogues SET facet_columns=? WHERE id=?", (json.dumps(cols), cid))
    E.build(store)
    audit = _audit(store, actor, "catalogue_columns", {"catalogue": cid, "filename": cat["filename"],
                                                       "before": cat["facet_columns"], "after": cols})
    return {"audit": audit, "catalogue": catalogue_info(store, cid)}


def remove_catalogue(store: Store, cid: int, actor: str | None) -> dict:
    actor = _actor(actor)
    cat = catalogue_info(store, cid)
    if cat["deleted_at"]:
        raise CurationError("This catalogue was already removed.")
    with store.lock, store.db:
        store.db.execute("UPDATE catalogues SET deleted_at=? WHERE id=?", (_now(), cid))  # kept, so it can be undone
    E.build(store)
    return {"audit": _audit(store, actor, "remove_catalogue", {"catalogue": cid, "filename": cat["filename"]})}


# ----------------------------------------------------------------- review queue
PENDING = E.PENDING


def review_groups(store: Store) -> list[dict]:
    """Entities with facts that the system inferred and nobody has checked yet."""
    E.ensure(store)
    rows = store.db.execute(
        f"SELECT e.id, e.type, e.label, count(DISTINCT a.asset_id), sum(a.source = 'suggested'), avg(a.conf) "
        f"FROM asset_entities a JOIN entities e ON e.id = a.entity_id WHERE {PENDING} GROUP BY e.id "
        "ORDER BY count(DISTINCT a.asset_id) DESC, e.label").fetchall()
    return [{"id": i, "type": t, "label": lab, "pending": n, "suggested": s or 0, "avg_conf": round(c or 0, 3)}
            for i, t, lab, n, s, c in rows]


def review_items(store: Store, eid: int, limit: int = 120) -> dict:
    """Unchecked facts for one entity, least certain first (the ones a person's answer helps most)."""
    E.ensure(store)
    ent = _entity(store, eid)
    rows = store.db.execute(
        f"SELECT a.asset_id, a.source, a.conf, a.evidence FROM asset_entities a WHERE a.entity_id=? AND {PENDING} "
        "ORDER BY abs(a.conf - 0.5), a.asset_id", (eid,)).fetchall()
    by: dict[int, dict] = {}
    for aid, src, conf, ev in rows:
        d = by.setdefault(aid, {"id": aid, "conf": conf, "evidence": []})
        d["evidence"].append({"source": src, "conf": conf, "evidence": ev})
    items = list(by.values())[:limit]
    sums = store.summaries([i["id"] for i in items])
    examples = [r[0] for r in store.db.execute(
        f"SELECT DISTINCT a.asset_id FROM asset_entities a WHERE a.entity_id=? AND {E.good()} "
        "ORDER BY (a.source = 'manual') DESC, a.conf DESC LIMIT 6", (eid,))]
    return {"entity": ent, "total": len(by), "examples": examples,
            "items": [i | {"filename": sums[i["id"]]["filename"], "path": sums[i["id"]]["relative_path"],
                           "date": sums[i["id"]]["date"]} for i in items]}


def review_images(store: Store, offset: int = 0, limit: int = 40) -> dict:
    """Images with unchecked facts, most unchecked first, each with those facts (to go through image by image)."""
    E.ensure(store)
    db = store.db
    total = db.execute(f"SELECT count(DISTINCT a.asset_id) FROM asset_entities a WHERE {PENDING}").fetchone()[0]
    aids = [r[0] for r in db.execute(
        f"SELECT a.asset_id FROM asset_entities a WHERE {PENDING} GROUP BY a.asset_id "
        "ORDER BY count(DISTINCT a.entity_id) DESC, a.asset_id LIMIT ? OFFSET ?", (limit, offset))]
    facts: dict[int, dict[int, dict]] = {a: {} for a in aids}
    for aid, eid, typ, label, src, conf, ev in db.execute(
            f"SELECT a.asset_id, e.id, e.type, e.label, a.source, a.conf, a.evidence FROM asset_entities a "
            f"JOIN entities e ON e.id = a.entity_id WHERE {PENDING} AND a.asset_id IN (SELECT value FROM json_each(?)) "
            "ORDER BY a.conf DESC", (json.dumps(aids),)):
        facts[aid].setdefault(eid, {"id": eid, "type": typ, "label": label, "source": src, "conf": conf,
                                    "evidence": ev})
    sums = store.summaries(aids)
    return {"total": total, "offset": offset,
            "items": [{"id": a, "filename": sums[a]["filename"], "path": sums[a]["relative_path"],
                       "date": sums[a]["date"], "facts": list(facts[a].values())} for a in aids]}


# ----------------------------------------------------------------- export
def export_csv(store: Store, people_only: bool = False) -> str:
    """Facts that count, one row per image and fact (or only what people added, confirmed or removed)."""
    E.ensure(store)
    db = store.db
    out = io.StringIO()
    w = csv.writer(out)
    kind_names = dict(db.execute("SELECT type, label FROM kinds WHERE label IS NOT NULL"))
    if people_only:
        w.writerow(["path", "kind", "value", "change", "by", "when"])
        rows = db.execute(
            "SELECT s.path, e.type, e.label, 'added', a.evidence, '' FROM asset_entities a "
            "JOIN entities e ON e.id = a.entity_id JOIN assets s ON s.id = a.asset_id WHERE a.source = 'manual' "
            "UNION ALL SELECT s.path, e.type, e.label, 'removed', r.actor, r.at FROM rejections r "
            "JOIN entities e ON e.id = r.entity_id JOIN assets s ON s.id = r.asset_id ORDER BY 1, 2, 3").fetchall()
        for path, typ, label, change, by, at in rows:
            if change == "added":  # evidence reads 'added by Asha on 2026-12-17'
                m = re.match(r"(\w+) by (.*) on (\S+)$", by or "")
                change, by, at = (m[1], m[2], m[3]) if m else ("added", by, "")
            w.writerow([path, kind_names.get(typ, typ), label, change, by, at])
    else:
        w.writerow(["path", "kind", "value", "source", "confidence"])
        for row in db.execute(f"SELECT s.path, e.type, e.label, a.source, a.conf FROM asset_entities a "
                              f"JOIN entities e ON e.id = a.entity_id JOIN assets s ON s.id = a.asset_id "
                              f"WHERE {E.good()} ORDER BY 1, 2, 3"):
            w.writerow([row[0], kind_names.get(row[1], row[1]), row[2], row[3], round(row[4], 3)])
    return out.getvalue()


# ----------------------------------------------------------------- audit log and undo
def history(store: Store, limit: int = 200, offset: int = 0) -> list[dict]:
    E.ensure_schema(store)
    out = []
    for i, at, actor, action, detail, undone_by in store.db.execute(
            "SELECT id, at, actor, action, detail, undone_by FROM audit ORDER BY id DESC LIMIT ? OFFSET ?",
            (limit, offset)):
        out.append({"id": i, "at": at, "actor": actor, "action": action, "detail": json.loads(detail),
                    "undone_by": undone_by})
    return out


def undo(store: Store, audit_id: int, actor: str | None) -> dict:
    actor = _actor(actor)
    row = store.db.execute("SELECT action, detail, undone_by FROM audit WHERE id=?", (audit_id,)).fetchone()
    if not row:
        raise CurationError("That change is not in the history.")
    action, d, undone = row[0], json.loads(row[1]), row[2]
    if undone:
        raise CurationError("That change was already undone.")
    if action == "undo":
        raise CurationError("An undo cannot itself be undone. Make the change again instead.")
    db = store.db
    eids, aids = [], []
    if action in ("add", "confirm"):
        eid = d["entity"]["id"]
        exists = db.execute("SELECT 1 FROM entities WHERE id=?", (eid,)).fetchone()
        if not exists:
            raise CurationError("That entity was merged or removed since, so this change cannot be undone on its own.")
        with store.lock, db:
            for aid in d["assets"]:
                db.execute("DELETE FROM asset_entities WHERE asset_id=? AND entity_id=? AND source='manual'", (aid, eid))
            for r in d.get("lifted", []):
                db.execute("INSERT OR IGNORE INTO rejections VALUES(?,?,?,?)", (r["asset"], eid, r["actor"], r["at"]))
            if d.get("created") and not db.execute("SELECT 1 FROM asset_entities WHERE entity_id=?", (eid,)).fetchone():
                db.execute("DELETE FROM entities WHERE id=?", (eid,))
            elif d.get("unhid"):
                db.execute("INSERT OR IGNORE INTO hidden VALUES(?,?,?)", (eid, d["unhid"]["actor"], d["unhid"]["at"]))
        eids, aids = [eid], d["assets"] + [r["asset"] for r in d.get("lifted", [])]
        if d.get("unhid"):
            _refresh_hidden(store, [eid])
    elif action == "reject":
        eid = d["entity"]["id"]
        if not db.execute("SELECT 1 FROM entities WHERE id=?", (eid,)).fetchone():
            raise CurationError("That entity was merged or removed since, so this change cannot be undone on its own.")
        with store.lock, db:
            for aid in d["assets"]:
                db.execute("DELETE FROM rejections WHERE asset_id=? AND entity_id=?", (aid, eid))
            for r in d.get("removed_manual", []):
                db.execute("INSERT OR IGNORE INTO asset_entities VALUES(?,?,?,?,?)",
                           (r["asset"], eid, "manual", r["conf"], r["evidence"]))
        eids, aids = [eid], d["assets"] + [r["asset"] for r in d.get("removed_manual", [])]
    elif action == "rename":
        eid = d["entity"]["id"]
        with store.lock, db:
            db.execute("UPDATE entities SET label=?, pinned=? WHERE id=?", (d["before"], d["before_pinned"] or 0, eid))
        aids = [r[0] for r in db.execute("SELECT DISTINCT asset_id FROM asset_entities WHERE entity_id=?", (eid,))]
    elif action == "merge":
        a, into = d["entity"], d["into"]
        with store.lock, db:
            db.execute("DELETE FROM merges WHERE type=? AND key=? AND into_id=?", (a["type"], a["key"], into["id"]))
            for k in d.get("earlier_keys", []):
                db.execute("DELETE FROM merges WHERE type=? AND key=? AND into_id=?", (a["type"], k, into["id"]))
            if not db.execute("SELECT 1 FROM entities WHERE type=? AND key=?", (a["type"], a["key"])).fetchone():
                db.execute("INSERT INTO entities(id, type, key, label, pinned) VALUES(?,?,?,?,?)",
                           (a["id"], a["type"], a["key"], a["label"], a["pinned"] or 0))
            for k in d.get("earlier_keys", []):  # keys that had been merged into the undone entity go back to it
                db.execute("INSERT OR REPLACE INTO merges VALUES(?,?,?,?,?)", (a["type"], k, a["id"], actor, _now()))
            for r in d.get("manual", []):
                db.execute("DELETE FROM asset_entities WHERE asset_id=? AND entity_id=? AND source='manual'",
                           (r["asset"], into["id"]))
                db.execute("INSERT OR IGNORE INTO asset_entities VALUES(?,?,?,?,?)",
                           (r["asset"], a["id"], "manual", r["conf"], r["evidence"]))
            for r in d.get("rejected", []):
                db.execute("DELETE FROM rejections WHERE asset_id=? AND entity_id=?", (r["asset"], into["id"]))
                db.execute("INSERT OR IGNORE INTO rejections VALUES(?,?,?,?)", (r["asset"], a["id"], r["actor"], r["at"]))
        E.build(store)  # extracted facts for the separated key go back to their own entity
        eids = [a["id"], into["id"]]
        aids = [r["asset"] for r in d.get("manual", []) + d.get("rejected", [])]
    elif action in ("hide", "unhide"):
        eid = d["entity"]["id"]
        if not db.execute("SELECT 1 FROM entities WHERE id=?", (eid,)).fetchone():
            raise CurationError("That entity was merged or removed since, so this change cannot be undone on its own.")
        with store.lock, db:
            if action == "hide":
                db.execute("DELETE FROM hidden WHERE entity_id=?", (eid,))
            else:
                db.execute("INSERT OR IGNORE INTO hidden VALUES(?,?,?)", (eid, d["before"]["actor"], d["before"]["at"]))
        _refresh_hidden(store, [eid])
    elif action == "kind":
        b = d["before"]
        _set_kind(store, d["type"], b["label"], b["hidden"], actor)
        if b["hidden"] != d["after"]["hidden"]:
            _refresh_hidden(store, [r[0] for r in db.execute("SELECT id FROM entities WHERE type=?", (d["type"],))])
    elif action == "catalogue_columns":
        with store.lock, db:
            db.execute("UPDATE catalogues SET facet_columns=? WHERE id=?", (json.dumps(d["before"]), d["catalogue"]))
        E.build(store)
    elif action in ("import_catalogue", "remove_catalogue"):
        with store.lock, db:
            db.execute("UPDATE catalogues SET deleted_at=? WHERE id=?",
                       (_now() if action == "import_catalogue" else None, d["catalogue"]))
        E.build(store)
    else:
        raise CurationError(f"Undo is not available for '{action}'.")
    new = _audit(store, actor, "undo", {"undid": audit_id, "action": action,
                                        "summary": d.get("entity") or d.get("filename") or d.get("type")})
    with store.lock, db:
        db.execute("UPDATE audit SET undone_by=? WHERE id=?", (new, audit_id))
    _after(store, eids, sorted(set(aids)))
    return {"audit": new}
