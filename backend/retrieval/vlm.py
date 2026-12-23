"""Object and colour labels from a vision model, stored as searchable tags.

Every other part of this package works without a model that names things; this step asks
the vision model (Mirage by default, LFM2.5-VL with VISION_BACKEND=lfm; see
services/vision_labeler.py) what each picture shows ("cap", "red") and saves the answer as
tags with source 'vlm'. Those tags feed the keyword index and the 'vlm' search channel.
Mirage alone decides: it names what it detects in its own words and picks the main thing
(no other model is involved, see MirageVisionLabeler.look).
It takes about 4-5 s an image on a free laptop CPU, so it is resumable: an image already
labelled by the current model is skipped, and a stopped run continues where it left off.
"""

from __future__ import annotations

import json
import time
from typing import Callable

from PIL import Image, ImageOps

from .store import Store
from .text import word_tokens

SOURCE = "vlm"
# Everything else Mirage said (scene, object attributes, words it read, caption, regions, events) is
# searchable too, under its own source: by keyword, never in the strong 'vlm' channel, so "white
# background" cannot make a red cap match "white cap".
MORE_SOURCE = "vlm_more"

SCHEMA = """
CREATE TABLE IF NOT EXISTS vlm_labels(asset_id INTEGER PRIMARY KEY, object TEXT, color TEXT,
  model TEXT, labelled_at TEXT DEFAULT CURRENT_TIMESTAMP, object_conf REAL, color_conf REAL, names TEXT,
  detections TEXT, relations TEXT, text TEXT, caption TEXT, describe TEXT);
"""

# Words people search with for the same thing; saved as extra tags at lower confidence.
SYNONYMS = {
    "cap": ("hat",), "hat": ("cap",),
    "t-shirt": ("tee", "tshirt"), "shirt": ("top",), "blouse": ("top",),
    "pants": ("trousers",), "jeans": ("pants", "denim"),
    "sweater": ("jumper", "sweatshirt"), "hoodie": ("sweatshirt",),
    "sneaker": ("shoe", "sneakers"), "boot": ("shoe", "boots"), "sandal": ("shoe", "sandals"),
    "high heel": ("shoe", "heels"), "slipper": ("shoe", "slippers"), "shoe": ("shoes", "footwear"),
    "handbag": ("bag", "purse"), "backpack": ("bag",), "sunglasses": ("glasses",),
    "jewelry": ("jewellery",), "necklace": ("jewelry", "jewellery"), "earrings": ("jewelry", "jewellery"),
    "ring": ("jewelry", "jewellery"), "socks": ("sock",), "gloves": ("glove",),
    "gray": ("grey",), "multicolored": ("multicolour", "multicolor"),
    # names Mirage uses in its descriptions
    "baseball cap": ("cap", "hat"), "sari": ("saree",), "saree": ("sari",), "scarf": ("muffler", "stole"),
    "soccer jersey": ("jersey", "t-shirt"), "jersey": ("t-shirt",), "sneakers": ("shoe", "sneaker"),
}
# Answers the model is less sure of than this are not saved as tags.
MIN_CONFIDENCE = 0.2


def ensure_schema(store: Store) -> None:
    with store.lock, store.db:
        store.db.executescript(SCHEMA)
        cols = {r[1] for r in store.db.execute("PRAGMA table_info(vlm_labels)")}
        for col, kind in (("object_conf", "REAL"), ("color_conf", "REAL"), ("names", "TEXT"), ("detections", "TEXT"),
                          ("relations", "TEXT"), ("text", "TEXT"), ("caption", "TEXT"), ("describe", "TEXT")):  # older tables
            if col not in cols:
                store.db.execute(f"ALTER TABLE vlm_labels ADD COLUMN {col} {kind}")


def terms_for(label: str | None) -> list[str]:
    """Search terms for one label: its words (single letters dropped) and the label's synonyms."""
    if not label:
        return []
    words = [w for w in word_tokens(label) if len(w) > 1]
    for alt in SYNONYMS.get(label, ()):
        words += [w for w in word_tokens(alt) if len(w) > 1]
    return list(dict.fromkeys(words))


def _tag_rows(aid: int, obj: str | None, color: str | None, obj_conf: float = 1.0, color_conf: float = 1.0,
              names: list[tuple[str, float]] = ()) -> list[tuple[int, str, float, str]]:
    """Tags for one image: the object and colour (plus synonyms at lower confidence), and the other
    things the model named in its description (e.g. 'baseball cap', 'sari') at lower confidence."""
    rows: dict[str, float] = {}
    labels = [(obj, obj_conf), (color, 0.9 * color_conf)] + [(n, 0.8 * c) for n, c in names if c >= MIN_CONFIDENCE]
    for label, conf in labels:
        conf = round(conf, 4)
        own = set(w for w in word_tokens(label or "") if len(w) > 1)
        for term in terms_for(label):
            rows[term] = max(rows.get(term, 0.0), conf if term in own else round(0.8 * conf, 2))
    return [(aid, term, conf, SOURCE) for term, conf in rows.items()]


def reasoning_parts(reasoning: str | None) -> tuple[str | None, list[str]]:
    """Mirage's reasoning 'lang: en | red cap with white logo | caps are headwear ... | ...' as
    (caption, the other notes). The caption is what it saw; the notes are general knowledge."""
    parts = [x.strip() for x in (reasoning or "").split("|") if x.strip()]
    parts = [x for x in parts if not x.lower().startswith("lang:")]
    return (parts[0] if parts else None), parts[1:]


def _strings(value) -> list[str]:
    """Every string inside a value Mirage returned (dicts, lists, nested), keys left out."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [x for v in value.values() for x in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in _strings(v)]
    return []


def _more_tag_rows(aid: int, found: dict) -> list[tuple[int, str, float, str]]:
    """Searchable words from everything else Mirage said, each at the confidence it came with."""
    scene = found.get("describe") or {}
    rows: dict[str, float] = {}

    def add(text, conf):
        for w in word_tokens(text or ""):
            if len(w) > 1:
                rows[w] = max(rows.get(w, 0.0), round(conf, 4))

    for t in found.get("text") or []:              # words printed in the picture
        add(t["text"], t["score"])
    for d in found.get("detections") or []:        # 'purple and white sari', 'standing', 'stylized'
        for v in _strings(d.get("attributes")):
            add(v, 0.7 * d["score"])
        add(d.get("position"), 0.3 * d["score"])
    for v in _strings(scene.get("scene")):         # 'white' background, 'product photography'
        add(v, 0.5)
    for v in _strings(scene.get("regions")) + _strings(scene.get("events")):
        add(v, 0.5)
    add(reasoning_parts(scene.get("reasoning"))[0], 0.5)  # the caption, not the general notes
    return [(aid, w, c, MORE_SOURCE) for w, c in rows.items()]


def pending(store: Store, model: str) -> list[tuple[int, str]]:
    """(asset id, path) of every image the current model has not labelled yet, or labelled before its
    whole description was kept."""
    ensure_schema(store)
    return store.db.execute(
        "SELECT a.id, a.path FROM assets a LEFT JOIN vlm_labels v ON v.asset_id = a.id AND v.model = ? "
        "WHERE v.asset_id IS NULL OR (v.describe IS NULL AND v.model LIKE '%mirage%') ORDER BY a.id",
        (model,)).fetchall()


def _has_doc_info(store: Store) -> bool:
    return bool(store.db.execute("SELECT 1 FROM sqlite_master WHERE name='doc_info'").fetchone())


def label_assets(store: Store, progress: Callable[[dict], None] | None = None,
                 should_stop: Callable[[], bool] | None = None, refresh_every: int = 16) -> dict:
    """Ask the vision model for the object and colour of every image not yet labelled by it.
    A file that cannot be read or labelled is reported and retried on the next run."""
    from services.vision_labeler import MODEL_NAME, OBJECT_LABELS, get_labeler

    todo = pending(store, MODEL_NAME)
    stats = {"model": MODEL_NAME, "todo": len(todo), "done": 0, "labelled": 0, "no_object": 0,
             "failed": [], "elapsed": 0.0}
    if not todo:
        return stats
    labeler = get_labeler()
    t_start, unrefreshed = time.time(), []

    def report():
        if progress:
            progress({"done": stats["done"], "todo": stats["todo"], "labelled": stats["labelled"],
                      "failed_count": len(stats["failed"]), "elapsed": round(time.time() - t_start, 1)})

    report()
    for aid, path in todo:
        if should_stop and should_stop():
            stats["stopped"] = True
            break
        try:
            with Image.open(path) as im:
                image = ImageOps.exif_transpose(im).convert("RGB")
            # Mirage alone names the object from what it detects; LFM needs a list to choose from
            found = labeler.look(image) if labeler.tag == "mirage" else labeler.look(image, OBJECT_LABELS)
            # (documents are read separately and more carefully: documents.read_documents)
            obj, obj_conf, color, color_conf = (found["object"], found["object_conf"],
                                                found["color"], found["color_conf"])
            names = found.get("names", [])
            detections = found.get("detections", [])
            # Detected parts (logo, collar, zipper...) are searchable too, below whole objects.
            names = names + [(d["name"], 0.6 * d["score"]) for d in detections
                             if d["kind"] == "part" and d["score"] >= 0.3]
            if obj_conf < MIN_CONFIDENCE:
                obj = None
            if color_conf < MIN_CONFIDENCE:
                color = None
        except Exception as exc:  # reported; the image is tried again next run
            stats["failed"].append({"path": path, "error": f"{type(exc).__name__}: {exc}"})
        else:
            with store.lock, store.db:
                store.db.execute("DELETE FROM tags WHERE asset_id = ? AND source IN (?, ?)",
                                 (aid, SOURCE, MORE_SOURCE))
                store.db.executemany("INSERT OR REPLACE INTO tags VALUES(?,?,?,?)",
                                     _tag_rows(aid, obj, color, obj_conf, color_conf, names) + _more_tag_rows(aid, found))
                # Mirage's whole answer is kept; outlines live in detections, so not stored twice
                describe = found.get("describe")
                if describe is not None:
                    describe = {**describe, "objects": [{k: v for k, v in o.items() if k != "mask"}
                                                        for o in describe.get("objects") or []]}
                store.db.execute("INSERT OR REPLACE INTO vlm_labels(asset_id, object, color, model, object_conf, "
                                 "color_conf, names, detections, relations, text, caption, describe) "
                                 "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                                 (aid, obj, color, MODEL_NAME, obj_conf, color_conf, json.dumps(names),
                                  json.dumps(detections), json.dumps(found.get("relations", [])),
                                  json.dumps(found.get("text", [])),
                                  reasoning_parts((describe or {}).get("reasoning"))[0],
                                  json.dumps(describe) if describe is not None else None))
                if _has_doc_info(store):  # read again with the new text (inside the same short write)
                    store.db.execute("DELETE FROM doc_info WHERE asset_id=?", (aid,))
            stats["labelled"] += 1
            stats["no_object"] += obj is None
            unrefreshed.append(aid)
            if len(unrefreshed) >= refresh_every:  # new labels become searchable in small batches
                store.refresh_tag_text(unrefreshed)
                unrefreshed = []
        stats["done"] += 1
        report()
    store.refresh_tag_text(unrefreshed)
    try:  # documents among them: who is named in each, so a person's name finds their documents
        from .documents import index_pending
        stats["documents"] = index_pending(store)
    except Exception as exc:  # never fails the labelling itself
        stats["documents_error"] = f"{type(exc).__name__}: {exc}"
    stats["elapsed"] = round(time.time() - t_start, 1)
    stats["failed"] = stats["failed"][:500]
    return stats


def labels_for(store: Store, aid: int) -> dict | None:
    ensure_schema(store)
    keys = ("object", "color", "model", "labelled_at", "object_conf", "color_conf", "names", "detections", "relations",
            "text", "caption", "describe")
    row = store.db.execute(f"SELECT {', '.join(keys)} FROM vlm_labels WHERE asset_id = ?", (aid,)).fetchone()
    if not row:
        return None
    out = dict(zip(keys, row))
    out["names"] = [n for n, _ in json.loads(out["names"] or "[]")]
    for k in ("detections", "relations", "text"):
        out[k] = json.loads(out[k] or "[]")
    describe = json.loads(out["describe"]) if out["describe"] else {}
    out["describe"] = describe or None  # Mirage's whole answer, as it gave it
    out["scene"] = describe.get("scene") or {}
    out["regions"] = describe.get("regions") or []
    out["events"] = describe.get("events") or []
    out["notes"] = reasoning_parts(describe.get("reasoning"))[1]
    return out


# How much each kind of shared label counts towards "more like this".
SIMILAR_WEIGHTS = {"object": 3.0, "color": 2.0, "name": 1.0, "person": 0.5, "relation": 1.0}
PERSON_NAMES = {"person", "man", "woman", "boy", "girl", "child", "people"}


def _profile(obj, color, names, detections, relations) -> dict:
    """What Mirage saw in one image, as comparable sets of words."""
    dets = json.loads(detections or "[]")
    all_names = {n.lower() for n, _ in json.loads(names or "[]")} | {d["name"].lower() for d in dets if d.get("name")}
    # Mirage's notes on each thing ('pattern: stripes', 'sleeve: short', 'material: leather') count as shared traits
    all_names |= {f"{k.replace('_', ' ')}: {v}".lower() for d in dets if d.get("kind") != "person"
                  for k, v in (d.get("attributes") or {}).items() if k != "color" and isinstance(v, str) and v}
    if obj:
        all_names.discard(obj.lower())
    rels = set()
    for r in json.loads(relations or "[]"):
        try:
            rels.add((dets[r["subject"]]["name"].lower(), r["predicate"], dets[r["object"]]["name"].lower()))
        except (IndexError, KeyError, TypeError):
            continue
    return {"object": (obj or "").lower() or None, "color": (color or "").lower() or None,
            "names": all_names, "relations": rels}


def similar_by_labels(store: Store, aid: int, limit: int = 20) -> dict:
    """Images whose Mirage labels match this one's: same object, same colour, the same detected things
    and relations. Uses only what Mirage saved, so only labelled images can be compared or returned."""
    ensure_schema(store)
    cols = "object, color, names, detections, relations"
    row = store.db.execute(f"SELECT {cols} FROM vlm_labels WHERE asset_id = ?", (aid,)).fetchone()
    if not row:
        return {"labelled": False, "results": []}
    me = _profile(*row)
    terms = sorted({t for label in [me["object"], *me["names"]] if label for t in terms_for(label)})
    # candidates: anything sharing the object or one of the detected things (colour alone is too broad)
    cand = store.db.execute(
        f"SELECT asset_id, {cols} FROM vlm_labels WHERE asset_id != ? AND (object = ? OR asset_id IN "
        f"(SELECT asset_id FROM tags WHERE source = ? AND term IN (SELECT value FROM json_each(?))))",
        (aid, me["object"], SOURCE, json.dumps(terms))).fetchall()
    w = SIMILAR_WEIGHTS
    scored = []
    for other_id, *rest in cand:
        it = _profile(*rest)
        why, score = [], 0.0
        if me["object"] and it["object"] == me["object"]:
            score += w["object"]; why.append(me["object"])
        if me["color"] and it["color"] == me["color"]:
            score += w["color"]; why.append(me["color"])
        for n in sorted(me["names"] & it["names"]):
            score += w["person"] if n in PERSON_NAMES else w["name"]; why.append(n)
        for s, p, o in sorted(me["relations"] & it["relations"]):
            score += w["relation"]; why.append(f"{s} {p} {o}")
        if score <= 0:
            continue
        # prefer images that also differ in fewer ways
        extra = len(me["names"] ^ it["names"]) + (me["object"] != it["object"]) + (me["color"] != it["color"])
        scored.append((round(score / (1 + 0.15 * extra), 4), other_id, why))
    scored.sort(key=lambda x: (-x[0], x[1]))
    total = store.db.execute("SELECT COUNT(*) FROM vlm_labels").fetchone()[0]
    return {"labelled": True, "compared_with": total - 1,
            "results": [{"id": a, "score": s, "shared": why} for s, a, why in scored[:limit]]}
