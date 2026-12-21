"""Example queries generated from a collection's own learned data (works for any domain)."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date

from .query import _event_window, calendar
from .store import Store
from .text import raw_tokens


def examples(store: Store, max_per_kind: int = 2) -> list[dict]:
    db = store.db
    out: list[dict] = []
    n = store.count()
    if not n:
        return out
    import math

    vocab = db.execute("SELECT term, df, visual, kind, fields FROM vocab").fetchall()
    learned = store.setting("learn_summary") or {}
    grounded = learned.get("visually_grounded_share", 0)
    # concepts worth showing: recognised by the model AND common enough to be useful
    from .extract import colour_table

    cnames, _, csyn = colour_table()
    colour_words = set(cnames) | set(csyn)
    visual = [(t, df, v) for t, df, v, k, f in vocab if k == "visual" and df >= max(10, 0.01 * n)
              and len(t) >= 4 and t not in colour_words] if grounded >= 0.05 else []
    visual.sort(key=lambda x: -(x[2] * math.log(x[1])))

    def clean(t, f):  # real-looking words: from names/folders, or frequent confident OCR words
        fields = json.loads(f)
        return len(t) >= 5 and t.isalpha() and re.search(r"[aeiouy]", t) and \
            (fields.get("name", 0) + fields.get("folder", 0) > 0 or fields.get("ocr", 0) >= 0.05 * n)
    text_terms = [(t, df) for t, df, v, k, f in vocab if k == "text" and 0.03 * n <= df <= 0.4 * n and clean(t, f)
                  and t not in colour_words]
    text_terms.sort(key=lambda x: -x[1])
    good_terms = {t for t, _, _ in visual} | {t for t, _ in text_terms}

    def common_term(asset_ids):
        terms = Counter()
        for a in asset_ids[:400]:
            r = db.execute("SELECT name, ocr FROM fts WHERE rowid=?", (a,)).fetchone()
            if r:
                terms.update({t for t in (r[0] + " " + r[1]).split() if t in good_terms})
        return terms.most_common(1)[0][0] if terms else None
    rows = db.execute("SELECT id, summary FROM assets").fetchall()
    summ = {a: json.loads(s) for a, s in rows}

    def assets_with(term: str) -> list[int]:
        return [r[0] for r in db.execute("SELECT rowid FROM fts WHERE fts MATCH ? LIMIT 2000",
                                         (f'"{term}"',))]

    # 1. concepts the image model can see (works even for badly named files)
    for t, df, auc in visual[:max_per_kind + 1]:
        out.append({"query": t, "kind": "concept",
                    "why": f"'{t}' is part of this collection's own vocabulary and the image model recognises it "
                           f"(AUC {auc:.2f}); files without the word in their name are found by how they look."})

    # 2. colour + concept
    for t, df, _ in visual[:6]:
        ids = assets_with(t)
        colours = Counter()
        for a in ids:
            fg = [c["name"] for c in summ.get(a, {}).get("colours", []) if c["name"] not in ("white", "gray")
                  and c["share"] >= 0.2]
            if fg:
                colours[fg[0]] += 1
        if colours:
            c, cnt = colours.most_common(1)[0]
            if cnt >= 3:
                out.append({"query": f"{c} {t}", "kind": "colour",
                            "why": f"Colour words come from an editable colour table and are matched against each "
                                   f"image's measured dominant colours; {cnt} '{t}' images are mostly {c}."})
                if sum(e["kind"] == "colour" for e in out) >= max_per_kind:
                    break

    # 3. term + month/year (dates come from file metadata, never from labels)
    months = Counter(s["date"][:7] for s in summ.values() if s.get("date"))
    for ym, cnt in months.most_common(3):
        y, m = map(int, ym.split("-"))
        in_month = [a for a, s in summ.items() if (s.get("date") or "").startswith(ym)]
        t = common_term(in_month)
        if t:
            mname = date(y, m, 1).strftime("%B").lower()
            out.append({"query": f"{t} {mname} {y}", "kind": "date",
                        "why": f"'{mname} {y}' becomes a date window on each file's own date "
                               f"({cnt} files that month); '{t}' must also match."})
            break

    # 4. an event from the calendar that overlaps the collection's dates
    dates = sorted(s["date"] for s in summ.values() if s.get("date"))
    if dates:
        years = range(int(dates[0][:4]), int(dates[-1][:4]) + 1)
        best = None
        for name, spec in calendar()["events"].items():
            if " " in name and name.replace(" ", "") in calendar()["events"]:
                continue
            for y in years:
                w = _event_window(name, spec, y)
                if not w:
                    continue
                hits = sum(w[0].isoformat() <= d <= w[1].isoformat() for d in dates)
                if hits >= 5 and (best is None or hits > best[2]):
                    best = (name, y, hits, w)
        if best:
            name, y, hits, w = best
            inside = [a for a, s in summ.items() if w[0].isoformat() <= (s.get("date") or "") <= w[1].isoformat()]
            t = common_term(inside) or ""
            out.append({"query": f"{name} {y} {t}".strip(), "kind": "event",
                        "why": f"'{name} {y}' is looked up in the editable event calendar "
                               f"({w[0]:%d %b} – {w[1]:%d %b %Y}); {hits} files fall in that window."})

    # 5. exact identifiers (part / drawing / product numbers), as written in names or inside images
    seen = set()
    cands = []
    for a, rec in db.execute("SELECT id, record FROM assets ORDER BY id LIMIT 400"):
        r = json.loads(rec)
        name_ids = [t for t in raw_tokens(r["raw"]["file"]["filename"].rsplit(".", 1)[0])
                    if re.search(r"\d", t) and re.search(r"[A-Za-z]", t) and len(t) >= 4]
        ocr_ids = [w["text"] for w in r["derived"].get("ocr", {}).get("words", [])
                   if w["conf"] >= 85 and re.fullmatch(r"[A-Z]{1,4}-?\d{2,6}[A-Za-z0-9/-]*", w["text"])]
        for t, src in [(x, "inside the image (OCR)") for x in ocr_ids] + [(x, "in the file name") for x in name_ids]:
            if t.upper() not in seen:
                seen.add(t.upper())
                cands.append((t, src))
    for t, src in cands:
        hits = db.execute("SELECT count(*) FROM fts WHERE fts MATCH ?",
                          ('{ident ident_ocr}: "' + re.sub(r"[^0-9a-z]", "", t.lower()) + '"',)).fetchone()[0]
        if 1 <= hits <= 3:
            out.append({"query": t, "kind": "number",
                        "why": f"An identifier read {src}. Typed with or without separators it matches "
                               f"exactly ({hits} file{'s' if hits > 1 else ''}); OCR look-alikes like O/0 are tolerated."})
            if sum(e["kind"] == "number" for e in out) >= max_per_kind:
                break
    nums = [e for e in out if e["kind"] == "number"]
    if nums:
        digits = re.findall(r"\d{3,}", nums[0]["query"])
        if digits:
            out.append({"query": digits[0], "kind": "number",
                        "why": "Just part of a number also works: sub-parts and substrings of every identifier "
                               "are indexed, so nothing typed is ignored."})

    # 6. a plain text term (metadata / OCR word that is not visual)
    for t, df in text_terms[:2]:
        out.append({"query": t, "kind": "text",
                    "why": f"'{t}' appears in names or inside {df} images; keyword search covers file names, "
                           f"folders, every metadata field and all OCR text."})
    return out
