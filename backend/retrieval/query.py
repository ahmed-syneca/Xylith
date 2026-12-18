"""Query parsing (rules + editable tables + learned vocabulary) and hybrid retrieval."""

from __future__ import annotations

import json
import re
import time
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .embed import Embedder, get_embedder
from .extract import colour_table
from .store import Store
from .text import MONTHS, easter, fold_ident, identifiers, month_range, norm_ident, raw_tokens, word_tokens

_DATA = Path(__file__).with_name("data")
RRF_K = 60


@lru_cache(maxsize=1)
def calendar() -> dict:
    return json.loads((_DATA / "calendar.json").read_text())


def _event_window(name: str, spec: dict, year: int) -> tuple[date, date] | None:
    if "dates" in spec:
        d = spec["dates"].get(str(year))
        if not d:
            return None
        day = date.fromisoformat(d)
    elif "fixed" in spec:
        m, dd = map(int, spec["fixed"].split("-"))
        day = date(year, m, dd)
    elif spec.get("rule") == "easter":
        day = easter(year)
    elif spec.get("rule") == "black_friday":
        nov1 = date(year, 11, 1)
        day = nov1 + timedelta(days=(3 - nov1.weekday()) % 7 + 21 + 1)
    else:
        return None
    return day - timedelta(days=spec.get("before", 14)), day + timedelta(days=spec.get("after", 3))


def parse(q: str, years_in_data: tuple[int, int] = (1990, 2100)) -> dict[str, Any]:
    """Split a free-text query into date windows, colours, identifiers and content words.
    Nothing typed is thrown away: every token also stays available to the keyword channel."""
    cal = calendar()
    text = " " + q.lower().strip() + " "
    windows: list[tuple[date, date]] = []
    notes: list[str] = []
    consumed: list[str] = []

    years = [int(y) for y in re.findall(r"(?<!\d)((?:19|20)\d\d)(?!\d)", text)]
    span_years = years or list(range(years_in_data[0], years_in_data[1] + 1))

    for m in re.finditer(r"(?<!\d)((?:19|20)\d\d)-(0[1-9]|1[0-2])-([0-3]\d)(?!\d)", text):
        try:
            d = date(int(m[1]), int(m[2]), int(m[3]))
            windows.append((d, d)); consumed.append(m[0]); notes.append(f"date {d}")
        except ValueError:
            pass
    for name, spec in sorted(cal["events"].items(), key=lambda x: -len(x[0])):
        if re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", text):
            ws = [w for y in span_years if (w := _event_window(name, spec, y))]
            if ws:
                windows += ws; consumed.append(name); notes.append(f"event {name} -> {len(ws)} window(s)")
    for name, months in {**cal["seasons"], **cal["quarters"]}.items():
        if re.search(rf"(?<![a-z]){name}(?![a-z])", text):
            for y in span_years:
                for mth in months:
                    yy = y + 1 if (name == "winter" and mth <= 2) else y
                    windows.append(month_range(yy, mth))
            consumed.append(name); notes.append(f"season/quarter {name}")
    for name, mth in MONTHS.items():
        if len(name) >= 3 and re.search(rf"(?<![a-z]){name}(?![a-z])", text) and \
                not any(name in c for c in consumed):
            windows += [month_range(y, mth) for y in span_years]
            consumed.append(name); notes.append(f"month {name}")
    if years and not windows:
        windows = [(date(y, 1, 1), date(y, 12, 31)) for y in years]
        notes.append(f"year {years}")
    elif years:  # windows were built per mentioned year already
        pass

    names, _, synonyms = colour_table()
    colour_words = set(names) | set(synonyms) | {"multicolored"}
    colours = []
    for tok in re.findall(r"[a-z]+", text):
        if tok in colour_words:
            colours.append(synonyms.get(tok, tok))

    # identifiers: anything with a digit, as typed (years too: '2012' may be a product number)
    ids = list(dict.fromkeys(identifiers(q)))
    raw_ids = [t for t in raw_tokens(q) if any(ch.isdigit() for ch in t)]

    content = text
    for c in consumed:
        content = re.sub(rf"(?<![a-z]){re.escape(c)}(?![a-z])", " ", content)
    content = re.sub(r"(?<!\d)(?:19|20)\d\d(?:-\d\d(?:-\d\d)?)?(?!\d)", " ", content)
    content = " ".join(content.split())
    return {"query": q, "windows": [(a.isoformat(), b.isoformat()) for a, b in windows], "colours": colours,
            "identifiers": ids, "raw_identifiers": raw_ids, "content": content, "notes": notes,
            "date_words": consumed}


def _fts_quote(tokens: list[str]) -> list[str]:
    return ['"' + t.replace('"', '""') + '"' for t in tokens if t]


class Searcher:
    def __init__(self, store: Store, embedder: Embedder | None = None):
        self.store, self.embedder = store, embedder or get_embedder()

    def _allowed(self, windows) -> set[int] | None:
        if not windows:
            return None
        clause = " OR ".join("(date BETWEEN ? AND ?)" for _ in windows)
        args = [x for w in windows for x in w]
        return {r[0] for r in self.store.db.execute(f"SELECT id FROM assets WHERE {clause}", args)}

    def search(self, q: str, limit: int = 20, explain: bool = True, use: set[str] | None = None,
               use_ocr: bool = True, weights: dict | None = None, restrict: set[int] | None = None) -> dict[str, Any]:
        """use: subset of {'keyword','ident','vector','tags','colour'} (all by default);
        use_ocr=False ignores text read from inside images (for ablations);
        restrict: only these asset ids may be returned (the filters chosen in the sidebar)."""
        use = use or {"keyword", "ident", "vector", "tags", "colour"}
        t0 = time.perf_counter()
        db = self.store.db
        yr = db.execute("SELECT min(substr(date,1,4)), max(substr(date,1,4)) FROM assets").fetchone()
        p = parse(q, (int(yr[0]), int(yr[1])) if yr and yr[0] else (1990, 2100))
        weights = dict(weights or self.store.setting("weights", {"keyword": 1.0, "ident": 3.0, "vector": 1.0,
                                                                 "tags": 0.5, "colour": 0.6}))
        weights.setdefault("keyword_any", 0.25 * weights.get("keyword", 1.0))
        weights.setdefault("ident_weak", 0.2)
        allowed = self._allowed(p["windows"])
        channels: dict[str, list[int]] = {}
        timings = {}

        # identifier channel: exact normalised match, then substring (trigram) match
        t = time.perf_counter()
        exact: list[int] = []
        if p["identifiers"] and "ident" in use:
            cols = "{ident ident_ocr}" if use_ocr else "ident"
            full = list(dict.fromkeys(norm_ident(t) for t in p["raw_identifiers"] if norm_ident(t)))
            parts = [x for x in p["identifiers"] if x not in full]

            def match(tokens):
                tokens = [t for t in tokens if t]
                if not tokens:
                    return []
                expr = f"{cols}: (" + " OR ".join(_fts_quote(tokens)) + ")"
                return [r[0] for r in db.execute("SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts) "
                                                 "LIMIT 500", (expr,))]

            exact = match(full)  # the whole identifier as typed, separators ignored (S-235 == S235)
            folded = match([fold_ident(x) for x in full])  # tolerant of OCR look-alikes (O/0, l/1, S/5 ...)
            sub = match(parts)   # its sub-parts (IMG_4821 -> 4821)
            sub = [a for a in folded if a not in exact] + sub
            # a number that was read as a year/date filters by date; it must not bypass that filter
            year_like = {norm_ident(t) for t in p["raw_identifiers"] if re.fullmatch(r"(19|20)\d\d", t)}
            if p["windows"] and year_like and set(full) <= year_like:
                exact = []
            for raw in p["raw_identifiers"]:
                if len(raw) >= 3:
                    tcols = "{raw raw_ocr}" if use_ocr else "raw"
                    sub += [r[0] for r in db.execute("SELECT rowid FROM tri WHERE tri MATCH ? LIMIT 500",
                                                     (f"{tcols}: " + _fts_quote([raw])[0],))]
            hits = list(dict.fromkeys(exact + sub))
            if p["windows"] and year_like and set(full) <= year_like:
                channels["ident_weak"] = hits  # only a year was typed: still searched as a number, weakly
            else:
                channels["ident"] = hits
        timings["ident"] = time.perf_counter() - t

        # keyword channel over every text field (porter-stemmed), AND-matches ranked before OR-matches
        t = time.perf_counter()
        toks = list(dict.fromkeys(word_tokens(p["content"])))
        if not toks and p["date_words"]:
            toks = list(dict.fromkeys(word_tokens(" ".join(p["date_words"]))))
        if toks and "keyword" in use:
            bm = "bm25(fts, 3.0, 1.5, 1.0, 1.0, 1.2, 2.0, 1.0)"
            cols = "{name folder meta ocr tags ident ident_ocr}" if use_ocr else "{name folder meta tags ident}"
            if "tags" not in use:
                cols = cols.replace(" tags", "")
            quoted = _fts_quote(toks)
            base = [r[0] for r in db.execute(f"SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY {bm} LIMIT 1000",
                                             (f"{cols}: (" + " AND ".join(quoted) + ")",))]
            # date/event words (e.g. 'diwali', 'summer') also match file names and text, never only the date
            either = quoted + _fts_quote([t for t in word_tokens(" ".join(p["date_words"])) if t not in toks])
            more = [r[0] for r in db.execute(f"SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY {bm} LIMIT 1000",
                                             (f"{cols}: (" + " OR ".join(either) + ")",))] \
                if len(either) > 1 else []
            channels["keyword"] = base                      # every query word present
            partial = [a for a in more if a not in set(base)]
            if partial:
                channels["keyword_any"] = partial           # some words present (weak evidence)
        timings["keyword"] = time.perf_counter() - t

        # vector channel: query text vs image vectors (restricted to the date window if any)
        t = time.perf_counter()
        ids, V = self.store.matrix()
        vec_text = p["content"] or q
        unrestricted: list[int] = []
        if len(ids) and vec_text.strip() and "vector" in use:
            qv = self.embedder.texts([vec_text])[0]
            timings["encode"] = time.perf_counter() - t
            s = V @ qv
            if restrict is not None:
                s = np.where(np.isin(ids, list(restrict)), s, -np.inf)
            unrestricted = [int(ids[i]) for i in np.argsort(-s)[:300] if np.isfinite(s[i])]
            if allowed is not None:
                s = np.where(np.isin(ids, list(allowed)), s, -np.inf)
            top = np.argsort(-s)[:300]
            channels["vector"] = [int(ids[i]) for i in top if np.isfinite(s[i])]
        timings["vector"] = time.perf_counter() - t

        # learned-tag channel
        t = time.perf_counter()
        if toks and "tags" in use:
            hidden = (db.execute("SELECT 1 FROM sqlite_master WHERE name='hidden_ids'").fetchone()
                      and db.execute("SELECT 1 FROM hidden_ids LIMIT 1").fetchone())
            skip = ("AND NOT (source != 'manual' AND term IN (SELECT key FROM entities WHERE type='concept' "
                    "AND id IN (SELECT id FROM hidden_ids)))") if hidden else ""  # a person hid the word
            rows = db.execute(f"SELECT asset_id, sum(conf) c FROM tags WHERE term IN ({','.join('?' * len(toks))}) "
                              f"{skip} GROUP BY asset_id ORDER BY c DESC LIMIT 500", toks).fetchall()
            channels["tags"] = [r[0] for r in rows]
        timings["tags"] = time.perf_counter() - t

        # restrict to the date window; exact identifier hits are always kept
        relaxed = False
        if allowed is not None:
            filtered = {name: [a for a in lst if a in allowed or a in exact] for name, lst in channels.items()}
            if any(filtered.values()):
                channels = filtered
            else:  # nothing in the window: return the best matches anyway and say so
                relaxed = True
                if "vector" in channels and unrestricted:
                    channels["vector"] = unrestricted

        # sidebar filters apply to every channel, exact identifier hits included
        if restrict is not None:
            channels = {name: [a for a in lst if a in restrict] for name, lst in channels.items()}
            exact = [a for a in exact if a in restrict]

        # colour channel re-ranks the union of candidates by share of the requested colour
        if p["colours"] and "colour" in use:
            cand = set().union(*map(set, channels.values())) if channels else set()
            scored = []
            for aid, sm in self.store.summaries(list(cand)).items():
                share = sum(c["share"] for c in sm["colours"] if c["name"] in p["colours"])
                if share > 0:
                    scored.append((share, aid))
            channels["colour"] = [a for _, a in sorted(scored, reverse=True)]

        # weighted reciprocal-rank fusion
        fused: dict[int, float] = {}
        why: dict[int, dict[str, int]] = {}
        for name, lst in channels.items():
            w = weights.get(name, 1.0)
            for rank, aid in enumerate(lst, 1):
                bonus = 1.0
                if name == "ident" and aid in exact:
                    bonus = 2.0
                fused[aid] = fused.get(aid, 0.0) + bonus * w / (RRF_K + rank)
                why.setdefault(aid, {})[name] = rank
        ordered = sorted(fused, key=lambda a: -fused[a])

        # group exact/near duplicates under the first hit (never dropped)
        results, groups, seen_hash = [], {}, {}
        head = ordered[: limit * 5]
        sums = self.store.summaries(head)
        for aid in head:
            sm = sums[aid]
            key = sm["phash"]
            dup_of = None
            for h, owner in seen_hash.items():
                if bin(int(h, 16) ^ int(key, 16)).count("1") <= 4 or sm["sha256"] == groups[owner]["sha256"]:
                    dup_of = owner
                    break
            if dup_of is not None:
                groups[dup_of]["duplicates"].append(aid)
                continue
            if len(results) >= limit:
                continue
            seen_hash[key] = aid
            item = {"id": aid, "score": round(fused[aid], 5), "filename": sm["filename"],
                    "path": sm["relative_path"], "date": sm["date"], "sha256": sm["sha256"], "duplicates": []}
            if explain:
                item["matched_by"] = why[aid]
            groups[aid] = item
            results.append(item)
        return {"query": q, "parsed": p, "relaxed_date_filter": relaxed, "weights": weights,
                "results": results, "total_candidates": len(fused), "candidate_ids": ordered,
                "timing_ms": {k: round(1000 * v, 2) for k, v in timings.items()} |
                             {"total": round(1000 * (time.perf_counter() - t0), 2)}}

    def similar(self, aid: int, limit: int = 20) -> list[dict]:
        ids, V = self.store.matrix()
        i = int(np.where(ids == aid)[0][0])
        s = V @ V[i]
        top = [int(ids[j]) for j in np.argsort(-s)[: limit + 1] if ids[j] != aid][:limit]
        return [{"id": a, "score": float(s[np.where(ids == a)[0][0]])} for a in top]
