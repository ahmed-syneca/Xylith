"""Lossless tokenisation and date parsing shared by ingest and query."""

from __future__ import annotations

import re
from datetime import date, timedelta

_SPLIT = re.compile(r"[^0-9A-Za-zÀ-￿]+")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_ALNUM_BOUNDARY = re.compile(r"(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])")
_RAW_TOKEN = re.compile(r"[^\s,;:()\[\]{}<>\"']+")


def raw_tokens(text: str) -> list[str]:
    """Whitespace/punctuation-delimited tokens exactly as written (e.g. S-235, HSS8x8x1/2)."""
    return [t.strip(".") for t in _RAW_TOKEN.findall(text or "") if t.strip(".")]


def word_tokens(text: str) -> list[str]:
    """Searchable word forms. Keeps every piece: 'RedSilkSaree_IMG4821' ->
    red silk saree img 4821 img4821 redsilksaree_img4821 ... (lower-cased)."""
    out: list[str] = []
    for raw in raw_tokens(text):
        parts = [p for p in _SPLIT.split(raw) if p]
        pieces = []
        for p in parts:
            for q in _CAMEL.split(p):
                pieces += [x for x in _ALNUM_BOUNDARY.split(q) if x]
        forms = [x.lower() for x in pieces] + [p.lower() for p in parts] + ["".join(parts).lower()]
        seen = set()
        out += [f for f in forms if f and not (f in seen or seen.add(f))]
    return out


def identifiers(text: str) -> list[str]:
    """Normalised forms of every token that contains a digit (part/drawing/SKU numbers).
    'S-235' -> 's235', 'HSS8x8x1/2' -> 'hss8x8x12'. Pure numbers are kept too."""
    ids = []
    for raw in raw_tokens(text):
        if any(ch.isdigit() for ch in raw):
            norm = re.sub(r"[^0-9a-z]", "", raw.lower())
            if norm:
                ids.append(norm)
            for p in _SPLIT.split(raw):  # sub-parts with digits: 'IMG_4821' -> '4821'
                p = p.lower()
                if p and any(ch.isdigit() for ch in p) and p != norm:
                    ids.append(p)
    return ids


_FOLD = str.maketrans({"o": "0", "i": "1", "l": "1", "s": "5", "b": "8", "z": "2", "g": "9", "q": "0"})


def fold_ident(norm: str) -> str:
    """Collapse characters OCR commonly confuses (O/0, I/l/1, S/5, B/8, Z/2) so 'W1Ox33' == 'W10x33'."""
    return "~" + norm.translate(_FOLD)


def norm_ident(text: str) -> str:
    return re.sub(r"[^0-9a-z]", "", text.lower())


# ----------------------------------------------------------------- dates
MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"])}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})
MONTHS["sept"] = 9

_ISO = re.compile(r"(?<!\d)((?:19|20)\d\d)[-_./]?(0[1-9]|1[0-2])[-_./]?(0[1-9]|[12]\d|3[01])(?!\d)")
_DMY = re.compile(r"(?<!\d)(0?[1-9]|[12]\d|3[01])[/.-](0?[1-9]|1[0-2])[/.-]((?:19|20)\d\d)(?!\d)")
_YM = re.compile(r"(?<!\d)((?:19|20)\d\d)[-_./](0[1-9]|1[0-2])(?![\d])")


def dates_in(text: str) -> list[str]:
    """Every full calendar date found in free text, as ISO strings (order kept, duplicates kept)."""
    found = []
    for m in _ISO.finditer(text or ""):
        try:
            found.append(date(int(m[1]), int(m[2]), int(m[3])).isoformat())
        except ValueError:
            pass
    for m in _DMY.finditer(text or ""):
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        for d_, m_ in ((b, a), (a, b)) if a <= 12 else ((a, b),):  # ambiguous: keep both readings
            try:
                found.append(date(y, m_, d_).isoformat())
            except ValueError:
                pass
    return found


def month_range(y: int, m: int) -> tuple[date, date]:
    start = date(y, m, 1)
    end = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    return start, end


def easter(y: int) -> date:  # anonymous Gregorian algorithm
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    return date(y, month, ((h + l - 7 * m + 114) % 31) + 1)
