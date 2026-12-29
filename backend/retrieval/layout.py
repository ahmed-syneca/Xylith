"""Tables rebuilt from where each piece of text sits on the page.

PaddleOCR's detector (lineocr.read_page) gives every table cell its own box. Cells at the same height
make a row. A run of short headings side by side ("Date | CPT | Description | Charges") starts a table;
its width is the width of those headings, so text beside the table (a notes column, a title block) is
left out even when it sits at the same height. Rows below fill the columns until a "Label:", a long gap
or a row with nothing under the headings. A cell printed on two lines ("2026-05-1" over "3", "M. Rossi"
over "(P.E.)") is joined back into one cell instead of making a second row.
Tables without headings (a grid of readings) use the first row's cells as the columns: Column 1, 2 ...
Only tables actually printed on the image are kept (_real_table): text that merely sits side by side,
such as a card's labels or the lines of a letter, is not shown as a table.
"""
from __future__ import annotations

import re
from statistics import median

MIN_BODY_ROWS = 2  # a heading row and at least this many rows under it


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inside(a, b) -> float:
    """Share of box a that lies inside box b."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return (w * h) / _area(a) if w > 0 and h > 0 and _area(a) else 0.0


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", t.lower())


def _dedupe(items: list[dict]) -> list[dict]:
    """The page is read twice (with and without the watermark): drop a piece that repeats another in place."""
    keep: list[tuple[dict, str]] = []
    for it in sorted(items, key=lambda i: -len(i["text"])):
        a, t = it["bbox"], _norm(it["text"])
        # the words first (cheap), the boxes only for a piece whose words repeat a kept one
        if t and any(t in kt and (_inside(a, k["bbox"]) >= 0.6 or _inside(k["bbox"], a) >= 0.6) for k, kt in keep):
            continue
        keep.append((it, t))
    return [k for k, _ in keep]


def rows_of(items: list[dict]) -> list[list[dict]]:
    """Pieces grouped into rows (same height), each row left to right."""
    rows: list[list[dict]] = []
    for it in sorted(items, key=lambda i: (i["bbox"][1] + i["bbox"][3]) / 2):
        y1, y2 = it["bbox"][1], it["bbox"][3]
        mid = (y1 + y2) / 2
        if rows:
            last = rows[-1]
            ly1, ly2 = min(i["bbox"][1] for i in last), max(i["bbox"][3] for i in last)
            if ly1 <= mid <= ly2 and y1 <= (ly1 + ly2) / 2 <= y2:
                last.append(it)
                continue
        rows.append([it])
    for r in rows:
        r.sort(key=lambda i: i["bbox"][0])
    return rows


def _is_label(cell: dict) -> bool:
    return cell["text"].rstrip().endswith(":") or bool(re.match(r"^[A-Za-z][\w ./'()#&-]{1,40}:\s", cell["text"]))


def _heading_cell(c: dict) -> bool:
    t = c["text"].strip()
    return (bool(re.search(r"[A-Za-z]{2,}", t)) and len(t.split()) <= 4 and not re.search(r"\d", t)
            and not _is_label(c))


def _grid_cell(c: dict) -> bool:
    return len(c["text"].split()) <= 6 and not _is_label(c)


def _runs(row: list[dict], ok, line_h: float) -> list[list[dict]]:
    """Runs of at least 3 neighbouring cells that pass `ok`, split where another cell breaks them."""
    out, cur = [], []
    for c in row:
        if ok(c):
            cur.append(c)
            continue
        if len(cur) >= 3:
            out.append(cur)
        cur = [c] if ok(c) else []
    if len(cur) >= 3:
        out.append(cur)
    return out


def _bounds(row: list[dict], run: list[dict], line_h: float) -> tuple[float, float]:
    """The table's left and right edges: the headings, widened up to (not into) the text beside them."""
    k0, k1 = row.index(run[0]), row.index(run[-1])
    left = run[0]["bbox"][0] - 3 * line_h
    right = run[-1]["bbox"][2] + 3 * line_h
    if k0 > 0:
        left = max(left, row[k0 - 1]["bbox"][2])
    if k1 + 1 < len(row):
        right = min(right, row[k1 + 1]["bbox"][0])
    return max(0.0, left), min(1000.0, right)


def _column(cell: dict, cols: list[tuple[float, float]]) -> int:
    """The column a cell falls under: the one it overlaps most, else the nearest."""
    x1, x2 = cell["bbox"][0], cell["bbox"][2]
    best, best_overlap = None, 0.0
    for k, (c1, c2) in enumerate(cols):
        o = min(x2, c2) - max(x1, c1)
        if o > best_overlap:
            best, best_overlap = k, o
    if best is not None:
        return best
    mid = (x1 + x2) / 2
    return min(range(len(cols)), key=lambda k: abs((cols[k][0] + cols[k][1]) / 2 - mid))


def _spans(head: list[dict], left: float, right: float) -> list[tuple[float, float]]:
    """Each heading's column: from halfway to the previous heading to halfway to the next one."""
    out = []
    for k, c in enumerate(head):
        lo = (head[k - 1]["bbox"][2] + c["bbox"][0]) / 2 if k else left
        hi = (c["bbox"][2] + head[k + 1]["bbox"][0]) / 2 if k + 1 < len(head) else right
        out.append((lo, hi))
    return out


def _join(a: str, b: str) -> str:
    """A cell's second printed line added to its first: '2026-05-1' + '3', '1011.' + '0', 'M. Rossi' + '(P.E.)'."""
    if not a:
        return b
    if not b:
        return a
    if re.search(r"[.\-/]$", a) and re.match(r"\d", b) or (re.search(r"\d-\d*$", a) and re.fullmatch(r"\d+", b)):
        return a + b
    return a + " " + b


def _figure(text: str, words: int = 12) -> bool:
    """A date, amount, quantity or code ('05/22/2026', '$243.00', '62.0', 'W10x33', '27mm'), possibly with a
    description after it; not misread words with a stray digit ('Zens63', 'fer12')."""
    t = text.strip()
    if not t or len(t.split()) > words:
        return False
    first = re.sub(r"[^A-Za-z0-9]", "", t.split()[0])
    alnum = re.sub(r"[^A-Za-z0-9]", "", t)
    digits = lambda s: sum(ch.isdigit() for ch in s)
    return bool(first) and (digits(first) >= 2 and digits(first) >= 0.45 * len(first)
                            or digits(alnum) >= 2 and digits(alnum) >= 0.45 * len(alnum))


def _one_row_table(columns: list[str], row: list[str]) -> bool:
    """A table with one row (a revision block with one revision): clean headings, a figure, cells filled."""
    clean = all(re.fullmatch(r"[A-Z][A-Z./&# ]*|[A-Z][a-z./&# ]*(?: [A-Z][a-z./&#]*)*", c) for c in columns)
    return (len(columns) >= 4 and clean and any(_figure(x) for x in row)
            and sum(1 for x in row if x) >= 0.75 * len(row))


def _real_table(columns: list[str], body: list[list[str]]) -> bool:
    """A table printed on the image, not text that merely sits side by side (a card's labels, a letter's lines).
    Printed tables have a column of figures running down the rows (dates, amounts, quantities, codes),
    or are an almost full grid of short words (Labels | White, Closures | Blue)."""
    n = len(body)
    for k in range(len(columns)):
        figures = sum(1 for r in body if k < len(r) and _figure(r[k]))
        if figures >= 2 and figures >= 0.4 * n:
            return True
    cells = [x for r in body for x in r]
    filled = [x for x in cells if x]
    return n >= 3 and len(filled) >= 0.85 * len(cells) and all(len(x.split()) <= 4 for x in filled)


def _body(rows: list[list[dict]], start: int, cols: list[tuple[float, float]], left: float, right: float,
          head_bottom: float, line_h: float, used: set[int] | None = None) -> tuple[list[list[str]], int]:
    """The rows under a table's headings, and the index just after the last row used (text beside the
    table after that, such as a second table, is looked at again)."""
    body: list[list[str]] = []
    prev_bottom, prev_h = head_bottom, None
    gaps: list[float] = []  # the table's own spacing between rows
    j = last = start
    while j < len(rows):
        within = [c for c in rows[j] if left <= (c["bbox"][0] + c["bbox"][2]) / 2 <= right]
        if used is not None:
            taken = within  # remembered once the row is part of the table
        if not within:  # text beside the table (a notes column) at this height: not part of it
            j += 1
            continue
        top = median(c["bbox"][1] for c in within)  # typical edges: a few boxes are drawn taller than the text
        bottom = median(c["bbox"][3] for c in within)
        h = median(c["bbox"][3] - c["bbox"][1] for c in within)
        gap = top - prev_bottom
        # a gap well beyond the table's own row spacing: a new section ('Cigarettes' under a row of headings)
        if gap > 3 * line_h or (gaps and gap > max(2.5 * median(gaps), 0.8 * h)) or any(_is_label(c) for c in within):
            break
        cells = [""] * len(cols)
        for c in within:
            k = _column(c, cols)
            cells[k] = (cells[k] + " " + c["text"].strip()).strip()
        # a second printed line of the same cells touches the line above it; separate rows leave a gap
        if body and prev_h is not None and top - prev_bottom < 0.15 * prev_h:
            body[-1] = [_join(a, b) for a, b in zip(body[-1], cells)]
        elif sum(1 for x in cells if x) < 2:
            break
        else:
            body.append(cells)
            gaps.append(max(gap, 0.0))
        if used is not None:
            used.update(id(c) for c in taken)
        prev_bottom, prev_h = bottom, h
        j += 1
        last = j
    return body, last


def _side_column(rows: list[list[dict]], first: int, end: int, left: float, right: float, body_rows: int,
                 line_h: float, side: str) -> tuple[float, float] | None:
    """A column of figures just outside the headings' width whose heading was not read (Mirage often loses
    'Date' over a column of dates): its span, when most rows of the table have such a cell."""
    found = []
    for r in rows[first:end]:
        if side == "left":
            out = [c for c in r if (c["bbox"][0] + c["bbox"][2]) / 2 < left]
            c = out[-1] if out else None
            near = c is not None and left - c["bbox"][2] < 10 * line_h
        else:
            out = [c for c in r if (c["bbox"][0] + c["bbox"][2]) / 2 > right]
            c = out[0] if out else None
            near = c is not None and c["bbox"][0] - right < 10 * line_h
        if near and _figure(c["text"], 4):
            found.append(c)
    if len(found) < max(2, 0.6 * body_rows):
        return None
    lo, hi = min(c["bbox"][0] for c in found), max(c["bbox"][2] for c in found)
    return (lo - line_h, left) if side == "left" else (right, hi + line_h)


def tables(items: list[dict], cells: list[list[dict]] | None = None) -> list[dict]:
    """[{columns: [...], rows: [[...], ...]}] for every table found among the pieces. With `cells`, the
    pieces each table was made of are added to it, one list per table (so its text can be left out of
    the running text, where its rows would be mixed with whatever is printed beside them)."""
    items = [i for i in items if i.get("bbox") and len(i["bbox"]) == 4 and (i.get("text") or "").strip()]
    if len(items) < 6:
        return []
    items = _dedupe(items)
    rows = rows_of(items)
    line_h = median(i["bbox"][3] - i["bbox"][1] for i in items)
    found, i = [], 0
    used: set[int] = set()  # pieces already in a table
    while i < len(rows):
        row = [c for c in rows[i] if id(c) not in used]
        free = [[c for c in r if id(c) not in used] for r in rows]
        made, skip_to = None, 0
        for headed in (True, False):
            for run in _runs(row, _heading_cell if headed else _grid_cell, line_h):
                left, right = _bounds(row, run, line_h)
                cols = _spans(run, left, right)
                head_bottom = max(c["bbox"][3] for c in run)
                body, j = _body(free, i + 1, cols, left, right, head_bottom, line_h)
                first = [c["text"].strip() for c in run]
                lead = _side_column(free, i if not headed else i + 1, j, left, right, len(body), line_h, "left")
                tail = _side_column(free, i if not headed else i + 1, j, left, right, len(body), line_h, "right")
                if lead or tail:  # a column whose heading was not read: rebuild the rows with it
                    if lead:
                        cols, left = [lead] + cols, lead[0]
                        first = ([""] if headed else [next((c["text"].strip() for c in reversed(row)
                                 if (c["bbox"][0] + c["bbox"][2]) / 2 < run[0]["bbox"][0]), "")]) + first
                    if tail:
                        cols, right = cols + [tail], tail[1]
                        first = first + ([""] if headed else [next((c["text"].strip() for c in row
                                 if (c["bbox"][0] + c["bbox"][2]) / 2 > run[-1]["bbox"][2]), "")])
                    body, j = _body(free, i + 1, cols, left, right, head_bottom, line_h)
                if headed:
                    columns = first
                else:  # no headings: the first row is data too
                    columns = [f"Column {k + 1}" for k in range(len(cols))]
                    body = [first] + body
                need = MIN_BODY_ROWS if headed else MIN_BODY_ROWS + 1
                if headed and len(body) == 1 and _one_row_table(columns, body[0]):
                    need = 1
                # no headings and a first column of words ('Length 99.0 mm  Kind 3.3/35,000'): a form of
                # labels and values, not a table
                form = not headed and sum(1 for r in body if r[0] and not _figure(r[0])) >= 0.6 * len(body)
                if form and len(body) >= need:
                    skip_to = max(skip_to, j)  # its rows are the form's, not the start of a table
                if headed and 0 < len(body) < need:
                    skip_to = max(skip_to, j)  # headings over a single row of values: those values are no headings
                if len(body) >= need and not form and (need == 1 or _real_table(columns, body)):
                    taken: set[int] = set()
                    _body(free, i + 1, cols, left, right, head_bottom, line_h, taken)
                    mine = taken | {id(c) for c in run}
                    used.update(mine)
                    if cells is not None:
                        cells.append([c for c in items if id(c) in mine])
                    made = ({"columns": columns, "rows": body}, j)
                    break
            if made:
                break
        if made:
            found.append(made[0])
            if not [c for c in rows[i] if id(c) not in used]:
                i += 1  # the row is used up; otherwise look at it again for a table beside this one
        else:
            i = max(i + 1, skip_to)
    return found
