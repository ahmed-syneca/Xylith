"""Re-read every line of text Mirage found, with PaddleOCR's text recogniser.

Mirage finds where each line of text is (its box) but often misreads the letters on cards and scans:
"Manos Gupla" for "Manoj Gupta", a date of birth missed entirely. PaddleOCR's recogniser reads one
line at a time very accurately, so each line Mirage found is cut out and read again; the better of
the two readings is kept (Mirage's stays in the raw metadata as `mirage_text`).

Only the recogniser runs (no text detection), on CPU, two threads: about half a second a line on a
laptop. If PaddleOCR is not installed, nothing changes and Mirage's reading is kept.
"""
from __future__ import annotations

import json
import logging
import os
import re
from threading import Lock

from PIL import Image

log = logging.getLogger("xylith.lineocr")

MODEL = os.getenv("XYLITH_LINE_OCR_MODEL", "PP-OCRv6_medium_rec")
THREADS = int(os.getenv("XYLITH_LINE_OCR_THREADS", "2"))  # more threads is slower on laptop CPUs
MIN_SCORE = 0.5  # PaddleOCR readings less sure than this never replace Mirage's

_engine = None
_engine_lock = Lock()
_run_lock = Lock()
_failed = False


def _load():
    global _engine, _failed
    if _engine is not None or _failed:
        return _engine
    with _engine_lock:
        if _engine is None and not _failed:
            try:
                os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
                from paddleocr import TextRecognition
                _engine = TextRecognition(model_name=MODEL, enable_mkldnn=False, cpu_threads=THREADS)
            except Exception as exc:  # not installed / no model: keep Mirage's reading
                _failed = True
                log.warning("Line OCR disabled: %s", exc)
    return _engine


def available() -> bool:
    return _load() is not None


def _strip(image: Image.Image, bbox) -> Image.Image | None:
    """The line's box (0-1000 scale) cut out with a little margin, at the image's own resolution."""
    W, H = image.size
    x1, y1, x2, y2 = (float(v) for v in bbox)
    h = (y2 - y1) * H / 1000
    box = (max(0, x1 * W / 1000 - h * 0.3), max(0, y1 * H / 1000 - h * 0.25),
           min(W, x2 * W / 1000 + h * 0.3), min(H, y2 * H / 1000 + h * 0.25))
    box = tuple(round(v) for v in box)
    if box[2] - box[0] < 8 or box[3] - box[1] < 6:
        return None
    return image.crop(box)


def _clean(text: str) -> str:
    # the recogniser also knows Chinese; a card's Hindi sometimes comes out as a stray Chinese sign
    text = re.sub(r"[\u2E80-\u9FFF\uF900-\uFAFF]", "", text)
    return " ".join(text.split())


def _real_words(text: str) -> int:
    from .docqa import _weird
    return sum(1 for w in text.split() if len(re.sub(r"[^A-Za-z0-9]", "", w)) >= 2 and not _weird(w))


def reread(image: Image.Image, lines: list[dict]) -> tuple[list[dict], int]:
    """Lines [{text, bbox, score}] with each one read again by PaddleOCR where that reading is better.
    Returns (lines, how many changed). Mirage's own reading is kept on a changed line as mirage_text."""
    engine = _load()
    if engine is None or not lines:
        return lines, 0
    import numpy as np

    image = image.convert("RGB")
    crops, where = [], []
    for i, ln in enumerate(lines):
        if len(re.sub(r"[^A-Za-z0-9]", "", ln.get("text") or "")) <= 2:
            continue  # "HT", "L": a sign or a Hindi syllable, nothing to gain
        if ln.get("bbox") and len(ln["bbox"]) == 4 and (c := _strip(image, ln["bbox"])) is not None:
            crops.append(np.asarray(c))
            where.append(i)
    if not crops:
        return lines, 0
    # a batch is padded to its widest strip: strips of similar width go together, or one long line
    # makes every strip in its batch as slow as itself
    order = sorted(range(len(crops)), key=lambda k: crops[k].shape[1] / max(1, crops[k].shape[0]))
    with _run_lock:  # one recognition at a time: Paddle predictors are not thread-safe
        ranked = list(engine.predict([crops[k] for k in order], batch_size=1))  # fastest on a CPU
    results = [None] * len(crops)
    for k, r in zip(order, ranked):
        results[k] = r
    out, changed = [dict(ln) for ln in lines], 0
    for i, r in zip(where, results):
        d = r.json if isinstance(r.json, dict) else json.loads(r.json)
        d = d.get("res", d)
        text, score = _clean(str(d.get("rec_text") or "")), float(d.get("rec_score") or 0)
        mine = out[i]["text"]
        if not text or score < MIN_SCORE or text == mine:
            continue
        if _real_words(text) >= _real_words(mine) or score >= 0.9:
            out[i] = {**out[i], "text": text, "score": round(score, 3), "mirage_text": mine, "read_by": "paddleocr"}
            changed += 1
    return out, changed


# ---------------------------------------------------------------- reading a whole page
# Mirage looks at a picture at one fixed size, so on a full page (a hospital bill, a test report) it
# misses about a third of the lines and runs table cells together. PaddleOCR's text detector finds
# every piece of text on the page instead, each with its own box (a table cell, a label, its value),
# and the recogniser above reads each one. The small detector finds the text on an A4 page in about
# a second; reading takes about 0.4 s a piece.


def full_speed() -> None:
    """Windows 11 moves a program it thinks is in the background (a server's terminal while you use
    the browser) onto the CPU's slow efficiency cores, which made reading 4-5 times slower. This
    tells Windows not to, for this process only and while it runs. Does nothing elsewhere."""
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes

        class _State(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # the handle types must be declared: without them the process handle is cut to 32 bits and
        # Windows refuses the call ("invalid handle") without anything failing visibly
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetProcessInformation.restype = wintypes.BOOL
        state = _State(1, 0x1 | 0x4, 0)  # execution speed and timer resolution: not throttled
        if not k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)):
            log.warning("Could not stop Windows power throttling (error %s)", ctypes.get_last_error())
    except Exception:  # older Windows: nothing to do
        pass

# same PP-OCRv6 generation as the reader; the tiny detector finds the same lines as larger ones, fastest
DET_MODEL = os.getenv("XYLITH_TEXT_DET_MODEL", "PP-OCRv6_tiny_det")
DET_SIDE = 960  # the page is looked at with its longer side at most this many pixels (finds the same boxes as 1280)
KEEP_SCORE = 0.4  # pieces read less surely than this are dropped (a Hindi word, a stamp, a smudge)
LIGHT = 185  # grey lighter than this is a watermark or shading, not print: whitened for a second look

_det = None
_det_failed = False


def _load_det():
    global _det, _det_failed
    if _det is not None or _det_failed:
        return _det
    with _engine_lock:
        if _det is None and not _det_failed:
            try:
                os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
                from paddleocr import TextDetection
                # without Intel's CPU speed-up: once on in a process it slows the recogniser threefold
                _det = TextDetection(model_name=DET_MODEL, enable_mkldnn=False, cpu_threads=THREADS)
            except Exception as exc:  # not installed / no model: Mirage's lines are used
                _det_failed = True
                log.warning("Text detection disabled: %s", exc)
    return _det


def page_available() -> bool:
    return _load() is not None and _load_det() is not None


def read_page(image: Image.Image, skip: list[dict] | None = None) -> list[dict] | None:
    """Every piece of text on the page: [{text, bbox (0-1000), score, read_by}], or None when
    PaddleOCR is not available. Pieces are what the detector found: a line, or one cell of a table.
    With `skip` (lines already read), only the pieces those lines do not cover are read."""
    det, engine = _load_det(), _load()
    if det is None or engine is None:
        return None
    import numpy as np

    image = image.convert("RGB")
    W, H = image.size
    small = image.copy()
    small.thumbnail((DET_SIDE, DET_SIDE))
    k = W / small.size[0]
    # A diagonal "CONFIDENTIAL" or a shaded row breaks lines apart ("Medical/Surgic"), so the page is
    # also looked at with light grey whitened; its boxes come first, the plain look adds what it lost.
    clean = small.convert("L").point(lambda v: 255 if v > LIGHT else v).convert("RGB")

    def look(img):
        with _run_lock:
            found = det.predict(np.asarray(img)[:, :, ::-1], batch_size=1, limit_side_len=DET_SIDE, limit_type="max")
        out = []
        for p in (list(found)[0]["dt_polys"] if found is not None else []):
            xs, ys = [float(q[0]) * k for q in p], [float(q[1]) * k for q in p]
            out.append([min(xs) / W * 1000, min(ys) / H * 1000, max(xs) / W * 1000, max(ys) / H * 1000])
        return out

    first = look(clean)
    found_boxes = first + [b for b in look(small) if not any(_overlap(b, c) >= 0.5 for c in first)]
    boxes, crops = [], []
    for bbox in found_boxes:
        if skip and sum(_overlap(bbox, s["bbox"]) for s in skip if s.get("bbox") and len(s["bbox"]) == 4) >= 0.5:
            continue  # already read
        if (c := _strip(image, bbox)) is not None:
            boxes.append([round(v, 1) for v in bbox])
            crops.append(np.asarray(c))
    if not crops:
        return []
    order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1] / max(1, crops[i].shape[0]))
    with _run_lock:
        ranked = list(engine.predict([crops[i] for i in order], batch_size=1))
    out: list[dict | None] = [None] * len(crops)
    for i, r in zip(order, ranked):
        d = r.json if isinstance(r.json, dict) else json.loads(r.json)
        d = d.get("res", d)
        text, score = _clean(str(d.get("rec_text") or "")), float(d.get("rec_score") or 0)
        out[i] = {"text": text, "bbox": boxes[i], "score": round(score, 3), "read_by": "paddleocr"}
    return [o for o in out if o and o["text"]]


def _overlap(a, b) -> float:
    """How much of box a lies inside box b (0-1)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return max(0.0, w) * max(0.0, h) / area


def merge(page: list[dict], mirage: list[dict]) -> list[dict]:
    """PaddleOCR's pieces, with Mirage's reading where PaddleOCR was unsure and Mirage read real
    words there, plus any line Mirage read that the detector did not find at all."""
    out = []
    for p in page:
        under = [m for m in mirage if m.get("bbox") and _overlap(p["bbox"], m["bbox"]) >= 0.5]
        mine = under[0]["text"] if len(under) == 1 else ""
        if p["score"] < MIN_SCORE and mine and _real_words(mine) > _real_words(p["text"]):
            out.append({**p, "text": mine, "read_by": "mirage", "paddle_text": p["text"]})
        elif p["score"] >= KEEP_SCORE:
            out.append({**p, **({"mirage_text": mine} if mine and mine != p["text"] else {})})
    for m in mirage:
        if not m.get("bbox") or len(m["bbox"]) != 4 or not (m.get("text") or "").strip():
            continue
        covered = sum(_overlap(m["bbox"], p["bbox"]) for p in page)  # share of Mirage's line PaddleOCR found
        from .docqa import garbled
        if (covered < 0.3 and float(m.get("score") or 0) >= 0.5 and not garbled(m["text"])
                and _real_words(m["text"]) >= 1 and len(re.sub(r"[^A-Za-z0-9]", "", m["text"])) >= 3):
            out.append({**m, "read_by": "mirage"})
    return out
