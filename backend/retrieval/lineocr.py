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
