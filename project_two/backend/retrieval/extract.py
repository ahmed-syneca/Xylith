"""Per-file extraction. Everything read from a file is kept verbatim under
``raw``; anything computed is kept under ``derived`` with the extractor version."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import ExifTags, Image, IptcImagePlugin

from .text import dates_in

EXTRACTOR_VERSION = "1.0"
_DATA = Path(__file__).with_name("data")
INLINE_BINARY_LIMIT = 4096  # larger blobs (ICC profiles, thumbnails) stay in the untouched original


# ----------------------------------------------------------------- helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(v: Any) -> Any:
    if isinstance(v, bytes):
        if len(v) <= INLINE_BINARY_LIMIT:
            try:
                s = v.decode("utf-8")
                if s.isprintable() or "\n" in s:
                    return s
            except UnicodeDecodeError:
                pass
            return {"base64": base64.b64encode(v).decode()}
        return {"binary_bytes": len(v), "sha256": hashlib.sha256(v).hexdigest(),
                "note": "kept in the original file (unchanged; see file sha256)"}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    try:
        return float(v)  # IFDRational etc.
    except (TypeError, ValueError):
        return str(v)


def _exif(im: Image.Image) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        ex = im.getexif()
    except Exception:
        return out
    for tag, value in ex.items():
        out[ExifTags.TAGS.get(tag, f"Tag{tag}")] = _jsonable(value)
    for ifd_id, prefix in ((0x8769, ""), (0x8825, "GPS"), (0xA005, "Interop")):
        try:
            ifd = ex.get_ifd(ifd_id)
        except Exception:
            continue
        names = ExifTags.GPSTAGS if prefix == "GPS" else ExifTags.TAGS
        for tag, value in ifd.items():
            out[f"{prefix}{names.get(tag, f'Tag{tag}')}"] = _jsonable(value)
    return out


def _iptc(im: Image.Image) -> dict[str, Any]:
    try:
        info = IptcImagePlugin.getiptcinfo(im) or {}
    except Exception:
        return {}
    return {f"{a}:{b}": _jsonable(v) for (a, b), v in info.items()}


def _info(im: Image.Image) -> dict[str, Any]:
    out = {}
    for k, v in im.info.items():
        if k in ("exif",):  # parsed separately; raw bytes stay in the original
            continue
        out[k] = _jsonable(v)
    return out


# ----------------------------------------------------------------- colour
@lru_cache(maxsize=1)
def colour_table():
    data = json.loads((_DATA / "colors.json").read_text())
    names, anchors = [], []
    for name, rgbs in data["names"].items():
        for rgb in rgbs:
            names.append(name)
            anchors.append(rgb)
    return names, _rgb_to_lab(np.array(anchors, dtype=np.float32)), data.get("synonyms", {})


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]], np.float32)
    xyz = xyz / np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def colours(small: Image.Image) -> dict[str, Any]:
    """Dominant colours of the foreground (background estimated from the border)."""
    import cv2

    rgb = np.asarray(small.convert("RGB").resize((96, 96)), dtype=np.float32)
    lab = _rgb_to_lab(rgb).reshape(-1, 3)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg_lab = _rgb_to_lab(np.median(border, 0, keepdims=True))[0]
    border_spread = float(np.median(np.linalg.norm(_rgb_to_lab(border) - bg_lab, axis=1)))
    fg = lab[np.linalg.norm(lab - bg_lab, axis=1) > 12] if border_spread < 10 else lab
    if len(fg) < 50:
        fg = lab
    k = min(5, len(fg))
    _, labels, centers = cv2.kmeans(fg.astype(np.float32), k, None,
                                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 2,
                                    cv2.KMEANS_PP_CENTERS)
    names, anchors, _ = colour_table()
    shares: dict[str, float] = {}
    for i, c in enumerate(centers):
        share = float(np.mean(labels.ravel() == i))
        name = names[int(np.argmin(np.linalg.norm(anchors - c, axis=1)))]
        shares[name] = shares.get(name, 0.0) + share
    ranked = sorted(shares.items(), key=lambda x: -x[1])
    bg_name = names[int(np.argmin(np.linalg.norm(anchors - bg_lab, axis=1)))]
    return {"foreground": [{"name": n, "share": round(s, 4)} for n, s in ranked],
            "background": bg_name if border_spread < 10 else None,
            "foreground_fraction": round(len(fg) / len(lab), 4)}


def phash(small: Image.Image) -> str:
    from scipy.fft import dctn

    g = np.asarray(small.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    d = dctn(g, norm="ortho")[:8, :8].ravel()
    bits = d[1:] > np.median(d[1:])
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


# ----------------------------------------------------------------- OCR
def text_likelihood(small: Image.Image) -> int:
    """Cheap classic-CV count of text-line-like regions; decides whether to run OCR."""
    import cv2

    g = np.asarray(small.convert("L"))
    grad = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))
    # every blob counts, including those inside frames/tables (an outer border must not hide them)
    count, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    n = 0
    for x, y, w, h, area in stats[1:]:
        if 4 <= h <= 40 and w >= 2.0 * h and area / float(w * h) > 0.35:
            n += 1
    return n


OCR_PASSES = (("layout", 1.0, "3"), ("sparse-half", 0.5, "11"))  # (name, scale, tesseract page mode)


def _tesseract(png: bytes, lang: str, psm: str) -> tuple[list[dict], str, str]:
    exe = shutil.which("tesseract")
    # one thread per OCR process: parallelism comes from the ingest worker pool (avoids CPU oversubscription)
    proc = subprocess.run([exe, "stdin", "stdout", "-l", lang, "--psm", psm, "tsv"], input=png,
                          capture_output=True, timeout=300, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    words, lines = [], {}
    for row in proc.stdout.decode("utf-8", "replace").splitlines()[1:]:
        f = row.split("\t")
        if len(f) < 12 or f[0] != "5" or not f[11].strip():
            continue
        key = (int(f[2]), int(f[3]), int(f[4]))
        words.append({"text": f[11], "conf": float(f[10]), "box": [int(f[6]), int(f[7]), int(f[8]), int(f[9])],
                      "block": key[0], "par": key[1], "line": key[2]})
        lines.setdefault(key, []).append(f[11])
    return words, "\n".join(" ".join(v) for v in lines.values()), proc.stderr.decode("utf-8", "replace")[-300:]


def ocr(path: Path, lang: str = "eng") -> dict[str, Any]:
    """Tesseract in two passes on the greyscale image: full-resolution layout analysis (small print,
    tables) and half-resolution sparse text (large titles, scattered labels). Every word from every
    pass is kept with its confidence, box (in original pixels) and pass name."""
    import cv2

    if not shutil.which("tesseract"):
        return {"engine": None, "error": "tesseract not installed", "text": "", "words": []}
    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if grey is None:  # formats OpenCV cannot read
        with Image.open(path) as im:
            grey = np.asarray(im.convert("L"))
    words, texts, errors = [], [], []
    for name, scale, psm in OCR_PASSES:
        g = grey if scale == 1 else cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        w, t, err = _tesseract(cv2.imencode(".png", g)[1].tobytes(), lang, psm)
        for x in w:
            x["pass"] = name
            x["box"] = [round(v / scale) for v in x["box"]]
        words += w
        texts.append(t)
        if err.strip():
            errors.append(f"{name}: {err.strip()}")
    return {"engine": f"tesseract-{lang}", "passes": [p[0] for p in OCR_PASSES],
            "text": "\n".join(texts), "words": words, "stderr": "\n".join(errors) or None}


# ----------------------------------------------------------------- main entry
def extract(path: str | Path, root: str | Path | None = None, ocr_mode: str = "always",
            ocr_gate: int = 3) -> tuple[dict[str, Any], Image.Image]:
    """Return (record, small RGB image for embedding). ocr_mode: always (default) | auto | never.
    ``auto`` skips OCR when the classic text-region gate finds little text; the gate score is always
    recorded so skipped files can be re-processed later."""
    path = Path(path).resolve()
    st = path.stat()
    rel = str(path.relative_to(Path(root).resolve())) if root else path.name
    record: dict[str, Any] = {
        "raw": {
            "file": {"path": str(path), "relative_path": rel, "filename": path.name,
                     "folder": str(Path(rel).parent), "extension": path.suffix, "bytes": st.st_size,
                     "sha256": sha256_file(path),
                     "mtime": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(),
                     "ctime": datetime.fromtimestamp(st.st_ctime, timezone.utc).isoformat()},
        },
        "derived": {"extractor_version": EXTRACTOR_VERSION},
    }
    with Image.open(path) as im:
        record["raw"]["image"] = {"format": im.format, "mode": im.mode, "width": im.width, "height": im.height,
                                  "frames": getattr(im, "n_frames", 1)}
        record["raw"]["exif"] = _exif(im)
        record["raw"]["iptc"] = _iptc(im)
        record["raw"]["info"] = _info(im)
        im.draft("RGB", (1024, 1024))
        small = im.convert("RGB")
        small.thumbnail((1024, 1024))

    d = record["derived"]
    d["colours"] = colours(small)
    d["phash"] = phash(small)
    d["text_regions"] = text_likelihood(small)
    run_ocr = ocr_mode == "always" or (ocr_mode == "auto" and d["text_regions"] >= ocr_gate)
    d["ocr"] = ocr(path) if run_ocr else {"engine": None, "skipped": f"gate ({d['text_regions']} < {ocr_gate})",
                                         "text": "", "words": []}

    # every date we can see, with where it came from; nothing is dropped
    cands = []
    ex = record["raw"]["exif"]
    for key in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
        v = ex.get(key)
        if isinstance(v, str) and len(v) >= 10:
            iso = v[:10].replace(":", "-")
            cands += [{"date": x, "source": f"exif.{key}"} for x in dates_in(iso)]
    for x in dates_in(json.dumps(record["raw"]["info"].get("xmp", ""))):
        cands.append({"date": x, "source": "xmp"})
    for x in dates_in(rel):
        cands.append({"date": x, "source": "path"})
    cands.append({"date": record["raw"]["file"]["mtime"][:10], "source": "file.mtime"})
    for x in dates_in(d["ocr"]["text"]):
        cands.append({"date": x, "source": "ocr"})
    d["date_candidates"] = cands
    primary = next((c for c in cands if c["source"] != "ocr"), None)
    d["date"] = primary["date"] if primary else None
    d["date_source"] = primary["source"] if primary else None
    return record, small
