"""Ask a question about an ID card or other document image ("what is the address?").

Mirage reads every line of printed text (with its box); the lines are put back in reading
order and the usual card fields are picked out of them: name, date of birth, gender, card
number, address, pincode, father/husband, phone, and any "Label: value" pair. The question is
matched to those fields, so the answer is always text that is printed on the card.

Nothing is stored: the image is read in memory and dropped. ID numbers are masked to their
last 4 digits (UIDAI's masked-Aadhaar format) unless the caller explicitly asks for them in full.
"""
from __future__ import annotations

import difflib
import re
from datetime import date
from typing import Any

from PIL import Image

from . import docmeta as M

# ---------------------------------------------------------------- reading the text

def read_lines(image: Image.Image) -> list[dict]:
    """Every line Mirage reads, in reading order: [{text, bbox (0-1000), score}]."""
    from services.vision_labeler import get_labeler

    labeler = get_labeler()
    if getattr(labeler, "tag", "") != "mirage":
        raise RuntimeError("Document questions need Mirage as the vision model")
    describe = labeler._load().describe
    image = image.convert("RGB")
    image, scene, _ = upright(describe, image, describe(image))
    closer, _ = close_read(describe, image, scene)
    lines = closer if closer is not None else text_items(scene)
    if len(lines) >= 3:  # each line read again by PaddleOCR where that reads better (lineocr.py)
        from .lineocr import reread
        lines, _ = reread(image, lines)
    return reading_order(lines)


def text_items(scene: dict) -> list[dict]:
    """Mirage's text, as [{text, bbox (0-1000), score}]."""
    items = []
    for t in scene.get("text") or []:
        text = " ".join(str(t.get("string") or t.get("text") or "").split())
        box = t.get("bbox") or [0, 0, 0, 0]
        if text and len(box) == 4:
            items.append({"text": text, "bbox": [float(v) for v in box], "score": float(t.get("score") or 0)})
    return items


def upright(describe, image: Image.Image, scene: dict) -> tuple[Image.Image, dict, int]:
    """A card photographed sideways or upside down gives Mirage almost nothing to read ("18"). When
    little was read, the picture is turned a quarter, a half and three quarters and read again; the
    turn that reads the most real words wins. Returns (image, Mirage's answer, degrees turned)."""
    best = (image, scene, 0)
    score = _real_words(text_items(scene))
    if score >= 6:
        return best
    for turn in (90, 270, 180):
        turned = image.rotate(turn, expand=True)
        try:
            answer = describe(turned)
        except Exception:
            continue
        s = _real_words(text_items(answer))
        if s > score + 2:
            best, score = (turned, answer, turn), s
    return best


ZOOM_ON = re.compile(r"document|card|text|paper|page|form|letter|receipt|certificate|licen[cs]e|passport", re.I)


def _real_words(items: list[dict]) -> int:
    return sum(1 for it in items for w in it["text"].split()
               if len(re.sub(r"[^A-Za-z0-9]", "", w)) >= 2 and not _weird(w))


def close_read(describe, image: Image.Image, scene: dict, limit: int = 6) -> tuple[list[dict] | None, int]:
    """Mirage looks at every picture at one fixed size, so on a full page holding a small card the
    card's lines come out too small to read ("Varun Kumar Gera" is missed entirely). Each card,
    document or text block Mirage found on the page is read again on its own, close up; its lines
    replace the page's lines in that area when they hold more real words. Returns (lines or None
    when nothing was worth a closer look, number of areas read again)."""
    boxes = []
    for o in scene.get("objects") or []:
        b = o.get("bbox")
        if not b or len(b) != 4 or not ZOOM_ON.search(str(o.get("name") or "")):
            continue
        b = [float(v) for v in b]
        area = (b[2] - b[0]) * (b[3] - b[1]) / 1e6
        if 0.04 <= area <= 0.8:  # a whole-picture card is already read at its best
            boxes.append(b)
    boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    chosen: list[list[float]] = []
    for b in boxes:  # a text block inside a card already chosen is read with the card
        inside = any(max(0.0, min(b[2], c[2]) - max(b[0], c[0])) * max(0.0, min(b[3], c[3]) - max(b[1], c[1]))
                     >= 0.8 * (b[2] - b[0]) * (b[3] - b[1]) for c in chosen)
        if not inside:
            chosen.append(b)
    if not chosen:
        return None, 0
    W, H = image.size
    out, used = text_items(scene), 0
    for b in chosen[:limit]:
        x1, y1, x2, y2 = max(0.0, b[0] - 15), max(0.0, b[1] - 15), min(1000.0, b[2] + 15), min(1000.0, b[3] + 15)
        crop = image.crop((round(x1 * W / 1000), round(y1 * H / 1000), round(x2 * W / 1000), round(y2 * H / 1000)))
        if crop.width < 64 or crop.height < 32:
            continue
        try:
            found = text_items(describe(crop))
        except Exception:
            continue
        sx, sy = (x2 - x1) / 1000, (y2 - y1) / 1000
        mapped = [{**t, "bbox": [x1 + t["bbox"][0] * sx, y1 + t["bbox"][1] * sy,
                                 x1 + t["bbox"][2] * sx, y1 + t["bbox"][3] * sy]} for t in found]

        def within(t):
            cx, cy = (t["bbox"][0] + t["bbox"][2]) / 2, (t["bbox"][1] + t["bbox"][3]) / 2
            return x1 <= cx <= x2 and y1 <= cy <= y2
        here = [t for t in out if within(t)]
        if _real_words(mapped) > _real_words(here):
            out = [t for t in out if not within(t)] + mapped
            used += 1
    return out, used


def reading_order(items: list[dict]) -> list[dict]:
    """Top to bottom; pieces at the same height are joined left to right."""
    rows: list[list[dict]] = []
    for it in sorted(items, key=lambda i: (i["bbox"][1] + i["bbox"][3]) / 2):
        y1, y2 = it["bbox"][1], it["bbox"][3]
        mid = (y1 + y2) / 2
        if rows:
            last = rows[-1]
            ly1 = min(i["bbox"][1] for i in last)
            ly2 = max(i["bbox"][3] for i in last)
            if ly1 <= mid <= ly2 and y1 <= (ly1 + ly2) / 2 <= y2:
                last.append(it)
                continue
        rows.append([it])
    out = []
    for row in rows:
        row.sort(key=lambda i: i["bbox"][0])
        # pieces far apart on the same row (photo caption | text) stay separate lines
        group = [row[0]]
        for it in row[1:]:
            if it["bbox"][0] - group[-1]["bbox"][2] > 120:
                out.append(_join(group)); group = [it]
            else:
                group.append(it)
        out.append(_join(group))
    return out


def _join(group: list[dict]) -> dict:
    return {"text": " ".join(i["text"] for i in group),
            "bbox": [min(i["bbox"][0] for i in group), min(i["bbox"][1] for i in group),
                     max(i["bbox"][2] for i in group), max(i["bbox"][3] for i in group)],
            "score": min(i["score"] for i in group)}


# ---------------------------------------------------------------- picking out fields

AADHAAR_WORDS = ("aadhaar", "aadhar", "government of india", "govt of india", "unique identification",
                 "uidai", "enrolment", "enrollment", "mera aadhaar")
PAN_WORDS = ("income tax department", "permanent account number")
HEADINGS = {"name", "full name", "father's name", "fathers name", "father name", "husband's name", "date of birth",
            "dob", "gender", "sex", "blood group", "address"}
NOT_A_NAME = {"government", "india", "govt", "dob", "birth", "male", "female", "gender", "address", "aadhaar",
              "aadhar", "unique", "identification", "authority", "year", "issue", "date", "vid", "help",
              "www", "uidai", "enrolment", "mobile", "income", "tax", "department", "permanent", "account",
              "number", "signature", "card", "photo", "sample", "of", "to", "download"}
LABEL_RE = re.compile(r"^\s*([A-Za-z][A-Za-z ./']{1,30}?)\s*[:\-]\s*(.+)$")
DATE_RE = re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.]((?:19|20)\d\d)\b")
# groups separated by one space (or a dot read for a space), never by a line break: the card number is
# printed twice, and the two copies on consecutive lines must not run together into a 16-digit "VID"
ID12_RE = re.compile(r"(?<![\dX])((?:\d|X){4})[ \t.]?((?:\d|X){4})[ \t.]?(\d{4})(?![\d.]?\d)", re.I)
VID_RE = re.compile(r"(?<!\d)(\d{4})[ \t.]?(\d{4})[ \t.]?(\d{4})[ \t.]?(\d{4})(?!\d)")
STRICT12_RE = re.compile(r"(?<![\d.])(\d{4})[ .](\d{4})[ .](\d{4})(?![\d.]?\d)")
PAN_RE = re.compile(r"\b([A-Z]{5})(\d{4})([A-Z])\b")
PIN_RE = re.compile(r"(?<!\d)([1-9]\d{2})\s?(\d{3})(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?([6-9]\d{9})(?!\d)")
REL_RE = re.compile(r"\b(S|D|W|C)\s*/\s*O\b\s*[:\-]?\s*([^,]+)", re.I)
REL_NAME = {"S": "son of", "D": "daughter of", "W": "wife of", "C": "care of"}


# Numbers are shown in full: masking was removed on request. `show_full` / `show_full_numbers`
# arguments are still accepted by the functions and endpoints, and ignored.

def _mask(digits: str, show_full: bool = True) -> str:
    """The number in groups of four, as printed on the card."""
    digits = digits.replace(" ", "")
    return " ".join(digits[i:i + 4] for i in range(0, len(digits), 4)).upper()


def mask_text(text: str) -> str:
    """Kept for callers; numbers are no longer masked, so the text is returned unchanged."""
    return text


def _is_name(text: str) -> bool:
    words = re.findall(r"[A-Za-z.]+", text)
    if not 1 <= len(words) <= 5 or not text.isascii() or any(ch.isdigit() for ch in text):
        return False
    return not any(w.lower().strip(".") in NOT_A_NAME for w in words) and sum(len(w) for w in words) >= 3


RELATION_WORDS = {"father", "husband", "mother", "son", "daughter", "wife", "guardian", "s/o", "d/o", "w/o", "c/o"}
FATHER_RE = re.compile(r"^\s*(father|husband|mother|guardian)(?:'?s)?(?:\s+name)?\s*[:\-]?\s+([A-Za-z][A-Za-z .']{2,})$", re.I)


def _is_card_name(text: str) -> bool:
    """A holder's name as printed on a card: two to five capitalised words, nothing misread, not a
    relation line ("Father UMMAR ALI MIYA") and not a place ("Faridabad")."""
    words = re.findall(r"[A-Za-z.']+", text)
    if not _is_name(text) or not 2 <= len(words) <= 5 or garbled(text):
        return False
    if any(w.lower().strip(".") in RELATION_WORDS for w in words) or re.search(r"\b[SDWC]\s*/\s*O\b", text, re.I):
        return False
    if any(w[0].islower() for w in words) or sum(len(w) >= 3 for w in words) < 1 or len(re.sub(r"[^A-Za-z]", "", text)) < 6:
        return False
    places = {p.lower() for p in M.PLACES}
    return not any(w.lower().strip(".,") in places for w in words)


LOOKALIKE = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "i": "1", "|": "1",
                           "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2", "G": "6", "g": "9"})


def fix_digits(text: str) -> str:
    """Letters read in place of digits inside numbers (199o -> 1990, 56OO38 -> 560038).
    Only runs of digits and look-alike letters that already hold at least 3 real digits are changed."""
    def fix(m):
        run = m[0]
        return run.translate(LOOKALIKE) if sum(ch.isdigit() for ch in run) >= 3 else run
    return re.sub(r"(?<![A-Za-z])[0-9OoDQIli|SsBZzGg][0-9OoDQIli|SsBZzGg/\-. ]*[0-9OoDQIli|SsBZzGg](?![A-Za-z])", fix, text)


# ---------------------------------------------------------------- legal documents

# ---------------------------------------------------------------- misread text
# Mirage reads faint scans as "SubjeetRE", "coURT", "mai1to:" or "NDANTribreboard": such text is kept in the
# raw reading but never shown as a field

def _weird(tok: str) -> bool:
    word = re.sub(r"[^A-Za-z0-9]", "", tok)
    letters = re.sub(r"[^A-Za-z]", "", word)
    if len(letters) < 3:
        return False
    if re.search(r"[a-z]", word) and re.search(r"\d", word) and not re.fullmatch(r"\d+(?:st|nd|rd|th|am|pm|s)", word, re.I):
        return True  # "1et", "mai1to", "E7beOe1"
    if re.search(r"[A-Z]{2,}[a-rt-z]|[A-Z]{2,}s[a-z]", letters):
        return True  # "FOn", "NDANTribreboard" ("IDs" is fine)
    if re.search(r"[a-z][A-Z]", letters) and not re.fullmatch(r"(?:[A-Z][a-z]+){2,3}|i[A-Z][a-z]+", letters):
        return True  # "coURT", "SubjeetRE" ("McCutchen", "WeberShandwick" are fine)
    return False


def garbled(text: str) -> bool:
    """True when a quarter or more of the words were plainly misread."""
    toks = [t for t in re.split(r"[\s,;:()\"'/@.\-]+", str(text)) if len(re.sub(r"[^A-Za-z]", "", t)) >= 3]
    return bool(toks) and sum(map(_weird, toks)) / len(toks) >= 0.25


KNOWN_LABELS = {"from", "to", "cc", "bcc", "subject", "date", "sent", "sent date", "name", "address", "phone",
                "mobile", "telephone", "fax", "email", "e-mail", "dob", "gender", "sex", "age", "re", "attachments",
                "court", "case no", "case number", "place", "signature", "amount", "total", "invoice no",
                "invoice number", "account no", "account number", "policy no", "reference", "ref", "title", "author",
                "description", "remarks", "nationality", "occupation", "designation", "department", "s/o", "d/o",
                "w/o", "c/o", "vid", "primary date", "batch number", "dated", "file no", "issue date", "valid till",
                "qualification", "experience", "skills", "education", "objective", "summary"}


def _label_key(raw: str) -> str | None:
    """The printed label normalised ("Subjeetre" -> "subject"), or None when it is not a real label."""
    k = " ".join(raw.strip().lower().split())
    known = KNOWN_LABELS | HEADINGS | set(ROLES)
    if k in known:
        return k
    close = difflib.get_close_matches(k, [x for x in known if " " not in x], n=1, cutoff=0.75) if " " not in k else []
    if close and len(k) >= 3 and abs(len(k) - len(close[0])) <= 2:
        return close[0]  # one misread word: "Subjeetre" -> "subject"
    if len(k) < 3 or len(k.split()) > 3 or garbled(raw):
        return None  # "Ed", or a sentence that happened to contain a colon
    return k


def drop_garbled(f: dict[str, Any]) -> None:
    """Removes misread values from the fields read off a document."""
    for k, v in list(f.items()):
        if k in ("document", "people", "sentences", "labels", "sections", "dates"):
            continue
        if isinstance(v, list):
            f[k] = [x for x in v if not (isinstance(x, str) and garbled(x))]
        elif isinstance(v, str) and garbled(v):
            del f[k]
    def real(name: str) -> bool:
        return bool(re.match(r"[A-Z]", name)) and len(re.sub(r"[^A-Za-z]", "", name)) >= 4 and not garbled(name)
    f["people"] = [p for p in f.get("people") or [] if real(p["name"])]
    if f.get("name") and not real(f["name"]):
        del f["name"]
    for p in f["people"]:
        if p.get("address") and garbled(p["address"]):
            p["address"] = None
    f["labels"] = {k: v for k, v in (f.get("labels") or {}).items() if not garbled(v)}
    f["sections"] = {k: v for k, v in (f.get("sections") or {}).items() if not garbled(v)}


DOC_TYPES = [  # (type, words that give it away), first match wins
    ("Aadhaar card", AADHAAR_WORDS),
    ("PAN card", PAN_WORDS),
    ("Voter ID", ("election commission", "elector", "epic no", "electors photo")),
    ("Driving licence", ("driving licence", "driving license", "transport department", "dl no", "licence no")),
    ("Passport", ("passport no", "republic of india passport", "passport")),
    ("Rental agreement", ("rental agreement", "rent agreement", "lease agreement", "leave and license", "leave and licence",
                          "landlord", "tenant", "lessor", "lessee", "licensor", "licensee")),
    ("Sale deed", ("sale deed", "deed of sale", "vendee", "purchaser", "sale consideration")),
    ("Gift deed", ("gift deed", "donee", "donor")),
    ("Power of attorney", ("power of attorney",)),
    ("Will", ("last will", "testament", "testator", "executor")),
    ("Affidavit", ("affidavit", "deponent", "solemnly affirm", "solemnly declare")),
    ("Birth certificate", ("birth certificate", "certificate of birth", "registration of birth")),
    ("Death certificate", ("death certificate", "certificate of death")),
    ("Marriage certificate", ("marriage certificate", "certificate of marriage", "bride", "bridegroom")),
    ("Court document", ("in the court of", "hon'ble", "petitioner", "respondent", "plaintiff", "defendant", "versus")),
    ("Agreement", ("agreement", "this deed", "first party", "second party", "witnesseth")),
    ("Certificate", ("certificate", "certify that", "certified that")),
]
CARD_TYPES = {"Aadhaar card", "PAN card", "Voter ID", "Driving licence", "Passport"}
ROLES = ("landlord", "tenant", "lessor", "lessee", "licensor", "licensee", "owner", "seller", "buyer", "vendor",
         "vendee", "purchaser", "donor", "donee", "deponent", "declarant", "witness", "petitioner", "respondent",
         "applicant", "plaintiff", "defendant", "executant", "testator", "executor", "nominee", "borrower", "lender",
         "guarantor", "employer", "employee", "attorney", "principal", "bride", "bridegroom", "groom", "first party",
         "second party", "holder", "father", "mother", "husband", "wife", "guardian", "notary", "advocate")
HONORIFIC = r"(?:Mr|Mrs|Ms|Miss|Shri|Sri|Smt|Kumari|Kum|Dr|Master|Late)\.?"
NAME = r"([A-Z][A-Za-z'.]*(?:[ \t]+[A-Z][A-Za-z'.]*){0,3})"
NAME_STOP = {"son", "daughter", "wife", "husband", "aged", "age", "residing", "resident", "r/o", "s/o", "d/o", "w/o",
             "hereinafter", "of", "the", "and", "at", "who", "is", "do", "hereby", "by", "occupation", "presently",
             "permanently", "having", "with", "in", "on", "to", "for", "from", "address", "this"}
AMOUNT_RE = re.compile(r"(?:\b(?:Rs\.?|INR|Rupees)|₹)\s*\d[\d,]*(?:\.\d+)?(?:\s*/-)?", re.I)
ABBREV = r"\b(Rs|Mr|Mrs|Ms|Dr|No|Nos|Smt|Shri|Sri|St|Rd|Late|Kum|Sec|Vol|Ltd|Pvt|Co|vs|[A-Z])\."
RELATIVE_BEFORE = re.compile(r"(?:son|daughter|wife|husband)\s+of\s*$|\b[SDWC]\s*/\s*O\s*[:\-]?\s*$", re.I)
RESIDING_RE = re.compile(r"\b(?:residing at|resident of|r/o|address[: ]+)\s*(.+?)(?=\s*\(|\s+hereinafter|\s+and\s+(?:Mr|Mrs|Ms|Shri|Smt)\b|;|$)", re.I)


# ---------------------------------------------------------------- passports
# Mirage reads a passport's labels ("Surname", "Given Name(s)") and their values as separate lines, often
# skips the labels altogether, and turns the "<" of the machine-readable zone (MRZ) into c, e or s.
# Fields come from three places, in this order: the labels, the fixed order of an Indian passport's
# fields, and the MRZ's second line (number, nationality, birth, sex, expiry) when its dates are valid.

PASSPORT_LABELS = ("surname", "given name", "nationalit", "place of birth", "place of issue", "date of expiry",
                   "date of issue", "country code", "passport no", "republic of india")
_DIG = "[0-9ODQIlSBZG]"
MRZ2_RE = re.compile(rf"([A-Z0-9]{{7,9}})<?({_DIG})?([A-Z]{{3}})({_DIG}{{6}}){_DIG}?([MF<])({_DIG}{{6}})")
MRZ_FILLER_RE = re.compile(r"[<cCeEsSkK]{4,}\s*$")
PASSPORT_NO_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z])\s?(\d{7})(?![A-Za-z0-9])")


def _mrz_date(s: str, expiry: bool = False) -> str | None:
    s = s.translate(LOOKALIKE)
    if not s.isdigit():
        return None
    yy, mm, dd = int(s[:2]), int(s[2:4]), int(s[4:])
    year = 2000 + yy if expiry or yy <= date.today().year % 100 else 1900 + yy
    try:
        date(year, mm, dd)
    except ValueError:
        return None
    return f"{dd:02d}/{mm:02d}/{year}"


def _mrz(texts: list[str]) -> dict[str, str]:
    """The MRZ's second line, kept only when both its dates are real dates."""
    for t in texts:
        compact = re.sub(r"\s", "", t).upper()
        for m in MRZ2_RE.finditer(compact):
            born, expiry = _mrz_date(m[4]), _mrz_date(m[6], expiry=True)
            if born and expiry:
                out = {"date_of_birth": born, "date_of_expiry": expiry, "country_code": m[3]}
                if m[5] in "MF":
                    out["gender"] = "Male" if m[5] == "M" else "Female"
                if PASSPORT_NO_RE.fullmatch(m[1]):
                    out["passport_no"] = m[1]
                return out
    for t in texts:  # the first line, when its "<<" between surname and given names survived
        compact = re.sub(r"\s", "", t).upper()
        if (m := re.match(r"^P[<A-Z]?([A-Z]{3})([A-Z]+)<<([A-Z<]+)", compact)) and len(m[2]) >= 2:
            given = MRZ_FILLER_RE.sub("", m[3].replace("<", " ")).strip()
            return {"surname": m[2], "given_names": given} if given else {"surname": m[2]}
    return {}


def looks_like_passport(texts: list[str]) -> bool:
    low = "\n".join(texts).lower()
    cues = sum(w in low for w in PASSPORT_LABELS)
    cues += any(len(t.strip()) >= 20 and " " not in t.strip() and (MRZ_FILLER_RE.search(t) or "<<" in t) for t in texts)
    cues += any(difflib.SequenceMatcher(None, t.strip().upper(), "INDIAN").ratio() >= 0.8 for t in texts)
    cues += bool(_mrz(texts).get("date_of_expiry"))
    return cues >= 2


def _passport_value(t: str) -> bool:
    """A printed value: capital letters (a name or a place), not a label, code, number or misread text."""
    s = t.strip()
    return (bool(re.fullmatch(r"[A-Z][A-Z .,'\-]{2,70}", s)) and not garbled(s)
            and s not in ("IND", "INDIA", "REPUBLIC OF INDIA") and not _is_nationality(s))


def _is_nationality(s: str) -> bool:
    return difflib.SequenceMatcher(None, s.strip().upper(), "INDIAN").ratio() >= 0.8


def _dedupe_words(s: str) -> str:
    """Mirage reads some names twice, overlapping: "MOHAMED YUSUF OHAMED YUSUF" -> "MOHAMED YUSUF"."""
    kept: list[str] = []
    for w in s.split():
        if not any(difflib.SequenceMatcher(None, w, k).ratio() >= 0.8 for k in kept):
            kept.append(w)
    return " ".join(kept)


def passport_fields(texts: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    low = [t.lower() for t in texts]
    is_label = [any(w in x for w in PASSPORT_LABELS + ("/type", "/sex", "date of birth", "place of")) for x in low]

    def after(i: int) -> str | None:  # the first value printed after the label on line i
        for j in range(i + 1, min(len(texts), i + 4)):
            if is_label[j]:
                return None
            if _passport_value(texts[j]):
                return texts[j].strip(" ,.")
        return None

    for key, words in (("surname", ("surname",)), ("given_names", ("given name",)),
                       ("place_of_birth", ("place of birth",)), ("place_of_issue", ("place of is", "place of ls"))):
        i = next((i for i, x in enumerate(low) if any(w in x for w in words)), None)
        if i is not None and (v := after(i)):
            out[key] = v

    # without labels: the values keep the passport's order. The surname and given names are the
    # last two values before the nationality; the places of birth and of issue follow the date of birth.
    nat = next((i for i, t in enumerate(texts) if _is_nationality(t)), None)
    if nat is not None:
        out["nationality"] = "Indian"
        names = [texts[j].strip(" ,.") for j in range(max(0, nat - 3), nat) if _passport_value(texts[j])][-2:]
        if "surname" not in out and "given_names" not in out and len(names) == 2:
            out["surname"], out["given_names"] = names
        elif "given_names" not in out and len(names) == 1 and "surname" in out and names[0] != out["surname"]:
            out["given_names"] = names[0]
    dates = [(i, m[0]) for i, t in enumerate(texts) for m in DATE_RE.finditer(t)]
    born_i = next((i for i, d in dates if re.search(r"birth|\b[MF]\s+\d", texts[i], re.I)), dates[0][0] if dates else None)
    if born_i is not None:
        out["date_of_birth"] = next(d for i, d in dates if i == born_i)
        places = [texts[j].strip(" ,.") for j in range(born_i + 1, min(len(texts), born_i + 5))
                  if _passport_value(texts[j]) and not is_label[j]]
        if "place_of_birth" not in out and places:
            out["place_of_birth"] = places[0]
        if "place_of_issue" not in out and len(places) > 1:
            out["place_of_issue"] = places[1]
    later = sorted({d for i, d in dates if d != out.get("date_of_birth")},
                   key=lambda d: (d[-4:], d[3:5], d[:2]))
    if later:
        out["date_of_expiry"] = later[-1]
        if len(later) > 1:
            out["date_of_issue"] = later[-2]
    if m := re.search(r"(?:^|\s)([MF])(?:\s+\d|\s*$)", "\n".join(t for t in texts if len(t.strip()) <= 14), re.M):
        out["gender"] = "Male" if m[1] == "M" else "Female"
    for t in texts:
        if m := PASSPORT_NO_RE.search(t):
            out["passport_no"] = m[1] + m[2]
            break

    mrz = _mrz(texts)  # the MRZ's checked numbers win over what was read off the page
    for k, v in mrz.items():
        if k in ("surname", "given_names"):
            out.setdefault(k, v)
        else:
            out[k] = v
    for k in ("surname", "given_names"):
        if out.get(k):
            out[k] = _dedupe_words(out[k])
    if out.get("given_names") or out.get("surname"):
        out["name"] = " ".join(x for x in (out.get("given_names"), out.get("surname")) if x)
    return out


# ---------------------------------------------------------------- Aadhaar cards
# Mirage misreads the card's English as often as not ("OVERNMENTOFINDIA", "Famele", "Fatser:"), reads
# some names twice ("Tarun Singh Bhado arun Singh Bhadouriye") and turns the Hindi lines into letters
# ("HTGHEIR HTIRR"). Every Aadhaar field is therefore picked by its place on the card and checked:
# the name sits between "Government of India" and the date of birth, the number carries a Verhoeff
# check digit, and a misspelt label is still recognised.

_VERHOEFF_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
               [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
               [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
               [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VERHOEFF_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
               [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
               [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_ok(number: str) -> bool:
    """True when the last digit is the Verhoeff check digit of the rest (every real Aadhaar number)."""
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def _ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _is_govt_line(t: str) -> bool:
    compact = re.sub(r"[^a-z]", "", t.lower())
    return len(compact) >= 10 and (_ratio(compact, "governmentofindia") >= 0.7 or "overnment" in compact
                                   or "ernmentof" in compact or "govern" in compact
                                   or compact[:3] in ("gov", "gav", "sov", "gvo", "gve") or "ofind" in compact)


def looks_like_aadhaar(texts: list[str]) -> bool:
    """A 12-digit number in the card's 4-4-4 form, with a date/year of birth, a gender or the
    "Government of India" heading next to it, however misread."""
    joined = "\n".join(texts)
    number = bool(STRICT12_RE.search(joined) or ID12_RE.search(joined) or re.search(r"(?<!\d)\d{12}(?!\d)", joined))
    born = any(re.search(r"dob|d\.o\.b|year of|birth", t, re.I) for t in texts)
    gender = any(_gender_in(t) for t in texts)
    govt = any(_is_govt_line(t) for t in texts)
    yours = bool(re.search(r"your\s+a[a-z]{3,6}r?\s*(?:no|number)?", joined, re.I))  # "Your Aachas No"
    if any(re.fullmatch(r"[2-9]\d{3} \d{4} \d{4}", t.strip()) for t in texts):
        return True  # the card's number alone on its line, as only an Aadhaar card prints it
    if number:
        return born or gender or govt or yours
    return govt and (born or gender) or (born and gender and len(texts) <= 15)


def _gender_in(t: str) -> str | None:
    """'Female' or 'Male' from the gender line, misspelt or not ("Famele", "Fomalo", "Msle", "nIMale")."""
    if len(t.strip()) > 30 or re.search(r"name", t, re.I):
        return None
    loose = "/" in t or len(t.strip()) <= 12  # the gender line: "पुरुष / MALE", "e/ Famele", "E Fomalo"
    for w in re.findall(r"[A-Za-z]{3,8}", t):
        x = w.lower()
        if x.endswith("female") or (loose and w[0].isupper() or "/" in t) and x[0] == "f" and _ratio(x, "female") >= 0.65:
            return "Female"
    for w in re.findall(r"[A-Za-z]{3,8}", t):
        x = w.lower()
        if x.endswith("male") or ((loose and w[0].isupper() or "/" in t) and x[0] == "m" and _ratio(x, "male") >= 0.75
                                  and x not in ("made", "mail", "mile", "mate")):
            return "Male"
    return None


def _relation_line(t: str) -> tuple[str, str] | None:
    """("father", "UMMAR ALI MIYA") from "Father : UMMAR ALI MIYA", "Fatser: Abdus Heo", "ather UMMAR"."""
    if m := REL_RE.search(t):
        return REL_NAME[m[1].upper()], m[2]
    if m := re.match(r"^\W*([SDWC])\s?O\b\s*[:\-]?\s*(.+)$", t.strip(), re.I):
        return REL_NAME[m[1].upper()], m[2]
    m = re.match(r"^\W*([A-Za-z]{4,8})\s*[:;\-]?\s+(.+)$", t.strip())
    if m:
        for kin in ("father", "husband", "mother", "guardian"):
            if _ratio(m[1], kin) >= 0.7 or kin.endswith(m[1].lower()):
                return kin, m[2]
    return None


def _tidy_name(t: str) -> str:
    """One clean reading of a name Mirage read twice: adjacent near-copies keep the longer word, and a
    second read of the whole name ("Tarun Singh Bhado arun Singh Bhadouriye") keeps the fuller one."""
    words: list[str] = []
    t = re.sub(r"(?<=[A-Za-z])/(?=[a-z])", "", t)  # "Mo/d Tortba": a letter read as a slash
    for w in re.findall(r"[A-Za-z][A-Za-z.']*", t):
        if words and _ratio(words[-1], w) >= 0.75:
            if len(w) > len(words[-1]):
                words[-1] = w
            continue
        words.append(w)
    for k in range(2, len(words)):
        if _ratio(words[k], words[0]) >= 0.75:
            first, second = words[:k], words[k:]
            words = [first[0]] + second[1:] if len(" ".join(second)) >= len(" ".join(first)) else first
            break
    return " ".join(words)


def _aadhaar_name_ok(name: str) -> bool:
    words = name.split()
    if not 1 <= len(words) <= 5 or garbled(name) or any(ch.isdigit() for ch in name) or _is_govt_line(name):
        return False
    if sum(len(w.strip(".'")) <= 2 for w in words) > 1 or max(len(w) for w in words) < 4:
        return False  # "RT HTETE S NEG Ad": a Hindi line read as letters
    if not words[0][0].isupper() or len(re.sub(r"[^A-Za-z]", "", name)) < 4:
        return False
    places = {p.lower() for p in M.PLACES}
    for w in words:
        x = w.lower().strip(".'")
        if x in NOT_A_NAME or x in RELATION_WORDS or x in places or (w[0].islower() and len(x) < 3):
            return False
        if re.search(r"dob|birth|male|name|address|house|ward|road|nagar|gali|india", x):
            return False
        if re.search(r"[a-z][A-Z]", w) and not re.fullmatch(r"(?:[A-Z][a-z]{2,}){2}", w):
            return False  # "TmEnt", "KaronaKuTar", "HOuSE"
        if re.search(r"(.)\1\1", x) or re.search(r"[^aeiouy.']{5,}", x) or (len(x) >= 3 and not re.search(r"[aeiouy]", x)):
            return False  # "NRIIIHR", consonants only: a Hindi line read as letters
    return True


def aadhaar_fields(texts: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    texts = [re.sub(r"\b([SDWC])\1(?=\s*/\s*O\b)", r"\1", t, flags=re.I) for t in texts]  # "DD/O" read twice
    govt = next((i for i, t in enumerate(texts) if _is_govt_line(t)), -1)
    # lines that cannot hold the holder's name: with digits, the address block, relation lines
    address_at = next((i for i, t in enumerate(texts) if re.match(r"^\W*a[dg]?d?[re]+[es]*s+\b", t.strip(), re.I)
                       or _ratio(re.sub(r"[^a-z]", "", t.lower()), "address") >= 0.8), None)

    def blocked(j: int) -> bool:
        t = texts[j]
        return (any(ch.isdigit() for ch in t) or bool(_relation_line(t)) or bool(_gender_in(t))
                or (address_at is not None and address_at <= j <= address_at + 5))
    anchor = next((i for i, t in enumerate(texts) if i > govt and (
        re.search(r"dob|d\.o\.b|year of|birth|\bmobile\b", t, re.I) or _gender_in(t))), None)

    # name: under a "Name" heading, else the line just above the date of birth, else the first clean
    # name under "Government of India"
    name = None
    for i, t in enumerate(texts[:-1]):
        if re.search(r"(?:^|/)\s*name\s*:?\s*$", t, re.I):
            cand = _tidy_name(texts[i + 1])
            nxt = texts[i + 2].strip() if i + 2 < len(texts) else ""
            if re.fullmatch(r"[A-Z][a-z]+", nxt) and i + 3 < len(texts) and i + 3 == anchor:
                cand += " " + nxt  # "Bharat" / "Maker" read as two lines
            if _aadhaar_name_ok(cand):
                name = cand
                break
    if not name and anchor is not None:
        for j in range(anchor - 1, max(govt, anchor - 5), -1):
            if blocked(j):
                continue
            cand = _tidy_name(texts[j])
            if _aadhaar_name_ok(cand):
                name = cand
                break
    if not name:
        for j in range(govt + 1, len(texts)):
            cand = _tidy_name(texts[j])
            if not blocked(j) and _aadhaar_name_ok(cand) and len(cand.split()) >= 2:
                name = cand
                break
    if name:
        out["name"] = name

    for t in texts:
        if rel := _relation_line(t):
            kin, who = rel
            who = _tidy_name(who.split(",")[0])
            if _aadhaar_name_ok(who):
                out["relation"] = f"{kin} {who}" if kin.endswith(" of") else f"{who} ({kin})"
                out["relative"] = (who, kin)
                break

    genders = [g for t in texts if (g := _gender_in(t))]
    if genders:
        out["gender"] = max(set(genders), key=genders.count)

    # the card number: Verhoeff-valid first, then not starting with 0 or 1, then the most often printed
    numbered = [re.sub(r"\b(\d{4}) \1\b", r"\1", t) for t in texts
                if not re.search(r"\bv\s?i\s?d\b|virtual", t, re.I)]  # never the VID; "4072 4072" read twice
    found = ["".join(m.groups()) for t in numbered for m in STRICT12_RE.finditer(t)]
    found += ["".join(m.groups()) for t in numbered for m in ID12_RE.finditer(t)]
    found += [m[0] for t in numbered for m in re.finditer(r"(?<!\d)\d{12}(?!\d)", t)]
    found = [n for n in found if n.isdigit() and len(n) == 12]
    if found:
        best = max(dict.fromkeys(found), key=lambda n: (verhoeff_ok(n), n[0] not in "01", found.count(n), -found.index(n)))
        out["id_number"] = _mask(best)
        out["id_checked"] = verhoeff_ok(best)

    for t in texts:  # a phone only where the card says it is one ("Mobile No.: 98...")
        if re.search(r"mobile|\bmob\b|phone", t, re.I) and (m := PHONE_RE.search(re.sub(r"[\s-]", "", t))):
            out["phone"] = m[1]
            break
    return out


def _plausible_birth(dob: str) -> bool:
    m = re.search(r"((?:19|20)\d\d)\b", dob or "")
    return bool(m) and date.today().year - 110 <= int(m[1]) <= date.today().year


def apply_aadhaar(f: dict[str, Any], texts: list[str]) -> None:
    """Card fields re-read the Aadhaar way; replaces what the generic rules guessed."""
    a = aadhaar_fields(texts)
    if a.get("name"):
        f["name"] = a["name"]
    elif f.get("name") and not _aadhaar_name_ok(f["name"]):
        f.pop("name")
    for k in ("relation", "gender", "id_number", "phone"):
        if a.get(k):
            f[k] = a[k]
    if not a.get("phone"):
        f.pop("phone", None)  # digits of the VID or the card number, not a phone
    if not f.get("address") or (f.get("pincode") or "") not in re.sub(r"\s", "", f["address"]):
        f.pop("pincode", None)
    if not a.get("relation"):
        f.pop("relation", None)  # the generic reading of a misread S/O line
    if not f.get("date_of_birth") or not _plausible_birth(f["date_of_birth"]):
        f.pop("date_of_birth", None)
        f.pop("age", None)
        for t in texts:  # "Year of Birth :1994", "DOB 17/06/1995" next to a misread label
            if re.search(r"dob|birth|year of", t, re.I):
                m = DATE_RE.search(t) or re.search(r"(?<!\d)(\d{2}/(?:19|20)\d\d)\b", t) or \
                    re.search(r"\b((?:19|20)\d\d)\b", t)
                if m and _plausible_birth(m[0]):
                    f["date_of_birth"] = m[0]
                    break
    if f.get("date_of_birth") and "age" not in f:
        f["age"] = date.today().year - int(re.search(r"(\d{4})", f["date_of_birth"])[1])
    if f.get("vid") and f.get("id_number") and f["vid"].replace(" ", "").startswith(f["id_number"].replace(" ", "")):
        f.pop("vid")  # the card number read twice in a row, not a VID
    # who is on the card: the holder and the parent/husband, nobody else
    people = []
    if f.get("name"):
        people.append({"name": f["name"], "role": "holder", "address": None})
    if a.get("relative"):
        who, kin = a["relative"]
        people.append({"name": who, "role": "parent" if kin.endswith(" of") else kin, "address": None})
    else:
        people += [p for p in f.get("people") or [] if p.get("role") in MINOR_ROLES]
    f["people"] = people
    # UIDAI's own details printed on every card are not the holder's
    f["emails"] = [x for x in f.get("emails") or [] if "uida" not in x.lower()]
    f["websites"] = [x for x in f.get("websites") or [] if "uida" not in x.lower()]
    f["organisations"] = [x for x in f.get("organisations") or []
                          if not re.search(r"identi|authority|uniq|aadhaar", x, re.I)]
    f["places"] = [x for x in f.get("places") or [] if x.lower() != "india"]
    f["phones"] = []
    f["references"] = [x for x in f.get("references") or [] if "enrol" in x.lower()]
    f["dates"] = [d for d in f.get("dates") or [] if d == f.get("date_of_birth")]
    f["labels"] = {k: v for k, v in (f.get("labels") or {}).items() if k in KNOWN_LABELS | HEADINGS}


def document_type(text: str) -> str:
    low = text.lower()
    if any(w in low for w in PAN_WORDS) or (PAN_RE.search(text) and re.search(
            r"income|tax|permanent|account", low) and not STRICT12_RE.search(text)):
        return "PAN card"
    if any(w in low for w in AADHAAR_WORDS) or looks_like_aadhaar(text.split("\n")):
        return "Aadhaar card"
    if "aadhaar" not in low and "aadhar" not in low and looks_like_passport(text.split("\n")):
        return "Passport"
    for kind, words in DOC_TYPES:
        if kind == "Agreement":  # before the catch-all kinds: resume, invoice, letter, e-mail ...
            if more := M.more_type(text):
                return more
        if any(w in low for w in words):
            return kind
    if ID12_RE.search(text) and (VID_RE.search(text) or REL_RE.search(text)):
        return "Aadhaar card"  # its 4-4-4 number with a VID or an S/O line: the back of an Aadhaar card
    return "PAN card" if PAN_RE.search(text) else (M.more_type(text) or "Document")


def _clean_name(raw: str) -> str | None:
    raw = raw.split(",")[0]
    words = []
    for w in raw.split():
        if w.lower().strip(".,") in NAME_STOP or w.lower().strip(".,") in ROLES:
            break
        words.append(w.strip(",;:"))
    name = " ".join(words).strip(" .,")
    if not name or len(name.replace(".", "").replace(" ", "")) < 3 or any(ch.isdigit() for ch in name):
        return None
    if any(w.lower().strip(".") in NOT_A_NAME for w in name.split()):
        return None
    return name.title() if name.isupper() else name


def people(texts: list[str], labelled: dict[str, str], holder: str | None, kind: str) -> list[dict]:
    """[{name, role, address}] for everyone named: the card holder, Mr/Mrs/Shri/Smt names, 'I, <name>,'
    in a declaration, 'son/daughter/wife of <name>', and labels such as 'Tenant: <name>'."""
    flat = " ".join(texts)
    found: list[dict] = []

    def add(name, role=None, at=None, start=None):
        name = _clean_name(name or "")
        if not name:
            return
        address = None
        if start is not None and RELATIVE_BEFORE.search(flat[max(0, start - 25):start]):
            at = None  # 'son of Late X': X is the relative, whatever follows is about the first person
        if at is not None:  # 'residing at ...' just after the name belongs to that person
            if m := RESIDING_RE.search(flat[at:at + 220]):
                address = re.split(r",?\s+(?:do|does|am|is|who|aged|hereby)\b", m[1], maxsplit=1)[0]
                if pin := PIN_RE.search(address):
                    address = address[:pin.end()]
                address = address.strip(" ,.")
            if not role and (m := re.search(r"hereinafter\s+(?:called|referred to as|known as)\s+(?:the\s+)?[\"'(]*"
                                            r"([A-Za-z]+(?: party)?)", flat[at:at + 320], re.I)):
                role = m[1].lower()
        pos = flat.find(name.split()[0]) if start is None else start
        found.append({"name": name, "role": role, "address": address, "pos": pos if pos >= 0 else len(flat)})

    if holder:
        add(holder, "holder" if kind in CARD_TYPES else None)
    for k, v in labelled.items():
        role = "attorney" if re.search(r"attorney|counsel|advocate", k) else next((r for r in ROLES if r in k), None)
        if role or "name" in k.split():
            if k in ("father's name", "fathers name", "father name"):
                role = "father"
            add(v, role)
    for m in re.finditer(rf"\b{HONORIFIC}\s+{NAME}", flat):
        add(m[1], None, m.end(), m.start())
    for m in re.finditer(rf"\bI,?\s+{NAME}\s*,", flat):
        add(m[1], "deponent" if kind == "Affidavit" else "declarant", m.end(), m.start())
    for m in re.finditer(rf"\b(son|daughter|wife|husband)\s+of\s+(?:{HONORIFIC}\s+)?{NAME}", flat, re.I):
        add(m[2], {"son": "parent", "daughter": "parent", "wife": "husband", "husband": "wife"}[m[1].lower()])
    for m in REL_RE.finditer(flat):
        add(m[2], {"S": "parent", "D": "parent", "W": "husband", "C": "care of"}[m[1].upper()])

    # one entry per person: 'Priya Nai' read once and 'Priya Nair' read again are the same person
    from difflib import SequenceMatcher
    out: list[dict] = []
    for p in found:
        key = re.sub(r"[^a-z]", "", p["name"].lower())
        same = next((o for o in out if SequenceMatcher(None, key, re.sub(r"[^a-z]", "", o["name"].lower())).ratio() >= 0.85
                     or key in re.sub(r"[^a-z]", "", o["name"].lower())), None)
        if same is None:
            out.append(dict(p))
        else:
            if len(p["name"]) > len(same["name"]):  # the fuller reading of the name
                same["name"] = p["name"]
            same["role"] = same["role"] or p["role"]
            same["address"] = same["address"] or p["address"]
            same["pos"] = min(same["pos"], p["pos"])
    out.sort(key=lambda o: o["pos"])
    for o in out:
        del o["pos"]
    return out


MINOR_ROLES = {"parent", "husband", "wife", "father", "mother", "care of", "witness", "notary", "advocate"}


def sentences(texts: list[str]) -> list[str]:
    """The text as sentences and clauses (numbered clauses and 'Label: value' lines stay separate)."""
    flat = re.sub(ABBREV, lambda m: m[1] + "\u2024", "\n".join(texts))
    parts = re.split(r"(?<=[.;])\s+(?=[A-Z0-9(])|(?<=[a-z][.;])(?=[A-Z][a-z])|\n(?=\(?\d{1,2}[.)]\s)|\n(?=[A-Z][A-Za-z ]{1,25}:)", flat)
    return [" ".join(p.replace("\u2024", ".").split()) for p in parts if len(p.split()) >= 2]


def fields(lines: list[dict], show_full_numbers: bool = False) -> dict[str, Any]:
    """{field: value} for everything recognisable, plus the document type and Label: value pairs."""
    show_full_numbers = True  # numbers are never masked
    texts = [fix_digits(ln["text"]) for ln in lines]
    joined = "\n".join(texts)
    low = joined.lower()
    f: dict[str, Any] = {}
    f["document"] = document_type(joined)

    labelled: dict[str, str] = {}
    for i, t in enumerate(texts):
        m = LABEL_RE.match(t)
        if m and not DATE_RE.fullmatch(t.strip()) and not PIN_RE.search(t):
            key = _label_key(m[1])
            if f["document"] in CARD_TYPES and key not in KNOWN_LABELS | HEADINGS:
                key = None
            if key and re.search(r"[A-Za-z0-9]", m[2]):
                labelled.setdefault(key, m[2].strip())
        elif t.strip(" :").lower() in HEADINGS and i + 1 < len(texts) and texts[i + 1].strip(" :").lower() not in HEADINGS:
            labelled.setdefault(t.strip(" :").lower(), texts[i + 1].strip())

    # date of birth (or year of birth) and age
    dob_i = None
    for i, t in enumerate(texts):
        tl = t.lower()
        if "birth" in tl or re.search(r"\bdob\b", tl) or "d.o.b" in tl:
            m = DATE_RE.search(t) or re.search(r"\b((?:19|20)\d\d)\b", t)
            if not m and i + 1 < len(texts):
                m = DATE_RE.search(texts[i + 1])
            if m:
                dob_i = i
                f["date_of_birth"] = m[0]
                break
    if "date_of_birth" not in f and f["document"] in CARD_TYPES:
        for i, t in enumerate(texts):
            if (m := DATE_RE.search(t)) and "issue" not in t.lower():
                dob_i, f["date_of_birth"] = i, m[0]
                break
    if "date_of_birth" in f:
        m = DATE_RE.search(f["date_of_birth"])
        try:
            born = date(int(m[3]), int(m[2]), int(m[1])) if m else date(int(f["date_of_birth"]), 7, 1)
            today = date.today()
            f["age"] = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
        except (ValueError, TypeError):
            pass

    if m := re.search(r"\b(female|male|transgender)\b", low):
        f["gender"] = m[1].capitalize()

    # name: a "Name:" label, else the line just above the date of birth (Aadhaar front),
    # else the line under the "Name" heading (PAN card), else the first name-like line
    name = next((v for k, v in labelled.items() if k in ("name", "full name", "holder name", "card holder")), None)
    if not name and dob_i is not None:
        name = next((texts[j] for j in range(dob_i - 1, max(-1, dob_i - 4), -1)
                     if _is_name(texts[j]) and (f["document"] not in CARD_TYPES or _is_card_name(texts[j]))), None)
    if not name and f["document"] in CARD_TYPES:  # e-Aadhaar letters: the name is above "Mobile No."
        anchor = next((i for i, t in enumerate(texts) if re.search(
            r"\bmobile\b|year of birth|\bdob\b|\b(?:fe)?male\b", t, re.I)), None)
        if anchor is not None:
            name = next((texts[j] for j in range(anchor - 1, max(-1, anchor - 4), -1) if _is_card_name(texts[j])), None)
    if not name:
        for i, t in enumerate(texts[:-1]):
            if t.strip().lower() == "name" and _is_name(texts[i + 1]):
                name = texts[i + 1]
                break
    if not name and f["document"] in CARD_TYPES:
        name = next((t for t in texts if _is_card_name(t)), None)
    if name:
        f["name"] = name.strip(" ,.")

    # everyone named on it, with their part (tenant, deponent, witness ...), and its dates and amounts
    f["people"] = people(texts, labelled, f.get("name"), f["document"])
    if not f.get("name") and f["people"] and f["document"] not in CARD_TYPES:
        main = [p for p in f["people"] if p.get("role") not in MINOR_ROLES] or f["people"]
        f["name"] = main[0]["name"]
    f["dates"] = list(dict.fromkeys(m[0] for m in DATE_RE.finditer(joined)))
    f["amounts"] = list(dict.fromkeys(" ".join(m[0].split()) for m in AMOUNT_RE.finditer(joined)))
    f["sentences"] = sentences(texts)

    # what any document can carry: e-mails, phones, websites, organisations, places, addresses,
    # reference numbers, written dates, money; resume sections; e-mail/letter headers; court and case
    g = M.extract(texts, f["document"])
    if g.get("resume_name") and not f.get("name"):
        f["name"] = g["resume_name"]
        f["people"].insert(0, {"name": g["resume_name"], "role": "candidate", "address": None})
    g.pop("resume_name", None)
    for p in g.pop("parties", []):  # plaintiff, defendant ... of a court case
        if not any(_clean_name(p["name"]) == o["name"] for o in f["people"]):
            f["people"].append({"name": p["name"], "role": p["role"], "address": None})
    f["dates"] = list(dict.fromkeys(f["dates"] + g.pop("word_dates", [])))
    f["amounts"] = list(dict.fromkeys(f["amounts"] + [x for x in g.pop("money", []) if x not in " ".join(f["amounts"])]))
    if f["document"] in CARD_TYPES and g.get("phones"):
        g["phones"] = [x for x in g["phones"] if PHONE_RE.fullmatch(re.sub(r"[\s.\-()]", "", x))]
    if not show_full_numbers and g.get("phones"):
        g["phones"] = [mask_text(x) for x in g["phones"]]
    if not f.get("address") and g.get("us_addresses") and not any(p.get("address") for p in f["people"]):
        f["address"] = g["us_addresses"][0]
    if not f.get("phone") and g.get("phones"):
        f["phone"] = ", ".join(g["phones"])
    f.update(g)

    # father / husband / care-of (S/O, D/O, W/O, C/O)
    for t in texts:
        m = REL_RE.search(t)
        rel = m and m[2].strip(" ,.")
        if m and len(re.sub(r"[^A-Za-z]", "", rel)) >= 4 and not garbled(rel):
            f["relation"] = f"{REL_NAME[m[1].upper()]} {rel}"
            break
        if (m := FATHER_RE.match(t)) and not garbled(m[2]):
            f["relation"] = f"{m[2].strip(' ,.')} ({m[1].lower()})"
            break
    # a holder's surname misread by a letter ("Varun Kumar Ger") is spelt as in the father's name ("Narender Gera")
    if f.get("name") and f.get("relation") and f["document"] in CARD_TYPES:
        mine, theirs = f["name"].split(), re.findall(r"[A-Za-z]+", f["relation"].split("(")[0])
        if len(mine) >= 2 and theirs and mine[-1].lower() != theirs[-1].lower() and len(theirs[-1]) >= 3 and \
                difflib.SequenceMatcher(None, mine[-1].lower(), theirs[-1].lower()).ratio() >= 0.75:
            fixed = theirs[-1].upper() if mine[-1].isupper() else theirs[-1].capitalize()
            f["name"] = " ".join(mine[:-1] + [fixed])
            for p in f.get("people") or []:
                if p.get("role") == "holder":
                    p["name"] = " ".join(p["name"].split()[:-1] + [fixed.capitalize()])
    for k in ("father's name", "father name", "fathers name", "husband's name", "husband name", "guardian"):
        if k in labelled:
            f["relation"] = f"{labelled[k]} ({k.replace(' name', '').replace(chr(39) + 's', '')})"

    # address: from the "Address" label (or an S/O, C/O line) down to the line with the pincode
    start = next((i for i, t in enumerate(texts) if re.match(r"^\s*address\b", t, re.I)), None)
    if start is None:
        start = next((i for i, t in enumerate(texts) if REL_RE.match(t.strip())), None)
    if start is not None:
        parts = []
        for t in texts[start:start + 8]:
            body = re.sub(r"^\s*address\s*[:\-.,]?\s*", "", t, flags=re.I).strip(" .,:;")
            if parts and (ID12_RE.search(t) or "www" in t.lower() or
                          LABEL_RE.match(t) and not REL_RE.match(t) and not PIN_RE.search(t)):
                break
            if body:
                parts.append(body)
            if PIN_RE.search(t):
                break
        if parts:
            f["address"] = re.sub(r"\s*,[\s,]*", ", ", ", ".join(parts)).strip(" ,")
    card_text = VID_RE.sub(" ", ID12_RE.sub(" ", joined)) if f["document"] in CARD_TYPES else ""
    if m := PIN_RE.search(f.get("address") or card_text):  # an agreement's pincodes belong to its people
        f["pincode"] = m[1] + m[2]

    # numbers (masked unless asked otherwise)
    # a VID is printed after "VID"; any other 16 digits are a misread or doubled number
    vid_line = re.compile(r"\bv\s?i\s?d\b|virtual", re.I)
    for t in texts:
        if vid_line.search(t) and (m := VID_RE.search(t)):
            f["vid"] = _mask("".join(m.groups()), show_full_numbers)
            break
    rest = "\n".join(VID_RE.sub(" ", t) if vid_line.search(t) else t for t in texts)
    # the card number: the 12-digit number printed most often (front and back), else the first;
    # numbers printed the usual way ("1234 5678 9012") before ones read run together
    seen = ["".join(m.groups()) for m in STRICT12_RE.finditer(rest)] or \
           ["".join(m.groups()) for m in ID12_RE.finditer(rest)]
    seen = [n for n in seen if n != (f.get("pincode") or "")]
    if seen:
        f["id_number"] = _mask(max(seen, key=lambda n: (seen.count(n), -seen.index(n))), show_full_numbers)
    if m := PAN_RE.search(joined):
        f["pan_number"] = m[0] if show_full_numbers else "XXXXXX" + m[0][-4:]
    if m := PHONE_RE.search(rest):
        f["phone"] = m[1] if show_full_numbers else "XXXXXX" + m[1][-4:]

    if not show_full_numbers:
        labelled = {k: mask_text(v) for k, v in labelled.items()}
        f["sentences"] = [mask_text(x) for x in f["sentences"]]
    f["labels"] = labelled
    if f["document"] == "Aadhaar card":
        apply_aadhaar(f, texts)
    if f["document"] == "Passport":
        p = passport_fields(texts)
        if p.get("passport_no") and not show_full_numbers:
            p["passport_no"] = p["passport_no"][0] + "XXX" + p["passport_no"][-4:]
        for k, v in p.items():
            f[k] = v
        if p.get("name"):
            f["people"] = [x for x in f.get("people") or [] if x.get("role") != "holder"]
            f["people"].insert(0, {"name": p["name"].title(), "role": "holder", "address": None})
        f.pop("id_number", None)
        if m := DATE_RE.search(f.get("date_of_birth") or ""):
            try:
                born, today = date(int(m[3]), int(m[2]), int(m[1])), date.today()
                f["age"] = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
            except ValueError:
                pass
    drop_garbled(f)
    return f


# ---------------------------------------------------------------- answering

LABELS = {"name": "Name", "relation": "Father / husband / care of", "date_of_birth": "Date of birth", "age": "Age",
          "gender": "Gender", "address": "Address", "pincode": "Pincode", "id_number": "Card number",
          "vid": "VID", "pan_number": "PAN", "phone": "Phone", "document": "Document", "people": "People named",
          "dates": "Dates", "amounts": "Amounts", "emails": "E-mail", "phones": "Phone numbers", "websites": "Websites",
          "organisations": "Organisations", "places": "Places", "us_addresses": "Addresses", "references": "Reference numbers",
          "case_title": "Case", "court": "Court", "from": "From", "to": "To", "subject": "Subject",
          "passport_no": "Passport number", "surname": "Surname", "given_names": "Given names",
          "nationality": "Nationality", "place_of_birth": "Place of birth", "place_of_issue": "Place of issue",
          "date_of_issue": "Date of issue", "date_of_expiry": "Date of expiry", "country_code": "Country code"}
GENERIC_ASK = [  # (field, words in the question), tried when the question is not about a card field
    ("emails", ("email", "e-mail", "mail id", "mail")),
    ("phones", ("phone", "mobile", "contact number", "telephone", "tel")),
    ("websites", ("website", "web site", "url", "link", "linkedin", "github")),
    ("organisations", ("company", "companies", "organisation", "organization", "employer", "firm", "college",
                       "university", "school", "bank", "hospital", "institute", "corporation")),
    ("places", ("place", "places", "city", "location", "country", "state", "where")),
    ("references", ("case number", "case no", "invoice number", "invoice no", "reference", "policy number",
                    "account number", "registration number", "ref no", "file number", "claim number")),
    ("case_title", ("case", "parties to the case", "versus")),
    ("court", ("court", "which court")),
    ("from", ("from", "sender", "who sent", "written by")),
    ("to", ("to whom", "recipient", "addressed to", "sent to")),
    ("subject", ("subject", "about what", "regarding")),
    ("dates", ("dates", "date", "when", "dated")),
    ("amounts", ("amount", "amounts", "total", "price", "cost", "fee", "salary", "paid", "how much")),
]
ASK = [  # (field, words in the question that ask for it), checked in this order
    ("passport_no", ("passport number", "passport no")),
    ("date_of_expiry", ("expiry", "expire", "expires", "valid until", "valid till", "validity")),
    ("date_of_issue", ("date of issue", "issue date", "issued on", "when was it issued")),
    ("place_of_issue", ("place of issue", "issued at", "issued in", "where was it issued")),
    ("place_of_birth", ("place of birth", "birthplace", "birth place", "where was he born", "where was she born")),
    ("nationality", ("nationality", "citizen", "citizenship")),
    ("surname", ("surname", "last name", "family name")),
    ("given_names", ("given name", "first name")),
    ("pincode", ("pincode", "pin code", "pin", "postal", "zip")),
    ("vid", ("vid", "virtual id")),
    ("pan_number", ("pan",)),
    ("phone", ("phone", "mobile", "contact")),
    ("relation", ("father", "husband", "guardian", "s/o", "d/o", "w/o", "c/o", "care of", "parent", "son of",
                  "daughter of", "wife of")),
    ("address", ("address", "where", "live", "lives", "residence", "location", "city", "state", "district")),
    ("age", ("age", "how old")),
    ("date_of_birth", ("dob", "birth", "born", "birthday")),
    ("gender", ("gender", "sex", "male", "female")),
    ("id_number", ("aadhaar number", "aadhar number", "uid", "id number", "card number", "number")),
    ("name", ("name", "who", "whose", "holder")),
    ("document", ("what document", "which document", "type of", "what card", "which card", "what is this")),
]
SKIP_WORDS = {"what", "is", "the", "of", "in", "on", "this", "card", "a", "an", "and", "his", "her", "their",
              "tell", "me", "give", "show", "please", "find", "read", "which", "are", "it", "who", "s", "whose",
              "when", "where", "how", "much", "many", "does", "did", "do", "was", "were", "has", "have", "to", "for",
              "by", "at", "with", "as", "be", "there", "any", "all", "document", "documents", "about", "mentioned"}


def _stem(word: str) -> str:
    """Crude stem so 'rented', 'rents' and 'rent' meet; enough for matching a question to a sentence."""
    w = word.lower()
    for end in ("ing", "ed", "es", "s"):
        if len(w) > len(end) + 3 and w.endswith(end):
            return w[: -len(end)]
    return w


def _stem_set(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower())}


def best_sentences(words: list[str], f: dict[str, Any], lines: list[dict]) -> list[tuple[int, str]]:
    """(words matched, sentence) for the sentences sharing the most question words, best first."""
    scored = []
    for s in f.get("sentences") or [ln["text"] for ln in lines]:
        have = _stem_set(s)
        score = sum(1 for w in dict.fromkeys(words) if _stem(w) in have)
        if score:
            scored.append((score / (1 + 0.01 * len(s)), score, s))
    scored.sort(reverse=True)
    best = scored[0][1] if scored else 0
    return [(sc, s) for _, sc, s in scored[:3] if sc >= max(1, best - 1)]


FIELD_WORDS = {w for _, ws in ASK for phrase in ws for w in phrase.split()}


def answer(question: str, f: dict[str, Any], lines: list[dict]) -> dict[str, Any]:
    q = " " + " ".join(re.findall(r"[a-z0-9/']+", question.lower())) + " "
    wanted: list[str] = []
    for field, words in ASK:
        if any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", q) for w in words):
            # "father's name" asks for the father, not the card holder's name
            if field == "name" and "relation" in wanted and not re.search(r"\band\b", q):
                continue
            if field == "date_of_birth" and "age" in wanted:
                continue
            explicit = re.search(r"aadha+r|uid|id number|card number", q)
            if field == "id_number" and not explicit and (wanted or f.get("document") not in CARD_TYPES):
                continue
            wanted.append(field)
    def at(field):
        hits = [m.start() for w in dict(ASK)[field] for m in re.finditer(rf"(?<![a-z]){re.escape(w)}(?![a-z])", q)]
        return min(hits) if hits else 0
    wanted.sort(key=at)
    if not wanted and not q.strip():
        wanted = [k for k in ("name", "date_of_birth", "gender", "address", "id_number") if k in f]

    found = [{"field": k, "label": LABELS[k], "value": f[k]} for k in wanted if f.get(k) not in (None, "")]
    missing = [LABELS[k] for k in wanted if f.get(k) in (None, "")]
    if "age" in wanted and "age" in f and f.get("date_of_birth"):
        found = [x if x["field"] != "age" else {**x, "value": f"{f['age']} (born {f['date_of_birth']})"} for x in found]

    # a part someone plays in the document: "who is the tenant", "landlord's address"
    # 'employee id', 'tenant number' are labels, not a question about who the employee is
    roles = [r for r in ROLES if re.search(rf"(?<![a-z]){r}s?(?![a-z])(?!'?s? (?:id|no|number|code))", q)]
    cast = [p for p in f.get("people") or [] if p.get("role") in roles or
            (p.get("role") == "groom" and "bridegroom" in roles) or (p.get("role") == "bridegroom" and "groom" in roles)]
    if cast and not (set(roles) <= {"father", "husband", "wife", "mother"} and "relation" in wanted and f.get("relation")):
        wanted = [k for k in wanted if k not in ("name", "relation", "address", "id_number")]
        found = [x for x in found if x["field"] in wanted]
        for p in cast:
            if re.search(r"address|where|live|resid", q):
                found.append({"field": "person", "label": f"{p['role'].title()}'s address ({p['name']})",
                              "value": p.get("address") or "not printed next to the name"})
            else:
                found.append({"field": "person", "label": p["role"].title(), "value": p["name"]})
        missing = [m for m in missing if m not in (LABELS["name"], LABELS["address"], LABELS["relation"])]
    elif [r for r in roles if r not in ("father", "mother", "husband", "wife", "holder")] and f.get("document") != "Document":
        role = next(r for r in roles if r not in ("father", "mother", "husband", "wife", "holder"))
        return {"answer": f"No {role} is named in this {f.get('document', 'document').lower()}.",
                "found": [], "asked_for": [role]}
    elif re.search(r"\b(parties|people|persons|everyone|who all|names|signator|involved)", q) and f.get("people"):
        wanted = []
        found = [{"field": "person", "label": (p.get("role") or "named").title(), "value": p["name"]}
                 for p in f["people"]]
        missing = []

    # "address" on a legal document: the addresses printed next to the people in it
    if "address" in wanted and not f.get("address") and any(p.get("address") for p in f.get("people") or []):
        found += [{"field": "person", "label": f"Address of {p['name']}" + (f" ({p['role']})" if p.get("role") else ""),
                   "value": p["address"]} for p in f["people"] if p.get("address")]
        missing = [m for m in missing if m != LABELS["address"]]

    words = [w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in SKIP_WORDS and len(w) > 1]
    # a longer question about a document ("what name was wrongly recorded") is about a sentence, not a field
    leftover = [w for w in words if w not in FIELD_WORDS and w not in ROLES]
    label_hit = any(w in re.findall(r"[a-z0-9]+", k) for k in (f.get("labels") or {}) for w in words)
    if leftover and not label_hit and f.get("document") not in CARD_TYPES and not any(x["field"] == "person" for x in found):
        best = best_sentences(words, f, lines)
        if best and best[0][0] >= 2 and any(_stem(w) in _stem_set(best[0][1]) for w in leftover):
            wanted, missing = [], []
            found = [{"field": "sentence", "label": "In the document", "value": s} for _, s in best]
    if not wanted and not found and re.search(r"\b(rent|deposit|amount|price|consideration|fee|fees|salary|loan|"
                                              r"paid|pay|cost|value|money|rupees|rs|charges?|advance|maintenance)\b", q):
        hits = [s for s in f.get("sentences") or [] if AMOUNT_RE.search(s)]
        keyed = [s for s in hits if any(_stem(w) in _stem_set(s) for w in words if w not in ("amount", "rs", "rupees"))]
        found = [{"field": "sentence", "label": "In the document", "value": s} for s in (keyed or hits)[:3]]

    if not found:  # an exact phrase for a field any document has ('who sent', 'case number', 'e-mail') wins
        for field, ws in GENERIC_ASK:
            if f.get(field) and any(" " in w and re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", q) for w in ws):
                v = f[field]
                found = [{"field": field, "label": LABELS[field], "value": ", ".join(v) if isinstance(v, list) else v}]
                break
    if not found:  # a printed label first ('Bill To', 'Due Date'), matched on word stems ('billed' ~ 'bill')
        qs = {_stem(w) for w in re.findall(r"[a-z0-9]+", q) if w not in SKIP_WORDS and len(w) > 1}
        scored = sorted(((len(qs & _stem_set(label)), label, value) for label, value in (f.get("labels") or {}).items()),
                        key=lambda x: (-x[0], len(x[1])))
        # asked for a card field this document lacks ('date of birth'): only a label with every asked word will do
        enough = (scored[0][0] == len(qs)) if (scored and wanted) else \
            bool(scored) and (scored[0][0] >= 2 or len(qs) == 1 or scored[0][0] == len(_stem_set(scored[0][1])))
        if scored and scored[0][0] and enough:
            best = scored[0][0]
            found = [{"field": "label", "label": label.title(), "value": value} for n, label, value in scored if n == best][:3]
    if found and wanted and all(x["field"] not in wanted for x in found):
        wanted, missing = [], []  # answered from the document's own words, not a card field
    if not found:  # a resume section ('skills', 'education') or a field any document can have ('email', 'company')
        for name, text in (f.get("sections") or {}).items():
            if re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", q) or (name.endswith("s") and name[:-1] in q.split()):
                found.append({"field": "section", "label": name.title(), "value": text})
        if not found and not wanted:  # single words ('date', 'where') only when no card field was asked for
            for field, ws in GENERIC_ASK:
                if f.get(field) and any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", q) for w in ws):
                    v = f[field]
                    found.append({"field": field, "label": LABELS[field], "value": ", ".join(v) if isinstance(v, list) else v})
                    break
        if found:
            wanted, missing = [], []

    if not wanted and not found:  # anything else: a "Label: value" printed on it, else the best matching sentences
        for label, value in (f.get("labels") or {}).items():
            if words and any(w in re.findall(r"[a-z0-9]+", label) for w in words):
                found.append({"field": "label", "label": label.title(), "value": value})
        if not found and words:
            found = [{"field": "sentence", "label": "In the document", "value": s}
                     for _, s in best_sentences(words, f, lines)]
    if found:
        text = "\n".join(f"{x['label']}: {x['value']}" for x in found)
        if missing:
            text += f"\n(I couldn't read the {' or '.join(m.lower() for m in missing)} on this image.)"
    elif missing:
        text = f"I couldn't read the {' or '.join(m.lower() for m in missing)} on this image."
    else:
        text = "I couldn't find that on this image. All the text I could read is listed below."
    return {"answer": text, "found": found, "asked_for": [LABELS[k] for k in wanted]}


def ask(images: list[Image.Image], question: str, show_full_numbers: bool = False,
        lines: list[dict] | None = None) -> dict[str, Any]:
    """Read one or more sides of a card and answer the question from what is printed on them.
    A follow-up question can pass the lines read the first time instead of the images."""
    if lines is None:
        lines = []
        for side, im in enumerate(images):
            for ln in read_lines(im):
                lines.append({**ln, "side": side})
    else:
        lines = [{"text": str(ln.get("text") or ""), "side": int(ln.get("side") or 0)} for ln in lines if ln.get("text")]
    f = fields(lines, show_full_numbers)
    out = answer(question, f, lines)
    shown = {k: v for k, v in f.items() if k not in ("labels", "sentences", "sections") and v not in (None, "", [])}
    for k, v in list(shown.items()):
        if isinstance(v, list) and v and not isinstance(v[0], dict):
            shown[k] = ", ".join(map(str, v))
    if shown.get("people"):
        shown["people"] = "; ".join(p["name"] + (f" ({p['role']})" if p.get("role") else "") for p in shown["people"])
    for k in ("dates", "amounts"):
        if shown.get(k):
            shown[k] = ", ".join(shown[k])
    return {**out, "question": question, "document": f["document"],
            "fields": [{"field": k, "label": LABELS.get(k, k), "value": v} for k, v in shown.items() if k != "document"],
            "labels": f.get("labels") or {},
            "lines": [{"text": ln["text"] if show_full_numbers else mask_text(ln["text"]), "side": ln["side"]}
                      for ln in lines],
            # what was read, unmasked, for follow-up questions from the same page (sent back as `lines`)
            "read_lines": [{"text": ln["text"], "side": ln["side"]} for ln in lines]}
