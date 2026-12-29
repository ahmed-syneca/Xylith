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
    """Top to bottom; pieces at the same height are joined left to right. The rows of a table
    (pieces marked table_row: (table, row)) stay whole lines, together, where the table starts."""
    rows_of_tables = sorted((i for i in items if i.get("table_row") is not None), key=lambda i: i["table_row"])
    if rows_of_tables:
        out = reading_order([i for i in items if i.get("table_row") is None])
        for n in dict.fromkeys(i["table_row"][0] for i in rows_of_tables):
            mine = [{"text": i["text"], "bbox": i["bbox"], "score": i["score"]}
                    for i in rows_of_tables if i["table_row"][0] == n]
            top = mine[0]["bbox"][1]
            at = next((k for k, ln in enumerate(out) if ln["bbox"][1] >= top - 2), len(out))
            out[at:at] = mine
        return out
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


def _overlap_words(a: dict, b: dict) -> tuple[list[str], list[str]]:
    """Words of two neighbouring pieces whose boxes overlap, the repeated part said once: the page was
    looked at twice and each look cut the line in a different place."""
    wa, wb = a["text"].split(), b["text"].split()
    if not wa or not wb or b["bbox"][0] >= a["bbox"][2] - 2:
        return wa, wb
    for m in range(min(len(wa), len(wb), 6), 0, -1):  # "Doe (P.E.)" at the end of one and the start of the next
        tail, head = wa[-m:], wb[:m]
        if all(x == y for x, y in zip(tail[1:], head[1:])) and (tail[0] == head[0] or (
                len(head[0]) >= 2 and tail[0].endswith(head[0]))):
            return wa, wb[m:]
    if len(wa[-1]) >= 2 and wb[0].startswith(wa[-1]) and wb[0] != wa[-1]:
        return wa[:-1], wb  # "DA" + "DATE:"
    return wa, wb


def _join(group: list[dict]) -> dict:
    if len(group) > 1:
        words, last = group[0]["text"].split(), group[0]
        for it in group[1:]:
            keep_a, keep_b = _overlap_words({**last, "text": " ".join(words[-6:])}, it)
            words = words[:max(0, len(words) - 6)] + keep_a + keep_b
            last = it
        text = " ".join(words)
    else:
        text = group[0]["text"]
    return {"text": text,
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
# "ICD-10 Code: E11.9", "Drawing No.: D-1042", "Part # : 7731": a label may hold digits and dashes when a colon ends it
COLON_LABEL_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 ./'()#&-]{1,40}?)\s*:\s*(.+)$")
LABEL_ONLY_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 ./'()#&-]{1,40}?)\s*:\s*$")  # its value is the next line
DATE_RE = re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.]((?:19|20)\d\d)\b")
ISO_DATE_RE = re.compile(r"\b((?:19|20)\d\d)-(\d{1,2})-(\d{1,2})\b")  # 1982-09-30, as hospital systems print it
# "Patient Name:", "Employee Name:" ...: the person the document is about
PERSON_NAME_LABEL = re.compile(r"^(?:patient|employee|customer|student|applicant|candidate|holder|card holder|member|"
                               r"insured|policy ?holder|account holder|client|beneficiary|consumer|passenger|guest)'?s? name$")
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


TO_LETTER = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B", "4": "A", "7": "T"})
TO_DIGIT = str.maketrans({"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7"})


def pan_number(raw_texts: list[str]) -> str | None:
    """The PAN, from the text as read (before digits are fixed: its last letter would be taken for one):
    five letters, four digits, a letter, with a misread letter or digit put right ('BJQPP55246' ->
    'BJQPP5524G'). The fourth letter says who holds it (P person, C company ...), which rules out
    other ten-letter words. Not the sample 'XXXXX0000X' of a specimen card."""
    after = next((i for i, t in enumerate(raw_texts) if re.search(r"account|number|pan\b", t, re.I)), 0)
    order = raw_texts[after:] + raw_texts[:after]  # the one under 'Permanent Account Number' first
    for t in order:
        for tok in re.findall(r"(?<![A-Za-z0-9])[A-Za-z0-9]{10}(?![A-Za-z0-9])", t.upper()):
            pan = tok[:5].translate(TO_LETTER) + tok[5:9].translate(TO_DIGIT) + tok[9].translate(TO_LETTER)
            if PAN_RE.fullmatch(pan) and pan[3] in "PCHABGJLFT" and not re.fullmatch(r"[X0]{10}", tok) \
                    and sum(c.isdigit() for c in tok[5:9]) >= 2 and sum(c.isalpha() for c in tok[:5]) >= 4:
                return pan
    return None


def fix_digits(text: str) -> str:
    """Letters read in place of digits inside numbers (199o -> 1990, 56OO38 -> 560038).
    Only runs of digits and look-alike letters that already hold at least 3 real digits are changed."""
    def fix(m):
        run = m[0]
        if re.match(r"[A-Za-z]-\d", run):
            return run  # a code with a letter in front ("S-468", "B-12"), not a misread number
        return run.translate(LOOKALIKE) if sum(ch.isdigit() for ch in run) >= 3 else run
    if " | " in text:  # '2018 | CGPA', '98450 12345 | Pune': a separator between spaces, not a misread 1
        return " | ".join(fix_digits(p) for p in text.split(" | "))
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
    if len(k) < 3 or len(k.split()) > 4 or garbled(raw):
        return None  # "Ed", or a sentence that happened to contain a colon
    return k


def drop_garbled(f: dict[str, Any]) -> None:
    """Removes misread values from the fields read off a document."""
    for k, v in list(f.items()):
        if k in ("document", "people", "sentences", "labels", "sections", "dates", "skills"):  # 'PostgreSQL', 'iOS' are skills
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
         "second party", "holder", "father", "mother", "husband", "wife", "guardian", "notary", "advocate",
         "patient", "doctor", "physician", "consultant", "surgeon", "referred by", "engineer", "inspector",
         "technician", "drawn by", "designed by", "checked by", "approved by", "prepared by", "verified by",
         "tested by", "reviewed by")
HONORIFIC = r"(?:Mr|Mrs|Ms|Miss|Shri|Sri|Smt|Kumari|Kum|Dr|Master|Late)\.?"
NAME = r"([A-Z][A-Za-z'.]*(?:[ \t]+[A-Z][A-Za-z'.]*){0,3})"
NAME_STOP = {"son", "daughter", "wife", "husband", "aged", "age", "residing", "resident", "r/o", "s/o", "d/o", "w/o",
             "hereinafter", "of", "the", "and", "at", "who", "is", "do", "hereby", "by", "occupation", "presently",
             "permanently", "having", "with", "in", "on", "to", "for", "from", "address", "this"}
AMOUNT_RE = re.compile(r"(?:\b(?:Rs\.?|INR|Rupees)|₹)\s*\d[\d,]*(?:\.\d+)?(?:\s*/-)?", re.I)
ABBREV = (r"\b(Rs|Mr|Mrs|Ms|Dr|No|Nos|Smt|Shri|Sri|St|Rd|Late|Kum|Sec|Vol|Ltd|Pvt|Co|vs|Inc|Corp|Ave|Gr|Jan|Feb|Mar|"
          r"Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|[A-Z])\.")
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
        if re.search(r"dob|birth|male|name|address|house|ward|road|nagar|gali|india|your|aadh|adhaar|aach|\bno\b", x):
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
    """The text as sentences and clauses (numbered clauses and 'Label: value' lines stay separate);
    a table's row ("W14x90 | Wide Flange Beam | 345.0") is a sentence of its own."""
    if any(" | " in t for t in texts):
        out, block = [], []
        for t in texts + [" | "]:
            if " | " in t:
                out += sentences(block) if block else []
                block = []
                if t != " | ":
                    out.append(" ".join(t.split()))
            else:
                block.append(t)
        return out
    texts = [re.sub(r"^(\s*\d{1,2})(?=[A-Z]{2})", r"\1. ", t) for t in texts]  # "1CONCRETE": note 1, its dot unread
    flat = re.sub(ABBREV, lambda m: m[1] + "\u2024", "\n".join(texts))
    parts = re.split(r"(?<=[.;])\s+(?=[A-Z0-9(])|(?<=[a-z][.;])(?=[A-Z][a-z])|\n(?=\(?\d{1,2}[.)]\s)|\n(?=[A-Z][A-Za-z ]{1,25}:)", flat)
    return [" ".join(p.replace("\u2024", ".").split()) for p in parts if len(p.split()) >= 2]


INNER_LABEL_RE = re.compile(r"(?:\s|(?<=\)))((?:[A-Z][A-Z.#/]+\s){0,2}[A-Z][A-Z.#/]+|Date|Time|Phone|Fax|Tel|Email|E-mail|Mobile|"
                            r"Scale|Sheet|Rev|Page)\s?:\s*\S")


def split_labels(part: str) -> list[str]:
    """'DRAWN BY: J. Doe (P.E.) DATE: 2026-04-21' -> ['DRAWN BY: J. Doe (P.E.)', 'DATE: 2026-04-21']."""
    first = part.find(":")
    if first < 0:
        return [part]
    out, rest, start = [], part, first + 1
    while (m := INNER_LABEL_RE.search(rest, start)) and len(m[1].split()) <= 3:
        out.append(rest[:m.start()].strip())
        rest, start = rest[m.start():].strip(), rest[m.start():].strip().find(":") + 1
    return [x for x in out + [rest.strip()] if x]


def fields(lines: list[dict], show_full_numbers: bool = False, tables: list[dict] | None = None,
           ents: list[dict] | None = None) -> dict[str, Any]:
    """{field: value} for everything recognisable, plus the document type and Label: value pairs.
    `tables` (layout.tables) are kept with the fields, for questions about their rows."""
    show_full_numbers = True  # numbers are never masked
    texts = [fix_digits(ln["text"]) for ln in lines]
    joined = "\n".join(texts)
    low = joined.lower()
    f: dict[str, Any] = {}
    f["document"] = document_type(joined)

    labelled: dict[str, str] = {}
    card = f["document"] in CARD_TYPES
    value_line = -1  # the line just used as a label's value
    for i, t in enumerate(texts):
        if i == value_line:
            continue
        if not card and (m := LABEL_ONLY_RE.match(t)) and i + 1 < len(texts):
            nxt = texts[i + 1].strip()  # "Total Billed Charges:" ... "$1301.00" further along the row
            key = _label_key(m[1])
            if key and nxt and not LABEL_ONLY_RE.match(nxt) and not COLON_LABEL_RE.match(nxt) and len(nxt) <= 80:
                labelled.setdefault(key, nxt)
                value_line = i + 1
            continue
        # "NPI: 1728394051 | Phone: (555) 019-8372": each part of a line split by | is its own label,
        # and so is each label of a title block line ("DRAWN BY: J. Doe DATE: 2026-04-21")
        for part in [t] if card else [x for p in re.split(r"\s+\|\s+", t) for x in split_labels(p)]:
            colon = None if card else COLON_LABEL_RE.match(part)
            m = colon or LABEL_RE.match(part)
            if m and not DATE_RE.fullmatch(part.strip()) and not PIN_RE.search(part) and not m[2].startswith("//"):
                key = _label_key(m[1])
                if (card or not colon) and key not in KNOWN_LABELS | HEADINGS:
                    key = None  # "SLIP-CRITICAL", "to be - a vehicle": a dash in a sentence, not a label
                if key and re.search(r"[A-Za-z0-9]", m[2]):
                    labelled.setdefault(key, m[2].strip())
        if not LABEL_RE.match(t) and t.strip(" :").lower() in HEADINGS and i + 1 < len(texts) \
                and texts[i + 1].strip(" :").lower() not in HEADINGS:
            labelled.setdefault(t.strip(" :").lower(), texts[i + 1].strip())

    # date of birth (or year of birth) and age
    dob_i = None
    for i, t in enumerate(texts):
        tl = t.lower()
        if "birth" in tl or re.search(r"\bdob\b", tl) or "d.o.b" in tl:
            m = DATE_RE.search(t) or ISO_DATE_RE.search(t) or re.search(r"\b((?:19|20)\d\d)\b", t)
            if not m and i + 1 < len(texts):
                m = DATE_RE.search(texts[i + 1]) or ISO_DATE_RE.search(texts[i + 1])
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
        iso = ISO_DATE_RE.search(f["date_of_birth"])
        try:
            born = (date(int(m[3]), int(m[2]), int(m[1])) if m else
                    date(int(iso[1]), int(iso[2]), int(iso[3])) if iso else date(int(f["date_of_birth"]), 7, 1))
            today = date.today()
            f["age"] = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
        except (ValueError, TypeError):
            pass

    if m := re.search(r"\b(female|male|transgender)\b", low):
        f["gender"] = m[1].capitalize()

    # name: a "Name:" label, else the line just above the date of birth (Aadhaar front),
    # else the line under the "Name" heading (PAN card), else the first name-like line
    name = next((v for k, v in labelled.items() if k in ("name", "full name", "holder name", "card holder")
                 or PERSON_NAME_LABEL.match(k)), None)
    pan_father = None
    if not name and f["document"] == "PAN card" and dob_i is not None:
        # an old PAN card prints, unlabelled, the holder's name and then the father's above the date of birth
        above: list[str] = []
        for j in range(dob_i - 1, max(-1, dob_i - 4), -1):
            if COLON_LABEL_RE.match(texts[j]) or not _is_card_name(texts[j]):
                break
            above.insert(0, texts[j])
        if len(above) >= 2:
            name, pan_father = above[-2], above[-1]
    if not name and dob_i is not None:
        name = next((texts[j] for j in range(dob_i - 1, max(-1, dob_i - 4), -1)
                     if not COLON_LABEL_RE.match(texts[j]) and _is_name(texts[j])
                     and (f["document"] not in CARD_TYPES or _is_card_name(texts[j]))), None)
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
    if name and not re.search(r"[<>]", name) and name.strip().lower() not in ("your name", "full name", "name here"):
        # "<FIRST> <SURNAME>", "Your Name": a sample card's placeholder
        f["name"] = name.strip(" ,.")

    # everyone named on it, with their part (tenant, deponent, witness ...), and its dates and amounts
    f["people"] = people(texts, labelled, f.get("name"), f["document"])
    if not f.get("name") and f["people"] and f["document"] not in CARD_TYPES:
        main = [p for p in f["people"] if p.get("role") not in MINOR_ROLES] or f["people"]
        f["name"] = main[0]["name"]
    f["dates"] = list(dict.fromkeys([m[0] for m in DATE_RE.finditer(joined)] + [m[0] for m in ISO_DATE_RE.finditer(joined)]))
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
    if pan_father and not f.get("relation"):
        f["relation"] = f"{pan_father.strip(' ,.')} (father)"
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
    if pan := pan_number([ln["text"] for ln in lines]):
        f["pan_number"] = pan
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
    if f["document"] in MEDICAL_TYPES:
        for k, v in medical_fields(texts, labelled).items():
            if k == "people":
                f["people"] = v + [p for p in f.get("people") or [] if not any(_same_person(p["name"], q["name"]) for q in v)]
            else:
                f.setdefault(k, v)
        # 'Patient Name:' followed by the diagnosis or a column heading when the name itself was not read
        not_person = lambda s: bool(CONDITION_RE.search(s) or NOT_NAME_RE.search(s))
        f["people"] = [p for p in f["people"] if not not_person(p["name"])]
        f["labels"] = {k: v for k, v in (f.get("labels") or {}).items()
                       if not (re.search(r"patient|name|physician|doctor", k) and not_person(v))}
        if f.get("name") and not_person(f["name"]):
            del f["name"]
        if f.get("patient") and (not f.get("name") or _same_person(f["name"], f.get("doctor") or "")):
            f["name"] = f["patient"]
    if f["document"] not in CARD_TYPES and (h := headings(texts)):
        f["headings"] = h
    dl = drawing_labels(labelled)
    if f["document"] in DRAWING_TYPES or any(k in dl for k in set(DRAWING_LABELS["drawing_no"]) - {"dwg"} | set(_BY_ALIASES)):
        for k, v in drawing_fields(texts, dl, tables or []).items():
            f.setdefault(k, v)
    if f["document"] in MAIL_TYPES:
        mail = email_fields(texts)
        if mail.get("messages"):
            for k in ("from", "to", "cc", "sent", "subject", "attachments"):
                f.pop(k, None)
            f.update(mail)
            f["name"] = mail.get("from_name") or f.get("name")
            f.pop("from_name", None)
            f["people"] = mail["people"] + [p for p in f.get("people") or []
                                            if not any(_same_person(p["name"], q["name"]) for q in mail["people"])
                                            and len(p["name"].split()) >= 2]
    # a memo's printed 'From:' and 'To:' answer 'who wrote it' and 'who is it to' as on an e-mail
    for k, other in (("from", "to"), ("to", "from")):  # on an e-mail only when its header reading missed it
        v = labelled.get(k)
        if not f.get(k) and v and not garbled(v) and re.search(r"[A-Za-z]{3}", v) \
                and not (f["document"] in MAIL_TYPES and _same_person(v, f.get(other) or "")):
            f[k] = v
    if tables:
        f["tables"] = tables
    if ents:
        apply_entities(f, ents)
    drop_garbled(f)
    return f


# ---------------------------------------------------------------- what GLiNER found (ner.py)

def apply_entities(f: dict[str, Any], ents: list[dict]) -> None:
    """Fills what the rules left empty with what GLiNER found in the text, when it is sure enough:
    the rules read labels and layout exactly, GLiNER knows a name from a diagnosis by its words."""
    best = lambda label, score=0.6: [e["text"] for e in ents if e["label"] == label and e["score"] >= score]
    two_words = lambda s: len(re.findall(r"[A-Za-z]{2,}", s)) >= 2 and not garbled(s)
    proper = lambda s: bool(re.fullmatch(r"(?:Dr\.?\s+)?[A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){1,3}", s.strip()))  # 'Sue Kendall' 
    doc = f.get("document")
    if doc in MEDICAL_TYPES:
        if not f.get("patient"):
            p = next((x for x in best("patient name") if two_words(x) and not CONDITION_RE.search(x)
                      and not NOT_NAME_RE.search(x) and not re.match(r"dr\b", x, re.I)), None)
            if p:
                f["patient"] = p
                if not f.get("name"):
                    f["name"] = p
        if not f.get("doctor"):  # 'Dr. ...' as printed, or a name GLiNER is very sure of (patients look alike)
            if d := next((x for x in best("doctor", 0.7) if two_words(x) and not re.search(r"physician|doctor$", x, re.I)
                          and (re.match(r"dr\b", x, re.I) or any(e["text"] == x and e["score"] >= 0.9 for e in ents))
                          and not _same_person(x, f.get("patient") or "")), None):
                f["doctor"] = d if re.match(r"dr\b", d, re.I) else "Dr. " + d
        if not f.get("hospital"):
            # a hospital's own name ('Christian Medical College') is enough at a lower score
            sure = [e["text"] for e in ents if e["label"] == "hospital" and (e["score"] >= 0.6 or
                                                                             (e["score"] >= 0.4 and HOSPITAL_RE.search(e["text"])))]
            if h := next((x for x in sure if not re.search(r"emergency|room|department|ward|icu", x, re.I)), None):
                f["hospital"] = " ".join(h.split())
        if not f.get("diagnosis"):
            if d := next((x for x in best("diagnosis", 0.6) if not re.search(r"allerg|no known|panel|test", x, re.I)), None):
                f["diagnosis"] = d
        if not f.get("medications") and doc in ("Discharge summary", "Prescription"):
            meds = [x for x in best("medication", 0.5) if not (x.isupper() and re.search(r"medication|discharge", x, re.I))
                    and not garbled(x) and (re.search(r"\d\s*(?:mg|mcg|ml|g|iu)\b|tablet|capsule|inhaler|syrup|"
                                                     r"injection|cream|drops", x, re.I)
                                            or any(e["text"] == x and e["score"] >= 0.7 for e in ents))]
            if meds:
                f["medications"] = meds[:12]
        for role, key in (("patient", "patient"), ("doctor", "doctor")):
            if f.get(key) and not any(p.get("role") == role for p in f.get("people") or []):
                f.setdefault("people", []).insert(0, {"name": f[key], "role": role, "address": None})
    elif doc == "Resume":
        if not f.get("current_role") and (r := best("job title", 0.6)):
            f["current_role"] = r[0]
        if not f.get("current_company") and (c := best("company", 0.6)):
            f["current_company"] = c[0]
        if not f.get("education") and (u := best("university", 0.6)):
            f["education"] = list(dict.fromkeys(u))[:4]
        if not f.get("skills") and (s := best("skill", 0.5)):
            f["skills"] = list(dict.fromkeys(s))[:30]
        if not f.get("location") and (c := best("city", 0.7)):
            f["location"] = c[0]
    elif doc in DRAWING_TYPES:
        if not f.get("company") and (c := [x for x in best("company", 0.7) if COMPANY_RE.search(x) or x.isupper()]):
            f["company"] = c[0]
        if not f.get("project") and (p := best("project name", 0.7)):
            f["project"] = p[0]
    elif doc not in CARD_TYPES and doc not in MAIL_TYPES:
        # any other document: its people and organisations, the ones the rules did not already find
        have = f.setdefault("people", [])
        for x in best("person", 0.7):
            if two_words(x) and proper(x) and not any(_same_person(x, p["name"]) for p in have) and not COMPANY_RE.search(x):
                have.append({"name": x, "role": None, "address": None})
        orgs = f.get("organisations") or []
        new = [x for x in best("organization", 0.7) if len(x) > 3 and x.lower() not in {o.lower() for o in orgs}
               and not garbled(x)]
        if new:
            f["organisations"] = (orgs + new)[:12]
        printed = [str(v) for v in (f.get("labels") or {}).values()]
        if not f.get("name") and have and not any(_same_person(have[0]["name"], v) for v in printed):
            f["name"] = have[0]["name"]  # not one already under its printed label ('From: Sue Kendall')


# ---------------------------------------------------------------- headings and hospital records

HEADING_RE = re.compile(r"^\s*(?:\d{1,2}\s*[.)]\s*|[IVX]{1,4}\.\s+)?([A-Za-z][A-Za-z &/'()-]{2,60}?)\s*$")  # 'TOTAL:' is a label


def headings(texts: list[str]) -> dict[str, str]:
    """A heading in capitals ('5. DISCHARGE MEDICATIONS', 'HOSPITAL COURSE') and the text under it, up to
    the next heading: what a question naming the heading ('medications', 'hospital course') asks for."""
    out: dict[str, list[str]] = {}
    cur = None
    for t in texts:
        s = t.strip()
        m = HEADING_RE.match(s)
        letters = re.sub(r"[^A-Za-z]", "", m[1]) if m else ""
        if m and len(m[1].split()) <= 7 and len(letters) >= 4 and sum(c.isupper() for c in letters) >= 0.8 * len(letters) \
                and " | " not in s:
            cur = " ".join(m[1].split()).lower()
            out.setdefault(cur, [])
            continue
        if cur is not None and len(out[cur]) < 8:
            out[cur].append(s)
    return {k: " ".join(v)[:700] for k, v in out.items() if v and len(" ".join(v)) >= 3}


CONDITION_RE = re.compile(r"(?:itis|osis|emia|algia|pathy|oma|plasia)\b|\b(hypertension|diabetes|asthma|pneumonia|"
                          r"fracture|infection|disease|syndrome|disorder|failure|injury|pain|fever|bronch\w*|"
                          r"cardiac|renal|acute|chronic|essential|severe|mellitus|knee|sprain|migraine)\b", re.I)
NOT_NAME_RE = re.compile(r"\b(description|cpt|code|amount|charges?|date|total|insurance|statement|units?|qty|"
                         r"service|services|balance|account|summary|panel|test|procedure)\b", re.I)
MEDICAL_TYPES = {"Medical bill", "Discharge summary", "Medical report", "Lab report", "Prescription"}
HOSPITAL_RE = re.compile(r"hospital|medical (?:college|cent(?:er|re)|institute)|clinic|health ?care|nursing home|"
                         r"heart institute|institute of medical|medical sciences|research institute|"
                         r"diagnostics|laboratory|labs\b|infirmary|medicity|healthcare", re.I)
DOCTOR_RE = re.compile(r"\bDr\.?\s+([A-Z][A-Za-z.'-]*(?:\s+[A-Z][A-Za-z.'-]*){0,3})")


def medical_fields(texts: list[str], labelled: dict[str, str]) -> dict[str, Any]:
    """A hospital record's patient, doctor, hospital, record number, diagnosis, admission and discharge
    dates and medicines."""
    m: dict[str, Any] = {}
    lab = lambda *names: next((labelled[n] for n in names if labelled.get(n)), None)
    full_name = lambda s: bool(s) and bool(re.fullmatch(r"[A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]*){1,3}", s.strip())) \
        and not re.match(r"dr\b", s.strip(), re.I) and not HOSPITAL_RE.search(s) and not COMPANY_RE.search(s) \
        and not garbled(s) and not re.search(r"\b(summary|instructions|statement|report|department|discharge|city|"
                                              r"health|services|insurance|diagnosis|hospital|center|centre)\b", s, re.I) \
        and not CONDITION_RE.search(s) and not NOT_NAME_RE.search(s)
    patient = lab("patient name", "patient", "patient's name", "name of patient", "name")
    if not full_name(patient or ""):
        # 'MRN:' or 'DOB:' printed over the name column ('MRN: DOB: Rohan Sharma MRN-8472910')
        patient = next((v for k, v in labelled.items() if k in ("mrn", "dob", "date of birth", "uhid", "patient id", "age")
                        and full_name(v)), None)
    if not patient:  # a name on its own line next to the patient's labels (MRN, DOB), not a diagnosis
        near = lambda i: any(re.search(r"\b(patient|name|mrn|dob|date of birth|uhid|age|sex)\b", texts[j], re.I)
                             for j in range(max(0, i - 3), min(len(texts), i + 2)) if j != i)
        patient = next((t.strip() for i, t in enumerate(texts[:20]) if full_name(t) and near(i)), None)
    if patient and full_name(patient):
        m["patient"] = patient.strip(" ,.")
    doctor = lab("attending physician", "physician", "doctor", "consultant", "treating doctor", "attending doctor",
                 "consulting doctor", "referring physician", "provider", "rendering provider", "surgeon")
    if not doctor:
        d = next((DOCTOR_RE.search(t) for t in texts if DOCTOR_RE.search(t)), None)
        doctor = d and ("Dr. " + d[1].strip(" ,."))
    if doctor and not garbled(doctor):
        m["doctor"] = re.sub(r",?\s*M\.?D?\.?$", "", doctor.strip(" ,.")) or doctor
    if h := next((t.strip() for t in texts[:6] if HOSPITAL_RE.search(t) and len(t.split()) <= 8), None):
        if garbled(h):  # 'Christian Medical College (CmC)': the name without its misread short form
            h = re.sub(r"\s*\([^)]*\)?\s*$", "", h).strip()
        if h and not garbled(h):
            m["hospital"] = h
    joined = "\n".join(texts)
    if r := re.search(r"\b(MRN|UHID|IP\s*No|Patient\s*ID|Account\s*(?:No|Number))[\s.:#-]*([A-Z]{0,4}-?\d[\dA-Z-]{4,})", joined, re.I):
        m["mrn"] = (r[1].upper() if r[1].isupper() or len(r[1]) <= 4 else r[1]) + ": " + r[2]
    diag = lab("diagnosis", "final diagnosis", "discharge diagnosis", "primary diagnosis", "provisional diagnosis")
    if not diag:
        d = re.search(r"([A-Z][A-Za-z ,'/-]{3,60}?)\s*\(\s*ICD-?10[:\s]*([A-Z]\d{2}(?:\.\d{1,2})?)\s*\)", joined)
        diag = d and f"{d[1].strip()} (ICD-10 {d[2]})"
    if diag and not garbled(diag):
        m["diagnosis"] = diag
    for key, names, rx in (("admission_date", ("date of admission", "admission date", "admitted on", "doa"), r"admi"),
                           ("discharge_date", ("date of discharge", "discharge date", "discharged on", "dod"), r"discharg")):
        v = lab(*names)
        if v and re.search(r"\d", v):
            m[key] = v
    meds = []
    head = next((i for i, t in enumerate(texts) if re.search(r"medication|medicines|prescri|\brx\b", t, re.I)
                 and len(t.split()) <= 6), None)
    if head is not None:
        for t in texts[head + 1:head + 12]:
            s = t.strip(" -•*")
            if HEADING_RE.match(t.strip()) and sum(c.isupper() for c in t) > 0.6 * max(1, sum(c.isalpha() for c in t)):
                break
            if re.search(r"\d\s*(?:mg|mcg|ml|g|iu|units?)\b|tablet|tab\b|cap(?:sule)?\b|syrup|inject|daily|bd\b|tds\b|od\b|po\b",
                         s, re.I):
                meds.append(s)
    if meds:
        m["medications"] = meds
    people = []
    if m.get("patient"):
        people.append({"name": m["patient"], "role": "patient", "address": None})
    if m.get("doctor"):
        people.append({"name": m["doctor"], "role": "doctor", "address": None})
    m["people"] = people
    return m


# ---------------------------------------------------------------- engineering drawings

DRAWING_TYPES = {"Engineering drawing", "Bill of materials", "Test / inspection report", "Maintenance record"}
DRAWING_LABELS = {  # field: the printed labels that hold it, most usual first
    "drawing_no": ("dwg no", "drawing no", "drg no", "drawing number", "dwg number", "dwg", "drawing no.", "dwg. no",
                   "dwgno", "drgno", "dwg.no"),
    "drawing_title": ("title", "drawing title"),
    "project": ("project", "project name", "project no", "job no", "job", "job name"),
    "client": ("client", "customer"),
    "drawn_by": ("drawn by", "drawn", "dwn by", "dwn", "drafted by", "drawn by/date"),
    "designed_by": ("designed by", "design by", "dsgn by", "designed"),
    "checked_by": ("checked by", "chkd by", "chk by", "ckd by", "checked", "chkd", "chk"),
    "approved_by": ("approved by", "appvd by", "appd by", "apvd by", "app by", "approved", "appvd"),
    "drawing_date": ("date", "drawing date", "dated"),
    "scale": ("scale",),
    "sheet": ("sheet", "sheet no", "sht", "sheet number"),
    "revision": ("rev", "revision", "rev no", "revision no"),
    "material": ("material", "matl", "material spec"),
    "finish": ("finish", "surface finish"),
    "tolerance": ("tolerance", "tolerances", "general tolerance"),
}
TITLE_BLOCK_RE = re.compile(r"^\s*(drawn|dwn|chkd|checked|designed|approved|appvd|dwg|drg|drawing no|title|scale)\b", re.I)
COMPANY_RE = re.compile(r"\b(corp(?:oration)?|inc|ltd|limited|llc|llp|company|co|engineers?|engineering|consultants?|"
                        r"associates|group|industries|contractors?|architects?|pvt)\b\.?", re.I)
NOTE_HEAD_RE = re.compile(r"^\s*(?:general\s+|drawing\s+|construction\s+)?notes?\s*:?\s*$", re.I)
NOTE_NO_RE = re.compile(r"^\s*(\d{1,2})\s*[.)]?\s*(?=[A-Z(\"][A-Za-z(])(.*)$")


def _section_head(t: str) -> bool:
    """'SPECIFICATIONS', 'BILL OF MATERIALS': a heading of capitals with no figures."""
    t = t.strip()
    if not t or not t.isupper() or len(t.split()) > 4 or re.search(r"\d|[.:,;]$", t):
        return False
    # one word only when it is a usual heading: a misread scrap ("ELALEDB") is no heading
    return len(t.split()) >= 2 or t.strip("[]() ").lower() in {
        "specifications", "legend", "revisions", "materials", "abbreviations", "notes", "remarks", "symbols",
        "references", "details", "sections", "elevation", "plan", "schedule", "approvals", "parts"}


def drawing_notes(texts: list[str]) -> list[str]:
    """The numbered notes under a NOTES heading, each whole ('1. CONCRETE ... OTHERWISE.'), in order."""
    start = next((i for i, t in enumerate(texts) if NOTE_HEAD_RE.match(t)), None)
    if start is None:
        return []
    notes: dict[int, str] = {}
    loose: list[str] = []
    cur = None
    for t in texts[start + 1:]:
        t = t.strip()
        if " | " in t:
            continue  # a table row beside the notes
        if _section_head(t) or (COLON_LABEL_RE.match(t) and len(t.split()) <= 6) or TITLE_BLOCK_RE.match(t):
            break
        real = [w for w in re.findall(r"[A-Za-z]{3,}", t) if not _weird(w)]
        m = NOTE_NO_RE.match(t)
        if m and 1 <= int(m[1]) <= max(notes, default=0) + 4 and int(m[1]) not in notes:
            cur = int(m[1])
            notes[cur] = m[2].strip()
        elif len(real) >= 2 or (real and t.endswith(".")):
            if cur is None:
                loose.append(t)  # the end of a note whose number was not read
            else:
                notes[cur] += " " + t
    out = [f"{k}. {' '.join(v.split())}" for k, v in sorted(notes.items())]
    if loose and len(" ".join(loose).split()) >= 4:
        out.append(" ".join(loose))
    return out


_BY_ALIASES = [n for f in ("drawn_by", "designed_by", "checked_by", "approved_by") for n in DRAWING_LABELS[f] if n.endswith(" by")]


_ALL_ALIASES = {n for names in DRAWING_LABELS.values() for n in names}


def drawing_labels(labelled: dict[str, str]) -> dict[str, str]:
    """The printed labels, with a misread title-block label ('Rawn by', 'Apevd by', 'Drawn n by') also
    under the label it stands for, when only one comes close."""
    out = dict(labelled)
    for k, v in labelled.items():
        if k in _ALL_ALIASES and k not in ("dwg",):
            continue
        if re.fullmatch(r"[a-z. ]{2,12}\s?no\.?", k) and re.search(r"\d", v):  # 'dwg ng no', 'dwgno', 'drg n0'
            if difflib.SequenceMatcher(None, re.sub(r"[^a-z]", "", k), "dwgno").ratio() >= 0.75 \
                    or difflib.SequenceMatcher(None, re.sub(r"[^a-z]", "", k), "drawingno").ratio() >= 0.8:
                out.setdefault("dwg no", v)
            continue
        if not re.fullmatch(r"[a-z ]{1,10}\sby", k):
            continue
        best: dict[str, tuple[float, str]] = {}  # the closest label of each field: 'apvd by' and 'appvd by' agree
        for field in ("drawn_by", "designed_by", "checked_by", "approved_by"):
            for n in DRAWING_LABELS[field]:
                r = difflib.SequenceMatcher(None, k, n).ratio()
                if n.endswith(" by") and r > best.get(field, (0, ""))[0]:
                    best[field] = (r, n)
        close = sorted(best.values(), reverse=True)
        if close and close[0][0] >= 0.8 and (len(close) == 1 or close[1][0] < close[0][0] - 0.05):
            out.setdefault(close[0][1], v)
    return out


def drawing_fields(texts: list[str], labelled: dict[str, str], tables: list[dict]) -> dict[str, Any]:
    """What an engineering drawing's title block, notes and revision table say."""
    d: dict[str, Any] = {}
    for field, names in DRAWING_LABELS.items():
        v = next((labelled[n] for n in names if labelled.get(n)), None)
        if v and not garbled(v) and re.search(r"[A-Za-z0-9]", v):
            d[field] = v.strip(" ,;:")
    # 'DRAWN BY: J. Doe (P.E.) 2025-09-05': the person, and the date is the drawing's date
    for field in ("drawn_by", "designed_by", "checked_by", "approved_by"):
        m = d.get(field) and re.search(r"\s*\b(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})\s*$", d[field])
        if m and m.start() > 0:
            d[field] = d[field][:m.start()].strip(" ,;:")
            if field == "drawn_by":
                d.setdefault("drawing_date", m[1])
    # the lines of capitals just above the title block's labels: company, project, drawing title
    anchor = next((i for i, t in enumerate(texts) if TITLE_BLOCK_RE.match(t) and ":" in t), None)
    if anchor is not None:
        above: list[str] = []
        for t in reversed(texts[max(0, anchor - 4):anchor]):
            t = t.strip()
            if " | " in t or ":" in t or t.startswith(("[", "(")) or not re.search(r"[A-Za-z]{3}", t) \
                    or garbled(t) or len(t.split()) > 8 or NOTE_NO_RE.match(t):
                break
            above.insert(0, t)
        company = next((t for t in above if COMPANY_RE.search(t)), None)
        rest = [t for t in above if t != company]
        if company:
            d.setdefault("company", company)
        if rest:
            d.setdefault("drawing_title", rest[-1])
        if len(rest) >= 2:
            d.setdefault("project", rest[-2])
    if notes := drawing_notes(texts):
        d["notes"] = notes
    # the revision table: every revision, the latest one as the drawing's revision
    for t in tables:
        heads = [c.lower() for c in t["columns"]]
        if not any(h.startswith("rev") for h in heads):
            continue
        revs, dated = [], []
        for r in t["rows"]:
            rev = when = desc = who = ""
            for h, v in zip(heads, r):
                v = (v or "").strip()
                if not v:
                    continue
                if h.startswith("rev") or "date" in h:  # 'REV', 'DATE', or the two run together: 'REV 2025-09-2'
                    if m := re.search(r"\d{4}-\d{1,2}(?:-\d{0,2})?|\d{1,2}[/.]\d{1,2}[/.]\d{2,4}", v):
                        when = when or m[0]
                        v = (v[:m.start()] + v[m.end():]).strip()
                    if h.startswith("rev") and (m := re.search(r"(?<![A-Za-z])([A-Z]?\d{1,2}[A-Z]?|[A-Z])\s*$", v)):
                        rev = m[1].upper()
                elif re.search(r"desc|change|remark|detail", h):
                    desc = v
                elif re.search(r"app|by|chk|eng", h):
                    who = re.sub(r"^[^A-Za-z]*\w{0,3}[\]|)]\s*", "", v) or v  # ':Bo] J. Doe' -> 'J. Doe'

            text = " · ".join(x for x in ((f"Rev {rev}" if rev else ""), when, desc, (f"approved by {who}" if who else "")) if x)
            if text:
                revs.append(text)
                dated.append((when, len(revs) - 1))
        if revs:
            d["revisions"] = revs
            latest = max(dated)[1] if any(x for x, _ in dated) else len(revs) - 1
            d.setdefault("revision", revs[latest])
        break
    # the parts list: how many parts, and what they are made of
    for t in tables:
        heads = [c.lower() for c in t["columns"]]
        if any(re.search(r"part|item", h) for h in heads) and len(t["rows"]) >= 2:
            d["parts_count"] = len(t["rows"])
            m = next((k for k, h in enumerate(heads) if re.search(r"mat", h)), None)
            if m is not None:
                d.setdefault("materials", list(dict.fromkeys(r[m] for r in t["rows"] if r[m])))
            break
    return d


# ---------------------------------------------------------------- e-mails

MAIL_TYPES = {"E-mail", "Letter"}
HEADER_RE = re.compile(r"^\s*(from|sent|date|to|cc|bcc|subject|attachments?|subjec|subjet|sentdate|sent date)\s*:\s*(.*)$", re.I)


def _same_person(a: str, b: str) -> bool:
    wa, wb = set(re.findall(r"[a-z]{2,}", a.lower())), set(re.findall(r"[a-z]{2,}", b.lower()))
    return bool(wa) and wa <= wb or bool(wb) and wb <= wa


def _person(raw: str) -> str:
    """'swhite@x.com[SMTP:swhite@x.com]' -> 'swhite@x.com'; 'Payne, Maura' stays as printed."""
    raw = re.sub(r"\[(?:smtp|mailto):[^\]]*\]?", "", raw, flags=re.I)
    return " ".join(raw.split()).strip(" ;,<>")


def email_fields(texts: list[str]) -> dict[str, Any]:
    """Each message of an e-mail (the newest first, then the ones quoted under it): who sent it, to
    whom, when, its subject and its text."""
    msgs: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    i = 0
    while i < len(texts):
        t = texts[i]
        m = HEADER_RE.match(t)
        if m:
            key = {"date": "sent", "attachment": "attachments", "subjec": "subject", "subjet": "subject",
                   "sentdate": "sent", "sent date": "sent"}.get(m[1].lower(), m[1].lower())
            val = m[2].strip()
            if not val and i + 1 < len(texts) and not HEADER_RE.match(texts[i + 1]) \
                    and not re.match(r"^\s*(?!(?:re|fw|fwd)\s*:)[A-Za-z ]{2,25}:\s", texts[i + 1], re.I):  # not the next label ('Primary Date: ...')
                val, i = texts[i + 1].strip(), i + 1
            if cur is None or key in cur or (key == "from" and len(cur) > 1):
                cur = {"body": []}
                msgs.append(cur)
            val = re.sub(r"\s*\{[A-Z]\}$", "", val)  # "{F}" printed after a subject by the mail system
            if key == "sent":  # '2000-Aug-0915:13:01' -> '2000-Aug-09 15:13:01'
                val = re.sub(r"(\d{4}-[A-Za-z]{3}-\d{2})(\d{1,2}:\d\d)", r"\1 \2", val)
            if val:
                cur[key] = _person(val)[:200] if key in ("from", "to", "cc", "bcc") else val[:200]
        elif cur is not None and ("subject" in cur or "to" in cur):
            # not the mail system's own lines ("Last Modified Date: ...", "C:\\windows\\TEMP\\x.gif")
            if not re.search(r"original message|^-{3,}|^_{3,}|\bda(?:t)?e\s*:|\.(?:gif|jpe?g|png)\b|^[A-Za-z ]{2,25}:\s*$", t, re.I):
                cur["body"].append(t.strip())
        i += 1
    msgs = [m for m in msgs if m.get("from") or m.get("to")]
    if not msgs:
        return {}
    first = msgs[0]
    out: dict[str, Any] = {k: first[k] for k in ("from", "to", "cc", "sent", "subject", "attachments") if first.get(k)}
    body = " ".join(first["body"]).strip()
    if not body:  # a reply with nothing written above the quoted message
        body = next((" ".join(m["body"]) for m in msgs if m["body"]), "")
    body = " ".join(re.sub(r"\b[A-Z]{2,5}\s?\d{6,}\b", "", body).split())  # a page stamp ('RJR4015047'), not text
    if body:
        out["body"] = body[:800]
    if len(msgs) > 1:
        out["messages"] = [f"From {m.get('from', '?')}" + (f", sent {m['sent']}" if m.get("sent") else "") +
                           (f", to {m['to']}" if m.get("to") else "") + (f": {m['subject']}" if m.get("subject") else "")
                           for m in msgs]
    else:
        out["messages"] = [f"From {first.get('from', '?')}" + (f", to {first['to']}" if first.get("to") else "")]
    people, seen = [], []
    for m in msgs:
        for role, key in (("sender", "from"), ("recipient", "to"), ("copied", "cc")):
            for who in re.split(r";", m.get(key) or ""):
                who = who.strip()
                if who and not any(_same_person(who, x) for x in seen):
                    seen.append(who)
                    people.append({"name": who, "role": role, "address": None})
    out["people"] = people
    if first.get("from"):
        out["from_name"] = first["from"]
    return out


# ---------------------------------------------------------------- answering

LABELS = {"name": "Name", "relation": "Father / husband / care of", "date_of_birth": "Date of birth", "age": "Age",
          "gender": "Gender", "address": "Address", "pincode": "Pincode", "id_number": "Card number",
          "vid": "VID", "pan_number": "PAN", "phone": "Phone", "document": "Document", "people": "People named",
          "dates": "Dates", "amounts": "Amounts", "emails": "E-mail", "phones": "Phone numbers", "websites": "Websites",
          "organisations": "Organisations", "places": "Places", "us_addresses": "Addresses", "references": "Reference numbers",
          "case_title": "Case", "court": "Court", "from": "From", "to": "To", "subject": "Subject",
          "passport_no": "Passport number", "surname": "Surname", "given_names": "Given names",
          "nationality": "Nationality", "place_of_birth": "Place of birth", "place_of_issue": "Place of issue",
          "date_of_issue": "Date of issue", "date_of_expiry": "Date of expiry", "country_code": "Country code",
          "cc": "Cc", "sent": "Sent", "attachments": "Attachments", "body": "Message", "messages": "Messages in the thread",
          "drawing_no": "Drawing number", "drawing_title": "Drawing title", "project": "Project", "client": "Client",
          "company": "Company", "drawn_by": "Drawn by", "designed_by": "Designed by", "checked_by": "Checked by",
          "approved_by": "Approved by", "drawing_date": "Drawing date", "scale": "Scale", "sheet": "Sheet",
          "revision": "Latest revision", "revisions": "Revisions", "material": "Material", "finish": "Finish",
          "tolerance": "Tolerance", "notes": "Notes", "parts_count": "Parts listed", "materials": "Materials",
          "headline": "Job title", "location": "Location", "linkedin": "LinkedIn", "github": "GitHub",
          "current_role": "Current role", "current_company": "Current company", "years_experience": "Years of experience",
          "summary": "Summary", "experience": "Work history", "education": "Education", "skills": "Skills",
          "projects": "Projects", "certifications": "Certifications", "achievements": "Achievements",
          "languages": "Languages", "interests": "Interests", "patient": "Patient", "doctor": "Doctor",
          "hospital": "Hospital", "mrn": "Record number", "diagnosis": "Diagnosis", "admission_date": "Admitted on",
          "discharge_date": "Discharged on", "medications": "Medicines"}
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
    # e-mails and letters
    ("from", ("who sent", "sender", "sent by", "from whom", "who wrote", "who is it from", "written by", "author")),
    ("to", ("sent to", "recipient", "recipients", "to whom", "addressed to", "who received", "receiver",
            "who is it for", "who is it to", "who was it sent")),
    ("cc", ("cc", "copied", "copy to", "cc'd")),
    ("sent", ("when was it sent", "when was this sent", "when was the email sent", "sent on", "sent date",
              "date sent", "what time", "when", "date")),
    ("subject", ("subject", "what is it about", "what is this about", "about what", "regarding", "topic", "about",
                 "summarise", "summarize", "title of the email")),
    ("emails", ("email address", "e-mail address", "email id", "email addresses", "mail id")),
    ("body", ("what does it say", "what does the email say", "message", "body", "content", "what is written",
              "about", "summarise", "summarize", "gist", "purpose")),
    ("messages", ("thread", "how many messages", "earlier messages", "previous messages", "replies", "forwarded")),
    ("attachments", ("attachment", "attachments", "attached")),
    # hospital records
    ("hospital", ("hospital", "which hospital", "clinic", "where was he treated", "where was she treated",
                  "medical centre", "medical center", "facility")),
    ("diagnosis", ("diagnosis", "diagnosed", "disease", "condition", "illness", "what is wrong", "icd", "suffering")),
    ("medications", ("medications", "medication", "medicines", "medicine", "drugs", "prescribed", "prescription",
                     "tablets")),
    ("admission_date", ("admitted", "admission", "date of admission", "when was he admitted", "when was she admitted")),
    ("discharge_date", ("discharged", "date of discharge", "discharge date", "when was he discharged",
                        "when was she discharged")),
    ("mrn", ("mrn", "uhid", "record number", "patient id", "medical record", "hospital number", "ip no")),
    # resumes
    ("years_experience", ("how many years", "years of experience", "how long has", "total experience",
                          "how experienced", "experience in years")),
    ("current_company", ("current company", "where does she work", "where does he work", "where do they work",
                         "works at", "working at", "currently working", "current employer", "present company")),
    ("current_role", ("current role", "job title", "designation", "position", "current position", "what does she do",
                      "what does he do", "what is her role", "what is his role", "role")),
    ("education", ("education", "study", "studied", "degree", "college", "university", "qualification",
                   "qualifications", "graduate", "graduated", "graduation", "school", "cgpa", "gpa", "academic")),
    ("skills", ("skills", "skill", "technologies", "tech stack", "tools", "programming", "expertise", "good at")),
    ("experience", ("experience", "work history", "jobs", "worked", "employment", "career", "previous companies",
                    "companies", "employers", "internships", "internship")),
    ("certifications", ("certification", "certifications", "certificates", "certified", "courses")),
    ("languages", ("languages", "language", "speak", "speaks")),
    ("projects", ("projects", "project")),
    ("achievements", ("achievements", "awards", "accomplishments")),
    ("interests", ("interests", "hobbies")),
    ("summary", ("summary", "profile", "objective", "about her", "about him", "about the candidate")),
    ("linkedin", ("linkedin",)),
    ("github", ("github",)),
    ("headline", ("title", "profession", "occupation")),
    ("location", ("location", "where does she live", "where does he live", "based", "city", "lives", "live", "where")),
    # engineering drawings
    ("drawing_no", ("drawing number", "drawing no", "dwg no", "dwg number", "drg no", "dwg", "drawing id")),
    ("drawn_by", ("drawn by", "who drew", "drew", "drafted", "draftsman", "drafter", "who made")),
    ("designed_by", ("designed by", "who designed", "designer")),
    ("checked_by", ("checked by", "who checked", "checked", "chkd", "checker")),
    ("approved_by", ("approved by", "who approved", "approved", "appvd", "approver", "signed off")),
    ("scale", ("scale",)),
    ("sheet", ("sheet",)),
    ("revisions", ("revisions", "revision history", "all revisions", "changes made", "what changed", "revised")),
    ("revision", ("latest revision", "current revision", "last revision", "revision", "rev")),
    ("drawing_title", ("title", "drawing title", "what drawing", "what is this drawing", "drawing about",
                       "name of the drawing")),
    ("project", ("project", "facility", "building", "site")),
    ("company", ("company", "firm", "contractor", "organisation", "organization", "consultant", "client")),
    ("notes", ("notes", "note", "general notes", "instructions")),
    ("parts_count", ("how many parts", "number of parts", "how many items", "parts count")),
    ("materials", ("materials", "what materials", "which materials", "material used", "materials used")),
    ("drawing_date", ("drawing date", "date of drawing", "when was it drawn", "date drawn", "when", "date")),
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
    ("pan_number", ("pan", "pan no", "pan number", "permanent account number", "permanent account no")),
    ("phone", ("phone", "mobile", "contact")),
    ("relation", ("father", "husband", "guardian", "s/o", "d/o", "w/o", "c/o", "care of", "parent", "son of",
                  "daughter of", "wife of")),
    ("address", ("address", "where", "live", "lives", "residence", "location", "city", "state", "district")),
    ("age", ("age", "how old")),
    ("date_of_birth", ("dob", "birth", "born", "birthday")),
    ("gender", ("gender", "sex", "male", "female")),
    ("id_number", ("aadhaar number", "aadhar number", "aadhaar no", "aadhar no", "adhaar number", "adhaar no",
                   "aadhaar", "aadhar", "adhar", "uid", "uid no", "id number", "card number", "card no", "number")),
    ("name", ("name", "who", "whose", "holder")),
    ("document", ("what document", "which document", "type of", "what card", "which card", "what is this")),
]
ONLY_FOR = {  # fields asked about only on these kinds of document (or when the document has them)
    **{k: MAIL_TYPES for k in ("from", "to", "cc", "sent", "subject", "body", "messages", "attachments")},
    **{k: DRAWING_TYPES for k in ("drawing_no", "drawn_by", "designed_by", "checked_by", "approved_by", "scale", "sheet",
                                  "revisions", "revision", "drawing_title", "project", "company", "notes",
                                  "parts_count", "materials", "drawing_date")},
    **{k: MEDICAL_TYPES for k in ("hospital", "diagnosis", "medications", "admission_date", "discharge_date", "mrn")},
    **{k: {"Resume"} for k in ("years_experience", "current_company", "current_role", "education", "skills", "experience",
                               "certifications", "languages", "projects", "achievements", "interests", "summary",
                               "linkedin", "github", "headline", "location")},
}
PERSON_FIELDS = {"from", "to", "cc", "drawn_by", "designed_by", "checked_by", "approved_by"}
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

COLUMN_WORDS = [  # (words in a column's heading, words a question uses for that column)
    (("qty", "quantity", "nos", "count"), ("quantity", "qty", "how many", "count", "number of", "how much")),
    (("uom", "unit", "units"), ("unit", "units", "uom", "measured in")),
    (("matl", "material", "mat'l", "materials", "grade"), ("material", "materials", "made of", "grade", "matl")),
    (("wt", "weight", "mass"), ("weight", "weigh", "weighs", "heavy", "wt", "mass")),
    (("description", "desc", "item description", "name", "service", "procedure"),
     ("description", "describe", "called", "name", "names", "what kind", "procedures", "services", "tests",
      "items", "components")),
    (("part", "part no", "part number", "item", "item no", "code", "no"), ("part number", "part no", "code", "which part",
                                                                              "which parts", "part numbers")),
    (("rev", "revision"), ("revision", "rev")),
    (("date", "dated", "date of service", "dos"), ("date", "when", "dates")),
    (("appvd", "approved", "approved by", "by"), ("approved", "approver", "who approved", "by whom", "who")),
    (("charges", "charge", "amount", "price", "cost", "total", "fee", "rate"),
     ("charge", "charges", "cost", "price", "amount", "fee", "billed", "how much", "paid")),
    (("cpt", "hcpcs", "code"), ("cpt", "procedure code", "code")),
]
TABLE_NOUNS = r"parts|items|rows|entries|lines|revisions|procedures|charges|services|components|materials"


def _cell_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower().replace("\ufffd", "x").replace("\u00d7", "x"))


def _col_words(col: str) -> tuple[str, ...]:
    c = col.lower().strip()
    words = set(re.findall(r"[a-z]{2,}", c)) - {"no", "of", "by"}
    out = set(words) | ({c} if c else set())
    for heads, asked in COLUMN_WORDS:
        if c in heads or words & {h for h in heads if " " not in h and h != "no"}:
            out |= set(asked)
    return tuple(out)


def table_answer(question: str, tables: list[dict]) -> dict[str, Any] | None:
    """Rows and columns of the document's tables that answer the question: 'quantity of W14x90',
    'what material is the anchor bolt', 'which parts are ASTM A36', 'total charges', 'list the parts'.
    {found, strong}: strong when a row was named in the question, not just a column."""
    q = " " + " ".join(re.findall(r"[a-z0-9/'#.\-]+", question.lower().replace("\u00d7", "x"))) + " "
    has = lambda w: re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", q)
    tokens = [t.strip(".,?!:;'\"()") for t in question.replace("\u00d7", "x").split()]
    tokens = [re.sub(r"'s$", "", t) for t in tokens if t]
    listing = re.search(rf"\b(list|show|all|every|each|table|bom|bill of materials|what are the|which)\b|\b({TABLE_NOUNS})\b", q)
    totalling = re.search(r"\b(total|sum|overall|altogether|combined)\b", q)
    counting = re.search(rf"\bhow many (?:different |distinct |unique )?({TABLE_NOUNS})\b|\bnumber of ({TABLE_NOUNS})\b", q)
    best: dict[str, Any] | None = None
    for t in tables:
        cols, rows = t["columns"], t["rows"]
        if not rows:
            continue
        asked, used_words = [], set()
        for k, c in enumerate(cols):
            hit = [w for w in _col_words(c) if has(w)]
            if hit:
                asked.append(k)
                used_words |= {x for w in hit for x in w.split()}
        keys = [w for w in tokens if w.lower() not in SKIP_WORDS and w.lower() not in used_words
                and w.lower() not in {"part", "parts", "item", "items", "row", "rows", "table", "list", "total", "sum",
                                      "many", "much", "used", "use", "show", "all", "every", "each", "number", "listed",
                                      "bom", "bill", "materials", "revision", "revisions", "rev", "line", "lines"}
                and (len(_cell_key(w)) >= 3 or re.search(r"\d", w))]
        scored = []
        for r in rows:
            row_keys = [_cell_key(c) for c in r]
            row_stems = _stem_set(" ".join(r))
            n = 0
            for w in keys:
                kw = _cell_key(w)
                if not kw:
                    continue
                if any(kw == c for c in row_keys) or _stem(w.lower()) in row_stems or \
                        (len(kw) >= 4 and not kw.isdigit() and any(kw in c for c in row_keys)):
                    n += 1
            if n:
                scored.append((n, r))
        label_cols = [0] + [k for k, c in enumerate(cols) if k and re.search(r"desc|name|item|service|procedure", c, re.I)][:1]
        def show(r, ks):
            return " · ".join(f"{cols[k]}: {r[k]}" for k in dict.fromkeys(ks) if k < len(r) and r[k])
        found, strong = [], False
        if scored:
            top = max(n for n, _ in scored)
            hits = [r for n, r in scored if n == top][:8]
            strong = True
            row_label = "Row" if top >= len(keys) else "Closest row"  # not every word asked was found
            for r in hits:
                found.append({"field": "table", "label": row_label, "value": show(r, label_cols + asked if asked else range(len(cols)))})
            nums = [k for k in asked if k not in label_cols and all(_num(r[k]) is not None for r in hits if r[k])]
            if totalling and nums and len(hits) > 1:
                for k in nums:
                    found.append({"field": "table", "label": f"Total {cols[k]}",
                                  "value": _fmt(sum(_num(r[k]) or 0 for r in hits))})
            score = top + 1
        elif counting:
            found = [{"field": "table", "label": f"{(counting[1] or counting[2]).capitalize()} listed",
                      "value": str(len(rows))}]
            score = 0.5 + (1 if re.search(r"part|item", " ".join(cols), re.I) and re.search(r"part|item|component", q) else 0) + \
                (1 if re.search(r"rev", " ".join(cols), re.I) and "revision" in q else 0)
        elif asked and totalling and all(_num(r[k]) is not None for k in asked for r in rows if r[k]):
            found = [{"field": "table", "label": f"Total {cols[k]}", "value": _fmt(sum(_num(r[k]) or 0 for r in rows))}
                     for k in asked]
            score = 0.6
        elif asked and listing:
            k = asked[0]
            vals = list(dict.fromkeys(r[k] for r in rows if r[k]))
            found = [{"field": "table", "label": cols[k].title(), "value": vals}]
            score = 0.5
        elif listing and re.search(rf"\b(table|bom|bill of materials|parts list|{TABLE_NOUNS})\b", q):
            found = [{"field": "table", "label": "Row", "value": show(r, range(len(cols)))} for r in rows[:20]]
            score = 0.5
        else:
            continue
        if best is None or score > best["score"]:
            best = {"found": found, "strong": strong, "score": score}
    return best


def _num(s: str) -> float | None:
    m = re.fullmatch(r"\s*[$\u20b9\u20ac\u00a3]?\s*(-?\d[\d,]*(?:\.\d+)?)\s*", str(s))
    return float(m[1].replace(",", "")) if m else None


def _fmt(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".") if x != int(x) else f"{int(x):,}"


def relation_label(v: str) -> tuple[str, str]:
    """'SURESH KUMAR (father)' -> ("Father's name", 'SURESH KUMAR'); 'wife of X' -> ("Husband's name", 'X')."""
    if m := re.match(r"(.+?)\s*\((father|husband|mother|guardian|wife)\)\s*$", v, re.I):
        return f"{m[2].capitalize()}'s name", m[1].strip()
    if m := re.match(r"(son|daughter|wife|care)\s+of\s+(.+)$", v, re.I):
        return {"son": "Father's name", "daughter": "Father's name", "wife": "Husband's name"}.get(
            m[1].lower(), "Care of"), m[2].strip()
    return LABELS["relation"], v


ORDINALS = {"first": 0, "1st": 0, "earliest": 0, "original": 0, "initial": 0, "second": 1, "2nd": 1, "third": 2,
            "3rd": 2, "fourth": 3, "4th": 3, "fifth": 4, "5th": 4}
HIGH_RE = r"most expensive|costliest|highest|largest|biggest|maximum|\bmax\b|heaviest|greatest|most costly"
LOW_RE = r"cheapest|least expensive|lowest|smallest|minimum|\bmin\b|lightest|least costly"


def _rev_date(r: str) -> str:
    m = re.search(r"\d{4}-\d{1,2}(?:-\d{0,2})?|\d{1,2}[/.]\d{1,2}[/.]\d{2,4}", r)
    return m[0] if m else ""


def special_answer(question: str, q: str, f: dict[str, Any]) -> dict[str, Any] | None:
    """Questions about one item of a list: 'what is note 2', 'first revision', 'revision 2', 'how many
    revisions', 'most expensive charge', 'heaviest part'."""
    one = lambda label, value, field: {"answer": f"{label}: {value}", "found": [{"field": field, "label": label,
                                                                                    "value": value}], "asked_for": [label]}
    notes = f.get("notes") or []
    m = re.search(r"\bnote\s*(?:no\.?|number|#)?\s*(\d{1,2})\b", q) or re.search(r"\b(?:(\d{1,2})\b|(\w+))\s+note\b", q)
    if notes and m:
        n = int(m[1]) if m[1] else (ORDINALS[m[2]] + 1 if m.lastindex == 2 and m[2] in ORDINALS else None)
        if n:
            hit = next((x for x in notes if re.match(rf"{n}\.\s", x)), None)
            if hit:
                return one(f"Note {n}", hit.split(". ", 1)[1], "notes")
            read = ", ".join(re.match(r"(\d+)\.", x)[1] for x in notes if re.match(r"\d+\.", x))
            return {"answer": f"Note {n} could not be read on this drawing. Notes read: {read or 'none numbered'}.",
                    "found": [], "asked_for": ["Notes"]}
    revs = f.get("revisions") or []
    if re.search(r"\b(revision|revisions|rev|revs)\b", q) and f.get("document") in DRAWING_TYPES:
        if not revs:
            return {"answer": "No revision table could be read on this drawing.", "found": [], "asked_for": ["Revisions"]}
        if re.search(r"how many|number of|count", q):
            return {"answer": f"{len(revs)} revision{'s' if len(revs) != 1 else ''}:" + "".join(f"\n  • {r}" for r in revs),
                    "found": [{"field": "revisions", "label": "Revisions", "value": revs}], "asked_for": ["Revisions"]}
        if m := re.search(r"\b(?:revision|rev)\.?\s*(?:no\.?\s*|number\s*)?([a-z]?\d{1,2}[a-z]?|[a-z])(?![a-z0-9])", q):
            code = m[1].upper()
            if code not in ("S", "A") or len(q.split()) <= 3:
                hit = next((r for r in revs if re.match(rf"Rev {re.escape(code)}\b", r)), None)
                if hit:
                    return one(f"Revision {code}", hit, "revisions")
        if (k := next((ORDINALS[w] for w in q.split() if w in ORDINALS), None)) is not None:
            by_date = sorted(revs, key=lambda r: (_rev_date(r) == "", _rev_date(r)))
            if k < len(by_date):
                return one(f"{['First', 'Second', 'Third', 'Fourth', 'Fifth'][k]} revision", by_date[k], "revisions")
    # the row with the highest or lowest figure: 'most expensive charge', 'heaviest part', 'largest quantity'
    hi, lo = re.search(HIGH_RE, q), re.search(LOW_RE, q)
    if (hi or lo) and f.get("tables") and not re.search(r"\bhow (?:much|many)\b", q):
        best = None
        for t in f["tables"]:
            cols, rows = t["columns"], t["rows"]
            numeric = [k for k in range(len(cols)) if sum(_num(r[k]) is not None for r in rows if k < len(r) and r[k]) >= max(2, len(rows) // 2)]
            if not numeric:
                continue
            named = [k for k in numeric if any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", q) for w in _col_words(cols[k]))]
            money = [k for k in numeric if any(re.search(r"[$\u20b9\u20ac\u00a3]", r[k] or "") for r in rows if k < len(r))]
            weight = [k for k in numeric if re.search(r"w(?:eigh)?t|kg|lb", cols[k], re.I)]
            k = (named or (money if re.search(r"expensive|cost|charge|price|amount|paid|bill", q) else []) or
                 (weight if re.search(r"heav|light|weigh", q) else []) or money or numeric[-1:])[0]
            vals = [(_num(r[k]), i) for i, r in enumerate(rows) if k < len(r) and _num(r[k]) is not None]
            if vals:
                v, i = (max if hi else min)(vals)
                best = (cols, rows[i], k)
                break
        if best:
            cols, row, k = best
            desc = " · ".join(f"{c}: {v}" for c, v in zip(cols, row) if v and v != "-" and not c.lower().startswith("column"))
            desc = desc or " · ".join(v for v in row if v and v != "-")
            label = ("Highest " if hi else "Lowest ") + (cols[k] if not cols[k].lower().startswith("column") else "figure")
            return one(label, desc, "table")
    return None


# what a question asked for that this document does not have: said plainly
# fields read only when printed in a usual way: when missing, the document's own words may still answer
SOFT_FIELDS = {"hospital", "diagnosis", "medications", "admission_date", "discharge_date", "mrn", "headline",
               "location", "current_company", "current_role", "summary", "projects", "achievements", "interests",
               "company", "project", "materials", "notes"}
GENERIC_HEAD_WORDS = {"details", "information", "general", "notes", "note", "section", "summary", "page", "date", "dates",
                      "total", "name", "names", "amount", "amounts", "number", "description", "rev", "revision", "qty",
                      "patient", "due", "code", "list", "drawing", "document", "email", "card", "hospital", "which"}
NOT_PRINTED = {
    "Attachments": "No attachments are listed on this e-mail.",
    "Cc": "No one is copied on this e-mail (there is no Cc line).",
    "Sheet": "No sheet number is printed on this drawing.",
    "Revisions": "No revision table could be read on this drawing.",
    "Latest revision": "No revision table could be read on this drawing.",
}


def answer(question: str, f: dict[str, Any], lines: list[dict]) -> dict[str, Any]:
    q = " " + " ".join(re.findall(r"[a-z0-9/']+", question.lower())) + " "
    if (s := special_answer(question, q, f)) is not None:
        return s
    wanted: list[str] = []
    for field, words in ASK:
        if field in ONLY_FOR and f.get("document") not in ONLY_FOR[field] and f.get(field) in (None, "", []):
            continue  # 'who sent' on an Aadhaar card, 'scale' on a letter
        if field in wanted:
            continue
        if any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", q) for w in words):
            # 'who drew it', 'who sent this': the person in that part, not the document's main name
            if field == "name" and PERSON_FIELDS & set(wanted):
                continue
            if field in ("address", "phone") and "emails" in wanted:
                continue  # 'email address'
            if field in ("drawing_date", "sent") and (wanted or re.search(
                    r"birth|issue|expir|revision|\brev\b|memo|letter|admission|discharge|service|meeting", q)):
                continue  # 'date' with something more specific asked ('date of birth', 'date of revision 2')
            if field == "revision" and "revisions" in wanted:
                continue
            if field in ("address", "location") and {"education", "current_company", "experience", "location"} & set(wanted):
                continue  # 'where did she study', 'where does she work'
            if field == "experience" and "years_experience" in wanted:
                continue
            if field == "current_role" and "current_company" in wanted and not re.search(r"\brole|title|position", q):
                continue
            # "father's name" asks for the father, not the card holder's name
            if field == "name" and "relation" in wanted and not re.search(r"\band\b", q):
                continue
            if field == "date_of_birth" and "age" in wanted:
                continue
            explicit = re.search(r"aadha+r|adhaa?r|uid|id number|card number|card no", q)
            if field == "id_number" and "pan_number" in wanted:
                continue  # 'permanent account number' is the PAN
            if field == "id_number" and not explicit and (wanted or f.get("document") not in CARD_TYPES):
                continue
            wanted.append(field)
    def at(field):
        hits = [m.start() for k, ws in ASK if k == field for w in ws
                for m in re.finditer(rf"(?<![a-z]){re.escape(w)}(?![a-z])", q)]
        return min(hits) if hits else 0
    wanted.sort(key=at)
    if not wanted and not q.strip():
        wanted = [k for k in ("name", "date_of_birth", "gender", "address", "id_number") if k in f]

    wanted = [k for k in wanted if not (k in SOFT_FIELDS and f.get(k) in (None, "", []))]
    found = [{"field": k, "label": LABELS[k], "value": f[k]} if k != "relation" else
             dict(zip(("field", "label", "value"), ("relation", *relation_label(f[k]))))
             for k in wanted if f.get(k) not in (None, "")]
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
    elif [r for r in roles if r not in ("father", "mother", "husband", "wife", "holder")] and f.get("document") != "Document" \
            and not any(r in k and re.search(r"name|\bid\b", k) for r in roles for k in (f.get("labels") or {})):
        role = next(r for r in roles if r not in ("father", "mother", "husband", "wife", "holder"))
        return {"answer": f"No {role} is named in this {f.get('document', 'document').lower()}.",
                "found": [], "asked_for": [role]}
    elif re.search(r"\b(parties|people|persons|everyone|who all|names|signator|involved|mentioned|named in)", q) \
            and f.get("people"):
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
    if not found and f.get("headings") and not roles:  # 'medications', 'hospital course', 'chief complaint'
        qs = {_stem(w) for w in words if w not in GENERIC_HEAD_WORDS}
        hits = sorted(((len(qs & _stem_set(h)), h, v) for h, v in f["headings"].items()), key=lambda x: -x[0])
        if hits and hits[0][0] and hits[0][0] >= min(2, len(qs)):
            wanted, missing = [], []
            found = [{"field": "section", "label": h[:1].upper() + h[1:], "value": v}
                     for n, h, v in hits if n == hits[0][0]][:2]
    # a longer question about a document ("what name was wrongly recorded") is about a sentence, not a field
    leftover = [w for w in words if w not in FIELD_WORDS and w not in ROLES]
    # a printed label holding a word of the question ('due' in 'Patient amount due'); the common words of
    # e-mail headers (from, to, sent) do not count
    label_hit = any(w in re.findall(r"[a-z0-9]+", k) for k in (f.get("labels") or {}) for w in leftover)
    if leftover and not label_hit and f.get("document") not in CARD_TYPES and not any(x["field"] == "person" for x in found):
        best = best_sentences(words, f, lines)
        if best and best[0][0] >= 2 and any(_stem(w) in _stem_set(best[0][1]) for w in leftover):
            wanted, missing = [], []
            found = [{"field": "sentence", "label": "In the document", "value": s} for _, s in best]
    ta = table_answer(question, f["tables"]) if f.get("tables") and not any(x["field"] == "person" for x in found) else None
    # a row named in the question ('W14x90', 'anchor bolt', 'revision 2') wins over a field; a column on
    # its own ('list the procedures', 'total charges') only when no field or printed label answers
    if ta and ta["strong"] and (not found or not wanted or all(x["field"] == "sentence" for x in found)):
        wanted, missing, found = [], [], ta["found"]
    if not wanted and not found and re.search(r"\b(rent|deposit|amount|price|consideration|fee|fees|salary|loan|"
                                              r"paid|pay|cost|value|money|rupees|rs|charges?|advance|maintenance)\b", q):
        hits = [s for s in f.get("sentences") or [] if AMOUNT_RE.search(s)]
        keyed = [s for s in hits if any(_stem(w) in _stem_set(s) for w in words if w not in ("amount", "rs", "rupees"))]
        found = [{"field": "sentence", "label": "In the document", "value": s} for s in (keyed or hits)[:3]]

    if not found and not label_hit:  # an exact phrase for a field any document has ('who sent', 'case number') wins
        for field, ws in GENERIC_ASK:
            if f.get(field) and any((" " in w or w in ("dates", "amounts")) and
                                    re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", q) for w in ws):
                v = f[field]
                found = [{"field": field, "label": LABELS[field], "value": ", ".join(v) if isinstance(v, list) else v}]
                break
    if not found:  # a printed label first ('Bill To', 'Due Date'), matched on word stems ('billed' ~ 'bill')
        qs = {_stem(w) for w in re.findall(r"[a-z0-9]+", q) if w not in SKIP_WORDS and len(w) > 1}
        money = re.search(r"how much|amount|total|cost|price|charge|\bdue\b|paid|balance|fee|\bcode\b|number|\bno\b", q)
        scored = sorted(((len(qs & _stem_set(label)), label, value) for label, value in (f.get("labels") or {}).items()
                         if not (money and not re.search(r"\d", value))),  # 'Amount due: detach and return'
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

    if ta and not ta["strong"] and (not found or all(x["field"] in ("sentence", "amounts") for x in found)):
        wanted, missing, found = [], [], ta["found"]
    if not wanted and not found:  # anything else: a "Label: value" printed on it, else the best matching sentences
        for label, value in (f.get("labels") or {}).items():
            if words and any(w in re.findall(r"[a-z0-9]+", label) for w in words):
                found.append({"field": "label", "label": label.title(), "value": value})
        if not found and words:
            found = [{"field": "sentence", "label": "In the document", "value": s}
                     for _, s in best_sentences(words, f, lines)]
    def shown(v):
        if isinstance(v, list):
            return v[0] if len(v) == 1 else "".join(f"\n  • {x}" for x in v)
        return v
    if found:
        text = "\n".join(f"{x['label']}: {shown(x['value'])}" for x in found)
        if missing:
            text += f"\n(I couldn't read the {' or '.join(m.lower() for m in missing)} on this image.)"
    elif len(missing) == 1 and missing[0] in NOT_PRINTED:
        text = NOT_PRINTED[missing[0]]
    elif missing == [LABELS["address"]] and f.get("document") == "Aadhaar card":
        text = "No address was read: an Aadhaar card prints the address on the back, and only the front was read here."
    elif missing == [LABELS["relation"]] and f.get("document") in CARD_TYPES:
        text = "No father's or husband's name is printed on this side of the card."
    elif missing:
        text = f"I couldn't read the {' or '.join(m.lower() for m in missing)} on this image."
    else:
        text = "I couldn't find that on this image. Every line read is in the raw metadata."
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
