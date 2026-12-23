"""Metadata found in any document's text, whatever the document is.

docqa.py knows ID cards and legal papers field by field; this module adds what every kind of
document can carry: e-mail addresses, phone numbers, websites, organisations, places (cities,
states, countries), postal addresses (Indian and US), reference numbers (case, invoice, policy,
account ...), and for resumes the sections (education, experience, skills ...). It also tells
more document kinds apart: resume, invoice, receipt, letter, e-mail, bank statement, medical report.
"""
from __future__ import annotations

import re
from typing import Any

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s,;)]+|\b[\w-]+\.(?:com|org|net|in|io|gov|edu|co\.in|ai)(?:/[^\s,;)]*)?\b", re.I)
PHONE_RE = re.compile(r"(?<![\w/])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,5}[\s.-])?\d{3,4}[\s.-]?\d{3,4}(?![\w/])")
MONTHS = "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
DATE_WORDS_RE = re.compile(rf"\b(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTHS})\.?,?\s+(?:19|20)\d\d|(?:{MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+(?:19|20)\d\d"
                           rf"|(?:19|20)\d\d-\d\d-\d\d|(?:{MONTHS})\.?\s+(?:19|20)\d\d)\b", re.I)
MONEY_RE = re.compile(r"(?:\b(?:Rs\.?|INR|USD|EUR|GBP)|[₹$€£])\s*\d[\d,]*(?:\.\d+)?(?:\s*/-)?|\b\d[\d,]*(?:\.\d\d)?\s*(?:rupees|dollars|USD|INR)\b", re.I)
REF_RE = re.compile(r"\b(case|suit|petition|writ|appeal|invoice|bill|receipt|order|policy|account|a/c|acct|reference|ref|"
                    r"registration|reg|certificate|application|roll|employee|emp|customer|member|claim|loan|patient|"
                    r"passport|licen[cs]e|dl|voter|epic|gstin|gst|pan|cin|uan|ifsc|transaction|txn|serial|file|docket|"
                    r"student|enrol+ment|admission)\s*(?:no|number|num|id|#|code)?\.?\s*[:#.-]?\s*"
                    r"([A-Z0-9][A-Z0-9/\-]{2,24}\d[A-Z0-9/\-]*)", re.I)
ORG_RE = re.compile(r"\b((?:(?:[A-Z][A-Za-z&.'-]*|&)\s+){0,5}(?:Inc|Incorporated|Ltd|Limited|LLC|LLP|Corp|Corporation|Company|Co|"
                    r"Pvt|Private|Bank|University|College|Institute|School|Hospital|Clinic|Court|Tribunal|Ministry|"
                    r"Department|Authority|Council|Commission|Foundation|Trust|Society|Associates|Group|Industries|"
                    r"Technologies|Solutions|Services|Systems|Labs|Agency|Board)\b\.?(?:[ \t]+(?:of|for)[ \t]+(?:the[ \t]+)?"
                    r"[A-Z][A-Za-z]+(?:[ \t]+[A-Z][A-Za-z]+){0,3})?)(?![ \t]+[A-Z][a-z])")
PARTY_RE = re.compile(r"^\s*(.+?),?\s+(?:et\.?\s+al\.?,?\s+)?(Plaintiffs?|Petitioners?|Defendants?|Respondents?|Appellants?|"
                      r"Appellees?|Complainants?|Accused|Applicants?)\b", re.I)
US_ADDRESS_RE = re.compile(r"\b\d{1,6}\s+(?:[A-Z0-9][A-Za-z0-9.'-]*\s+){1,5}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|"
                           r"Drive|Dr|Way|Court|Ct|Place|Pl|Parkway|Pkwy|Highway|Hwy|Square|Sq|Terrace|Circle|Cir)\b\.?"
                           r"(?:,?\s+(?:Suite|Ste|Apt|Unit|#)\s*[\w-]+)?(?:,?\s+[A-Z][A-Za-z .'-]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?)?")
CITY_STATE_ZIP_RE = re.compile(r"\b([A-Z][A-Za-z .'-]{1,30}),\s*([A-Z]{2})\s+(\d{5}(?:-\d{4})?)\b")

US_STATES = {"AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
             "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho",
             "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
             "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
             "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
             "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina",
             "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
             "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas",
             "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
             "WI": "Wisconsin", "WY": "Wyoming", "DC": "District of Columbia"}
PLACES = set(US_STATES.values()) | {
    # India: states, union territories and large cities
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Goa", "Gujarat", "Haryana",
    "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya",
    "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura",
    "Uttar Pradesh", "Uttarakhand", "West Bengal", "Delhi", "New Delhi", "Jammu", "Kashmir", "Ladakh", "Puducherry",
    "Chandigarh", "Mumbai", "Bombay", "Bengaluru", "Bangalore", "Chennai", "Madras", "Kolkata", "Calcutta", "Hyderabad",
    "Pune", "Ahmedabad", "Surat", "Jaipur", "Lucknow", "Kanpur", "Nagpur", "Indore", "Bhopal", "Patna", "Vadodara",
    "Ludhiana", "Agra", "Nashik", "Ranchi", "Coimbatore", "Kochi", "Cochin", "Thiruvananthapuram", "Trivandrum",
    "Mysuru", "Mysore", "Mangaluru", "Mangalore", "Manipal", "Udupi", "Visakhapatnam", "Vijayawada", "Guwahati",
    "Bhubaneswar", "Noida", "Gurugram", "Gurgaon", "Faridabad", "Ghaziabad", "Varanasi", "Amritsar", "Dehradun",
    "Madurai", "Raipur", "Jodhpur", "Udaipur", "Hubli", "Belagavi", "Belgaum", "Thane", "Navi Mumbai",
    # world: countries and large cities
    "India", "United States", "USA", "United Kingdom", "UK", "England", "Canada", "Australia", "Germany", "France",
    "Singapore", "Japan", "China", "Dubai", "United Arab Emirates", "UAE", "Nepal", "Sri Lanka", "Bangladesh",
    "Pakistan", "New York", "Los Angeles", "San Francisco", "Chicago", "Boston", "Seattle", "Houston", "Dallas",
    "Austin", "Atlanta", "Miami", "Philadelphia", "Washington", "London", "Paris", "Berlin", "Toronto", "Vancouver",
    "Sydney", "Melbourne", "Tokyo", "Oakland", "San Jose", "San Diego", "Denver", "Phoenix", "Brooklyn", "Manhattan",
}
_PLACE_RE = re.compile(r"\b(" + "|".join(sorted((re.escape(p) for p in PLACES), key=len, reverse=True)) + r")\b")

MORE_TYPES = [  # (type, words, how many of them must appear)
    ("Resume", ("resume", "curriculum vitae", "work experience", "professional experience", "education", "skills",
                "objective", "career summary", "projects", "certifications", "internship", "references"), 2),
    ("Invoice", ("invoice", "bill to", "invoice no", "invoice number", "amount due", "gstin", "tax invoice", "subtotal",
                 "due date"), 2),
    ("Receipt", ("receipt", "payment received", "amount paid", "transaction id", "thank you for your payment"), 2),
    ("Bank statement", ("account statement", "bank statement", "opening balance", "closing balance", "ifsc",
                        "withdrawal", "deposit"), 2),
    ("Medical report", ("patient", "diagnosis", "prescription", "hospital", "doctor", "dr.", "blood", "report", "lab"), 3),
    ("E-mail", ("from:", "to:", "subject:", "sent:", "cc:", "@"), 3),
    ("Letter", ("dear ", "sincerely", "yours faithfully", "yours truly", "regards", "subject:"), 2),
    ("Form", ("signature", "please print", "fill", "applicant", "date:", "name:", "form"), 3),
]
SECTION_HEADS = ("summary", "profile", "objective", "career objective", "professional summary", "education",
                 "academic", "qualifications", "experience", "work experience", "professional experience",
                 "employment", "internships", "internship", "projects", "skills", "technical skills", "key skills",
                 "certifications", "certificates", "achievements", "awards", "publications", "languages", "hobbies",
                 "interests", "references", "personal details", "declaration", "activities", "courses", "training")


def more_type(text: str) -> str | None:
    low = text.lower()
    for kind, words, need in MORE_TYPES:
        if sum(1 for w in words if w in low) >= need:
            return kind
    return None


def _uniq(items) -> list:
    out, seen = [], set()
    for x in items:
        x = " ".join(str(x).split()).strip(" ,.;:")
        k = re.sub(r"[^a-z0-9]", "", x.lower())
        if x and k and k not in seen:
            seen.add(k)
            out.append(x)
    return out


def phones(text: str) -> list[str]:
    found = []
    for m in PHONE_RE.finditer(text):
        digits = re.sub(r"\D", "", m[0])
        if re.fullmatch(r"[\dX]{4}\s[\dX]{4}\s[\dX]{4}", m[0].strip(), re.I):
            continue  # an Aadhaar-style 4-4-4 number, not a phone
        if 10 <= len(digits) <= 13 and not re.fullmatch(r"(19|20)\d{6}", digits):  # not a date written 20240310
            found.append(m[0].strip())
    return _uniq(found)


def sections(texts: list[str]) -> dict[str, str]:
    """Resume-style sections: a heading line ('EDUCATION', 'Skills:') and the lines under it."""
    out: dict[str, list[str]] = {}
    current = None
    for t in texts:
        head = t.strip().rstrip(":").strip().lower()
        if head in SECTION_HEADS and len(t.split()) <= 4:
            current = head
            out.setdefault(current, [])
            continue
        m = re.match(r"^\s*([A-Za-z ]{3,30}):\s*(.+)$", t)
        if m and m[1].strip().lower() in SECTION_HEADS:
            current = m[1].strip().lower()
            out.setdefault(current, []).append(m[2])
            continue
        if current:
            out[current].append(t.strip())
    return {k: " · ".join(v)[:600] for k, v in out.items() if v}


def extract(texts: list[str], kind: str) -> dict[str, Any]:
    """{field: value or list} for everything generic found in the text."""
    flat = " ".join(texts)
    f: dict[str, Any] = {}
    f["emails"] = _uniq(m[0] for m in EMAIL_RE.finditer(flat))
    no_mail = EMAIL_RE.sub(" ", flat)
    f["websites"] = _uniq(m[0] for m in URL_RE.finditer(no_mail))
    f["phones"] = phones(REF_RE.sub(" ", no_mail))  # a case or invoice number is not a phone number
    f["word_dates"] = _uniq(m[0] for m in DATE_WORDS_RE.finditer(flat))
    f["money"] = _uniq(m[0] for m in MONEY_RE.finditer(flat))
    f["references"] = _uniq(f"{m[1].strip().title()} no. {m[2]}" for m in REF_RE.finditer(flat)
                            if sum(ch.isdigit() for ch in m[2]) >= 2)
    orgs = [m[1] for t in texts for m in ORG_RE.finditer(t)]
    f["organisations"] = _uniq(o for o in orgs if len(o.split()) >= 2 and not o.lower().startswith(("the ", "of ")))[:12]
    places = [m[1] for m in _PLACE_RE.finditer(flat)]
    places += [US_STATES.get(m[2], m[2]) for m in CITY_STATE_ZIP_RE.finditer(flat)]
    places += [m[1].strip() for m in CITY_STATE_ZIP_RE.finditer(flat)]
    f["places"] = _uniq(places)[:15]
    # a street address: the whole line it starts (city, state and PIN/ZIP usually follow on it)
    f["us_addresses"] = _uniq(t.strip()[m.start():] if m.start() < 3 else m[0]
                              for t in texts for m in [US_ADDRESS_RE.search(t)] if m)[:6]
    if kind == "Resume":
        f["sections"] = sections(texts)
        # the name at the top of a resume: the first short line of only words
        for t in texts[:4]:
            words = t.split()
            if 2 <= len(words) <= 4 and all(re.fullmatch(r"[A-Z][A-Za-z.'-]*|[A-Z.]+", w) for w in words) \
                    and t.strip().lower() not in SECTION_HEADS and "resume" not in t.lower():
                f["resume_name"] = t.strip().title() if t.isupper() else t.strip()
                break
    if kind == "Court document":
        parties = []
        for t in texts:  # 'JOHN MARTINEZ, Plaintiff,'  'FIBREBOARD CORPORATION, et al., Defendants.'
            if m := PARTY_RE.match(t):
                who = re.sub(r"\s+et\.?\s+al\.?$", "", m[1].strip(" ,"), flags=re.I)
                if 2 <= len(who) <= 80 and not re.search(r"attorney|counsel|advocate|for\s*$", who, re.I):
                    role = m[2].lower().rstrip("s") if m[2].lower() != "accused" else "accused"
                    parties.append({"name": who.title() if who.isupper() else who, "role": role})
        if parties:
            f["parties"] = parties
            first = next((p for p in parties if p["role"] in ("plaintiff", "petitioner", "appellant", "complainant", "applicant")), None)
            second = next((p for p in parties if p["role"] in ("defendant", "respondent", "appellee", "accused")), None)
            if first and second:
                f["case_title"] = f"{first['name']} v. {second['name']}"
        if not f.get("case_title"):
            m = re.search(r"\b([A-Z][\w .&'-]{2,60}?)\s+(?:v\.|vs\.?|versus)\s+([A-Z][\w .&'-]{2,60}?)(?=[,.;]|\s{2}|$)", flat)
            if m:
                f["case_title"] = f"{m[1].strip()} v. {m[2].strip()}"
        m = re.search(r"\b((?:in the\s+)?(?:[A-Z][a-z]+\s+){0,4}court\b(?:\s+of\s+[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})?)", flat, re.I)
        if m:
            f["court"] = re.sub(r"^in the\s+", "", m[1].strip(), flags=re.I)
    if kind in ("E-mail", "Letter"):
        for key, pat in (("from", r"\bFrom\s*:\s*([^\n]+?)(?=\s+(?:To|Sent|Date|Subject|Cc)\s*:|$)"),
                         ("to", r"\bTo\s*:\s*([^\n]+?)(?=\s+(?:From|Sent|Date|Subject|Cc)\s*:|$)"),
                         ("subject", r"\b(?:Subject|Sub|Re)\s*:\s*([^\n]+?)(?=\s+(?:From|To|Sent|Date|Cc)\s*:|$)")):
            if m := re.search(pat, "\n".join(texts), re.I | re.M):
                f[key] = m[1].strip()[:200]
    return {k: v for k, v in f.items() if v}
