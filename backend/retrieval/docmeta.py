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
PHONE_RE = re.compile(r"(?<![\w/])(?:\+\d{1,3}[\s.-]?)?(?:[6-9]\d{4}[\s.-]?\d{5}|"  # Indian mobiles: 98450 12345
                      r"(?:\(\d{2,4}\)[\s.-]?|\d{2,5}[\s.-])?\d{3,4}[\s.-]?\d{3,4})(?![\w/])")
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
    # hospital and engineering records first: they share words (amount due, description) with invoices and resumes
    # a discharge summary names the patient, hospital and diagnosis too: before the bill
    ("Discharge summary", ("discharge summary", "date of admission", "date of discharge", "admitted on", "discharged on",
                           "course in hospital", "admission date", "discharge date", "discharge diagnosis",
                           "discharge instructions", "hospital course"), 2),
    ("Medical bill", ("patient", "hospital", "cpt", "icd", "diagnosis", "charges", "amount due", "insurance", "billed",
                      "guarantor", "mrn"), 4),
    ("Lab report", ("test name", "reference range", "biological reference", "normal range", "specimen", "sample type",
                    "laboratory", "pathology", "haemoglobin", "hemoglobin", "units", "result"), 3),
    ("Prescription", ("prescription", "rx", "tablet", "capsule", "syrup", "dosage", "twice daily", "once daily",
                      "after food", "before food", "refill"), 3),
    ("Engineering drawing", ("drawing no", "drg no", "dwg no", "drawing number", "scale", "drawn by", "checked by",
                             "approved by", "tolerance", "projection", "dimensions in mm", "sheet", "revision",
                             "chkd by", "appvd by", "dwn by", "general notes", "n.t.s", "do not scale", "title block"), 4),
    ("Test / inspection report", ("test report", "test certificate", "inspection report", "inspection", "specification",
                                  "observed", "acceptance criteria", "tested by", "inspected by", "remarks", "result"), 3),
    ("Bill of materials", ("bill of materials", "bom", "part no", "part number", "qty", "quantity", "item no", "material",
                           "unit"), 4),
    ("Maintenance record", ("maintenance", "service record", "work order", "technician", "equipment", "serial no",
                            "next due", "last service", "breakdown"), 3),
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
                 "interests", "references", "personal details", "declaration", "activities", "courses", "training",
                 "about me", "career summary", "employment history", "work history", "core competencies", "core skills",
                 "academic qualifications", "educational qualifications", "education details", "professional skills",
                 "soft skills", "extracurricular activities", "honors and awards", "accomplishments",
                 "academic projects", "personal projects", "key projects", "languages known", "strengths",
                 "contact", "contact details", "personal information", "professional experience summary")
# a resume's sections under one name each: ('WORK EXPERIENCE', 'Employment history') -> experience
RESUME_SECTIONS = {
    "summary": ("summary", "profile", "objective", "career objective", "professional summary", "about me",
                "career summary", "professional experience summary"),
    "experience": ("experience", "work experience", "professional experience", "employment", "employment history",
                   "work history"),
    "internships": ("internships", "internship"),
    "education": ("education", "academic", "qualifications", "academic qualifications", "educational qualifications",
                  "education details"),
    "skills": ("skills", "technical skills", "key skills", "core competencies", "core skills", "professional skills",
               "soft skills", "strengths"),
    "projects": ("projects", "academic projects", "personal projects", "key projects"),
    "certifications": ("certifications", "certificates", "courses", "training"),
    "achievements": ("achievements", "awards", "honors and awards", "accomplishments"),
    "languages": ("languages", "languages known"),
    "interests": ("interests", "hobbies", "activities", "extracurricular activities"),
}
_SECTION_OF = {h: k for k, hs in RESUME_SECTIONS.items() for h in hs}
_YEAR = r"(?:19|20)\d\d"
DATE_RANGE_RE = re.compile(rf"((?:(?:{MONTHS})\.?\s*)?(?:\d{{1,2}}/)?{_YEAR})\s*(?:-|–|—|to|till)\s*"
                           rf"((?:(?:{MONTHS})\.?\s*)?(?:\d{{1,2}}/)?{_YEAR}|present|current|now|till date|date|ongoing)", re.I)
DEGREE_RE = re.compile(r"\b(b\.?\s?tech|m\.?\s?tech|b\.?e\b|m\.?e\b|b\.?sc|m\.?sc|b\.?com|m\.?com|b\.?a\b|m\.?a\b|bca|mca|"
                       r"mba|bba|ph\.?d|doctorate|bachelor|master|diploma|associate|high school|secondary|"
                       r"class\s+(?:x|xii|10|12)|hsc|ssc|10th|12th|puc|intermediate|matriculation|cbse|icse)", re.I)
EMPLOYER_RE = re.compile(r"\b(ltd|limited|inc|llc|llp|pvt|corp|corporation|company|technologies|technology|solutions|"
                         r"systems|services|labs|consulting|consultancy|bank|group|industries|university|"
                         r"hospital|institute|global|india|infotech|networks)\b", re.I)

ROLE_RE = re.compile(r"\b(engineer|developer|manager|analyst|intern|consultant|designer|lead|architect|scientist|"
                     r"associate|officer|executive|director|specialist|administrator|teacher|professor|lecturer|"
                     r"assistant|head|vp|president|coordinator|trainee|programmer|accountant|nurse|doctor|technician|"
                     r"supervisor|founder|owner|researcher|fellow|tester|advisor|representative|clerk)s?\b", re.I)


def _resume_blocks(texts: list[str]) -> tuple[dict[str, list[str]], list[str]]:
    """The lines under each resume heading, by section name; and the lines above the first heading."""
    out: dict[str, list[str]] = {}
    top: list[str] = []
    cur = None
    for t in texts:
        t = t.strip()
        head = re.sub(r"[^a-z ]", "", t.lower()).strip()
        if head in SECTION_HEADS and len(t.split()) <= 4:
            cur = _SECTION_OF.get(head, head)
            out.setdefault(cur, [])
            continue
        m = re.match(r"^\s*([A-Za-z ]{3,30}):\s*(.+)$", t)
        if m and m[1].strip().lower() in SECTION_HEADS:
            cur = _SECTION_OF.get(m[1].strip().lower(), m[1].strip().lower())
            out.setdefault(cur, []).append(m[2].strip())
            continue
        if cur:
            out[cur].append(t)
        else:
            top.append(t)
    return {k: v for k, v in out.items() if v}, top


def _role_and_employer(head: str) -> tuple[str, str]:
    """'Senior Software Engineer, Razorpay' / 'Software Engineer at Infosys' / 'Infosys Ltd | Analyst'."""
    head = head.strip(" ,|-–—")
    m = re.match(r"(.+?)\s+(?:at|@)\s+(.+)$", head)
    parts = [m[1], m[2]] if m else [p.strip() for p in re.split(r"\s*(?:,|\||–|—|\s-\s)\s*", head, maxsplit=1) if p.strip()]
    if len(parts) < 2:
        return ("", parts[0]) if parts and EMPLOYER_RE.search(parts[0]) else ((parts[0], "") if parts else ("", ""))
    a, b = parts
    ra, rb = bool(ROLE_RE.search(a)), bool(ROLE_RE.search(b))
    if (rb and not ra) or (ra == rb and EMPLOYER_RE.search(a) and not EMPLOYER_RE.search(b)):
        a, b = b, a  # 'Infosys Ltd, Analyst': the job title first
    return a, b


def resume_fields(texts: list[str]) -> dict[str, Any]:
    """What a resume says, field by field: the person, their title and location, each job (role,
    employer, when), years of experience, education, skills, certifications, languages."""
    blocks, top = _resume_blocks(texts)
    r: dict[str, Any] = {}
    # the name, then a title line and a contact line under it
    name_at = None
    for i, t in enumerate(top[:4]):
        words = t.split()
        if 2 <= len(words) <= 4 and all(re.fullmatch(r"[A-Z][A-Za-z.'-]*|[A-Z.]+", w) for w in words) \
                and "resume" not in t.lower() and not EMPLOYER_RE.search(t):
            r["resume_name"] = t.strip().title() if t.isupper() else t.strip()
            name_at = i
            break
    for t in top[(name_at + 1) if name_at is not None else 0:][:4]:
        bits = [b.strip() for b in re.split(r"\s*[|•·]\s*", t) if b.strip()]
        for b in bits:
            if EMAIL_RE.search(b) or URL_RE.search(b) or re.search(r"\d{5}", b):
                continue
            # a known place, or 'Pune, Maharashtra' among the contact details
            if _PLACE_RE.search(b) or CITY_STATE_ZIP_RE.search(b) or (len(bits) > 1 and re.fullmatch(
                    r"[A-Z][a-z]+(?:\s[A-Z][a-z]+)?,\s*[A-Z][a-z]+(?:\s[A-Z][a-z]+)*(?:,\s*[A-Z][a-z]+)?", b)):
                r.setdefault("location", b.strip(" ,"))
            elif len(bits) == 1 and 1 <= len(b.split()) <= 7 and not re.search(r"\d", b) and "headline" not in r \
                    and "location" not in r:
                r["headline"] = b
    flat = " ".join(texts)
    if m := re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[\w-]+/?", flat, re.I):
        r["linkedin"] = m[0]
    if m := re.search(r"(?:https?://)?(?:www\.)?github\.com/[\w-]+/?", flat, re.I):
        r["github"] = m[0]
    # each job: the line(s) naming role and employer, with the dates on it or under it
    jobs = []
    for sec in ("experience", "internships"):
        lines = blocks.get(sec) or []
        for i, t in enumerate(lines):
            m = DATE_RANGE_RE.search(t)
            if not m:
                continue
            head = (t[:m.start()] + t[m.end():]).strip(" ,|()-–—")
            if len(head.split()) < 2 and i > 0 and not DATE_RANGE_RE.search(lines[i - 1]):
                head = lines[i - 1]
            role, employer = _role_and_employer(head)
            if not (role or employer):
                continue
            jobs.append({"role": role, "employer": employer, "start": m[1].strip(), "end": m[2].strip(),
                         "intern": sec == "internships"})
    if jobs:
        r["experience"] = [", ".join(x for x in (j["role"], j["employer"]) if x) + f" ({j['start']} – {j['end'].title() if j['end'].isalpha() else j['end']})"
                           for j in jobs]
        now = next((j for j in jobs if re.match(r"present|current|now|till|date|ongoing", j["end"], re.I) and not j["intern"]), None)
        if now:
            if now["role"]:
                r["current_role"] = now["role"]
            if now["employer"]:
                r["current_company"] = now["employer"]
    # years of experience: as written ('6 years of experience'), else from the first job to now
    if m := re.search(r"(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)\b(?:\s+of)?(?:\s+\w+){0,3}?\s+(?:experience|exp)\b", flat, re.I):
        r["years_experience"] = f"{m[1]} years (as written)"
    elif jobs:
        starts = [int(y) for j in jobs if not j["intern"] for y in re.findall(_YEAR, j["start"])]
        if starts:
            from datetime import date
            ends = [date.today().year if re.match(r"[a-z]", j["end"], re.I) else int((re.findall(_YEAR, j["end"]) or [0])[0])
                    for j in jobs if not j["intern"]]
            span = max(ends) - min(starts)
            if span > 0:
                r["years_experience"] = f"about {span} years (since {min(starts)})"
    # education: one entry per degree, its college, years and grade together
    edu: list[str] = []
    for t in blocks.get("education") or []:
        if DEGREE_RE.search(t) or not edu:
            edu.append(t)
        else:
            edu[-1] += " · " + t
    if edu:
        r["education"] = [" ".join(e.split()) for e in edu][:6]
    # skills: one list, whatever they were split by
    sk = []
    for t in blocks.get("skills") or []:
        t = re.sub(r"^[A-Za-z /&]{2,30}:\s*", "", t)  # 'Languages: Python, Go' -> 'Python, Go'
        sk += [s.strip(" .") for s in re.split(r"\s*[,;|•·]\s*|\s{2,}", t) if s.strip(" .")]
    sk = [s for s in _uniq(sk) if len(s.split()) <= 5]
    if sk:
        r["skills"] = sk[:40]
    for sec in ("certifications", "projects", "achievements"):
        if blocks.get(sec):
            r[sec] = [" ".join(t.split()) for t in blocks[sec]][:10]
    if blocks.get("languages"):
        r["languages"] = _uniq(s for t in blocks["languages"] for s in re.split(r"\s*[,;|•·]\s*", t) if s.strip())[:10]
    if blocks.get("interests"):
        r["interests"] = _uniq(s for t in blocks["interests"] for s in re.split(r"\s*[,;|•·]\s*", t) if s.strip())[:12]
    if blocks.get("summary"):
        r["summary"] = " ".join(blocks["summary"])[:600]
    # any other heading ('Declaration', 'Personal details'): shown as it is
    other = {k: " · ".join(v)[:600] for k, v in blocks.items() if k not in RESUME_SECTIONS}
    if other:
        r["sections"] = other
    return r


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
        f.update(resume_fields(texts))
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
