"""Build benchmark collections + labelled query sets from two Kaggle datasets.

  fashion      paramaggarwal/fashion-product-images-dataset (archive.zip, MIT)
  engineering  devp1866/engineering-blueprints-and-bill-of-materials-dataset (CC-BY-SA-4.0)

Labels are used ONLY to write the answer key (queries.json); the pipeline never sees them.
The only information given to the pipeline is what a real archive has: a file name and a file date.

usage: python prepare.py fashion  ARCHIVE_ZIP OUT_DIR [--per-type 70] [--renamed 0.4]
       python prepare.py engineering DATASET_DIR OUT_DIR
"""

import argparse
import csv
import io
import json
import os
import random
import re
import shutil
import zipfile
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

TYPES = ["Tshirts", "Shirts", "Kurtas", "Sarees", "Tops", "Dresses", "Jeans", "Trousers", "Shorts", "Casual Shoes",
         "Sports Shoes", "Formal Shoes", "Heels", "Flats", "Sandals", "Handbags", "Backpacks", "Watches", "Sunglasses",
         "Belts", "Jackets", "Sweatshirts", "Kurtis", "Dupatta", "Track Pants", "Leggings", "Clutches", "Flip Flops",
         "Caps"]
QUERY_WORD = {"Tshirts": "t-shirts", "Casual Shoes": "casual shoes", "Sports Shoes": "sports shoes",
              "Formal Shoes": "formal shoes", "Flip Flops": "flip flops", "Track Pants": "track pants",
              "Dupatta": "dupattas"}
SYNONYMS = {"Tshirts": "tees", "Trousers": "pants", "Casual Shoes": "sneakers", "Sports Shoes": "running shoes",
            "Handbags": "purses", "Backpacks": "school bags", "Watches": "wrist watches", "Sunglasses": "shades",
            "Sweatshirts": "hoodies", "Track Pants": "joggers", "Flip Flops": "slippers", "Heels": "high heels",
            "Caps": "baseball caps", "Jeans": "denims", "Sarees": "saris"}
COLOR = {"Black": "black", "White": "white", "Off White": "white", "Grey": "gray", "Grey Melange": "gray",
         "Charcoal": "gray", "Silver": "gray", "Steel": "gray", "Red": "red", "Maroon": "red", "Burgundy": "red",
         "Orange": "orange", "Peach": "orange", "Yellow": "yellow", "Mustard": "yellow", "Gold": "yellow",
         "Green": "green", "Olive": "green", "Sea Green": "green", "Lime Green": "green", "Teal": "teal",
         "Blue": "blue", "Navy Blue": "blue", "Turquoise Blue": "teal", "Purple": "purple", "Lavender": "purple",
         "Mauve": "purple", "Pink": "pink", "Magenta": "pink", "Rose": "pink", "Brown": "brown",
         "Coffee Brown": "brown", "Tan": "brown", "Beige": "beige", "Cream": "beige", "Khaki": "beige"}
SEASON_MONTHS = {"Summer": (6, 8), "Fall": (9, 11), "Winter": (12, 14), "Spring": (3, 5)}
DIWALI = {2010: "2010-11-05", 2011: "2011-10-26", 2012: "2012-11-13", 2013: "2013-11-03", 2014: "2014-10-23",
          2015: "2015-11-11", 2016: "2016-10-30", 2017: "2017-10-19", 2018: "2018-11-07"}


def set_mtime(path: Path, d: date):
    ts = datetime(d.year, d.month, d.day, 12, 0).timestamp()
    os.utime(path, (ts, ts))


def word(t):
    return QUERY_WORD.get(t, t.lower())


def fashion(src_zip, out, per_type, renamed, seed):
    rng = random.Random(seed)
    z = zipfile.ZipFile(src_zip)
    names = {n.rsplit("/", 1)[-1]: n for n in z.namelist() if n.endswith(".jpg") and "/images/" in n}
    styles = next(n for n in z.namelist() if n.endswith("styles.csv"))
    reader = csv.reader(io.TextIOWrapper(z.open(styles), encoding="utf-8"))
    header = next(reader)[:9] + ["productDisplayName"]
    rows = []
    for line in reader:
        if len(line) >= 10:
            r = dict(zip(header[:9], line[:9]))
            r["productDisplayName"] = ",".join(line[9:]).strip()
            rows.append(r)
    files = out / "files"
    shutil.rmtree(files, ignore_errors=True)
    files.mkdir(parents=True)
    corpus = []
    for t in TYPES:
        pool = [r for r in rows if r["articleType"] == t and r["year"] and r["season"] in SEASON_MONTHS
                and f"{r['id']}.jpg" in names]
        corpus += rng.sample(pool, min(per_type, len(pool)))
    for r in corpus:
        a, b = SEASON_MONTHS[r["season"]]
        m = rng.randint(a, b)
        y = int(r["year"]) + (m > 12)
        m = (m - 1) % 12 + 1
        d = date(y, m, 1) + timedelta(days=rng.randint(0, 27))
        if rng.random() < renamed:
            fname = f"IMG_{r['id']}.jpg"
        else:
            slug = re.sub(r"[^A-Za-z0-9]+", rng.choice(["_", "-", " "]), r["productDisplayName"]).strip("_- ")
            fname = f"{slug}_{r['id']}.jpg"
        dest = files / fname
        with z.open(names[f"{r['id']}.jpg"]) as src, open(dest, "wb") as dst:
            shutil.copyfileobj(src, dst)
        set_mtime(dest, d)
        r.update(file=fname, date=d.isoformat(), color=COLOR.get(r["baseColour"]), renamed=fname.startswith("IMG_"))
    json.dump(corpus, open(out / "labels.json", "w"), indent=0)

    # -------- labelled queries (relevance from labels only)
    def rel(**c):
        out_ = []
        for r in corpus:
            ok = True
            for k, v in c.items():
                if k == "window":
                    ok &= v[0] <= r["date"] <= v[1]
                elif k == "color":
                    ok &= r["color"] == v
                else:
                    ok &= r[k] == v
            if ok:
                out_.append(r["file"])
        return out_

    Q = []
    for t in TYPES:
        Q.append({"group": "type", "q": word(t), "rel": rel(articleType=t)})
        if t in SYNONYMS:
            Q.append({"group": "synonym", "q": SYNONYMS[t], "rel": rel(articleType=t)})
    combos = Counter((r["articleType"], r["color"]) for r in corpus if r["color"])
    c2 = [k for k, n in combos.items() if n >= 3]; rng.shuffle(c2)
    for t, c in c2[:40]:
        Q.append({"group": "colour+type", "q": f"{c} {word(t)}", "rel": rel(articleType=t, color=c)})
    combos = Counter((r["gender"], r["articleType"], r["color"]) for r in corpus if r["color"] and r["gender"] in
                     ("Men", "Women"))
    c3 = [k for k, n in combos.items() if n >= 3]; rng.shuffle(c3)
    for g, t, c in c3[:30]:
        Q.append({"group": "gender+colour+type", "q": f"{g.lower()} {c} {word(t)}",
                  "rel": rel(gender=g, articleType=t, color=c)})
    combos = Counter((r["articleType"], r["season"], r["date"][:4]) for r in corpus)
    c4 = [k for k, n in combos.items() if n >= 3]; rng.shuffle(c4)
    for t, s, y in c4[:30]:
        a, b = SEASON_MONTHS[s]
        y = int(y)
        start = date(y, a, 1)
        by, bm = y + (b > 12), (b - 1) % 12 + 1
        end = date(by + (bm == 12), bm % 12 + 1, 1) - timedelta(days=1)
        Q.append({"group": "type+season+year", "q": f"{word(t)} {s.lower()} {y}",
                  "rel": rel(articleType=t, window=(start.isoformat(), end.isoformat()))})
    for y, d in DIWALI.items():
        dd = date.fromisoformat(d)
        win = ((dd - timedelta(days=30)).isoformat(), (dd + timedelta(days=7)).isoformat())
        for t in ("Kurtas", "Sarees", "Kurtis"):
            r_ = rel(articleType=t, window=win)
            if len(r_) >= 1:
                Q.append({"group": "event (diwali)", "q": f"diwali {y} {word(t)}", "rel": r_})
    picks = rng.sample(corpus, 40)
    for r in picks:
        Q.append({"group": "id lookup", "q": r["id"], "rel": [r["file"]]})
    json.dump([q for q in Q if q["rel"]], open(out / "queries.json", "w"), indent=0)
    print(f"fashion: {len(corpus)} files ({sum(r['renamed'] for r in corpus)} renamed IMG_), "
          f"{len(Q)} queries " + str(Counter(q['group'] for q in Q)))


def engineering(src, out, seed):
    rng = random.Random(seed)
    src = Path(src)
    gt = next(src.rglob("blueprint_ground_truth.csv"))
    imgs = {p.name: p for p in src.rglob("*.jpg")}
    files = out / "files"
    shutil.rmtree(files, ignore_errors=True)
    files.mkdir(parents=True)
    corpus = []
    for row in csv.DictReader(open(gt)):
        j = json.loads(row["json_data"])
        m = j["metadata"]
        dest = files / row["filename"]
        shutil.copy2(imgs[row["filename"]], dest)
        set_mtime(dest, date.fromisoformat(m["date_issued"]))
        corpus.append({"file": row["filename"], "domain": j["domain"], "drawing_no": m["drawing_no"],
                       "project": m["project_name"], "client": m["client"], "drawn_by": m["drawn_by"],
                       "date": m["date_issued"], "parts": sorted({b["part_no"] for b in j["bill_of_materials"]}),
                       "vendors": sorted({b["vendor"] for b in j["bill_of_materials"]})})
    json.dump(corpus, open(out / "labels.json", "w"), indent=0)

    def rel(f):
        return [r["file"] for r in corpus if f(r)]

    Q = []
    for d in sorted({r["domain"] for r in corpus}):
        Q.append({"group": "discipline", "q": f"{d.lower()} drawings", "rel": rel(lambda r: r["domain"] == d)})
    for c in sorted({r["client"] for r in corpus}):
        for d in sorted({r["domain"] for r in corpus}):
            Q.append({"group": "client+discipline", "q": f"{c.split()[0].lower()} {d.lower()}",
                      "rel": rel(lambda r: r["client"] == c and r["domain"] == d)})
    for p in sorted({r["project"] for r in corpus}):
        Q.append({"group": "project", "q": p.lower(), "rel": rel(lambda r: r["project"] == p)})
    for r in rng.sample(corpus, 40):
        Q.append({"group": "drawing number (exact)", "q": r["drawing_no"],
                  "rel": rel(lambda x, n=r["drawing_no"]: x["drawing_no"] == n)})
    for r in rng.sample(corpus, 20):
        n = r["drawing_no"].replace("-", "")
        Q.append({"group": "drawing number (no dash)", "q": n,
                  "rel": rel(lambda x, n=r["drawing_no"]: x["drawing_no"] == n)})
    parts = Counter(p for r in corpus for p in r["parts"])
    for p, _ in parts.most_common(25):
        Q.append({"group": "part number", "q": p, "rel": rel(lambda r, p=p: p in r["parts"])})
    months = Counter((r["domain"], r["date"][:7]) for r in corpus)
    mk = [k for k, n in months.items() if n >= 3]; rng.shuffle(mk)
    for d, ym in mk[:25]:
        y, m = map(int, ym.split("-"))
        mname = date(y, m, 1).strftime("%B").lower()
        Q.append({"group": "discipline+month", "q": f"{d.lower()} {mname} {y}",
                  "rel": rel(lambda r, d=d, ym=ym: r["domain"] == d and r["date"].startswith(ym))})
    for p in sorted({r["drawn_by"] for r in corpus}):
        last = p.split()[1].strip("()")
        Q.append({"group": "drawn by", "q": f"drawn by {p.split('(')[0].strip()}",
                  "rel": rel(lambda r, p=p: r["drawn_by"] == p)})
    json.dump([q for q in Q if q["rel"]], open(out / "queries.json", "w"), indent=0)
    print(f"engineering: {len(corpus)} files, {len(Q)} queries " + str(Counter(q['group'] for q in Q)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["fashion", "engineering"])
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--per-type", type=int, default=70)
    ap.add_argument("--renamed", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fashion(a.src, out, a.per_type, a.renamed, a.seed) if a.kind == "fashion" else engineering(a.src, out, a.seed)
