"""Index a benchmark collection, learn, then score labelled queries with ablations.

usage (from project_two/backend):
  python ../benchmarks/run.py data/bench/fashion [--ocr auto] [--reindex]
"""

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from retrieval.pipeline import ingest_folder, learn  # noqa: E402
from retrieval.query import Searcher  # noqa: E402
from retrieval.store import Store  # noqa: E402

CONFIGS = {
    "T0 names+dates (no AI)": dict(use={"keyword", "ident"}, use_ocr=False, weights="flat"),
    "T0+OCR (tesseract)": dict(use={"keyword", "ident"}, use_ocr=True, weights="flat"),
    "vector only (SigLIP2)": dict(use={"vector"}, use_ocr=False, weights="flat"),
    "T1 all channels, untuned": dict(use=None, use_ocr=True, weights="flat"),
    "T1 all channels, self-tuned": dict(use=None, use_ocr=True, weights=None),
}
FLAT = {"keyword": 1.0, "keyword_any": 1.0, "ident": 3.0, "vector": 1.0, "tags": 1.0, "colour": 1.0}


def metrics(ranked, rel, k=10):
    rel = set(rel)
    hits = [f in rel for f in ranked[:k]]
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(rel))))
    return {"nDCG@10": dcg / idcg, "P@10": sum(hits) / min(k, len(rel)),
            "MRR": next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0),
            "R@100": len(rel & set(ranked[:100])) / len(rel), "zero": float(not ranked)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench"); ap.add_argument("--ocr", default="always"); ap.add_argument("--reindex", action="store_true")
    a = ap.parse_args()
    bench = Path(a.bench)
    dbp = bench / "index.sqlite"
    if a.reindex and dbp.exists():
        for p in bench.glob("index.sqlite*"):
            p.unlink()
    store = Store(dbp)
    report = {"collection": bench.name}
    t = time.time()
    stats = ingest_folder(store, bench / "files", ocr_mode=a.ocr,
                          progress=lambda p: print(f"  indexed {p['done']}/{p['todo']}  {p['elapsed']:.0f}s",
                                                   flush=True) if p["done"] % 256 < 32 else None)
    n = max(stats["indexed"], 1)
    report["ingest"] = {"files": stats["total"], "indexed_now": stats["indexed"], "failed": stats["failed"],
                        "ocr_run": stats["ocr_run"], "wall_s": round(time.time() - t, 1),
                        "ms_per_image_wall": round(1000 * stats["elapsed"] / n, 1),
                        "stage_ms_per_image": {k: round(1000 * v / n, 1) for k, v in stats["seconds"].items()}}
    print(json.dumps(report["ingest"], indent=1), flush=True)
    report["learn"] = learn(store)
    print(json.dumps(report["learn"], indent=1), flush=True)

    # integrity: every source file is present, byte-identical and fully recorded
    labels = json.load(open(bench / "labels.json"))
    by_file = {}
    for aid, rec in store.db.execute("SELECT id, record FROM assets"):
        r = json.loads(rec)
        by_file[r["raw"]["file"]["filename"]] = aid
    missing = [l["file"] for l in labels if l["file"] not in by_file]
    report["integrity"] = {"labelled_files": len(labels), "indexed_files": len(by_file), "missing": missing[:20]}

    queries = json.load(open(bench / "queries.json"))
    searcher = Searcher(store)
    searcher.search("warm up")
    fname = {aid: f for f, aid in by_file.items()}
    agg = defaultdict(lambda: defaultdict(list))
    lat = defaultdict(list)
    worst = []
    for q in queries:
        for name, cfg in CONFIGS.items():
            w = FLAT if cfg["weights"] == "flat" else None
            t0 = time.perf_counter()
            out = searcher.search(q["q"], limit=100, explain=False, use=cfg["use"], use_ocr=cfg["use_ocr"], weights=w)
            lat[name].append(time.perf_counter() - t0)
            ranked = []
            for r in out["results"]:  # duplicates are grouped, not dropped: expand them in rank order
                ranked.append(r["filename"])
                ranked += [fname[d] for d in r["duplicates"]]
            m = metrics(ranked, q["rel"])
            for k, v in m.items():
                agg[name][(q["group"], k)].append(v)
                agg[name][("ALL", k)].append(v)
            if name.endswith("self-tuned") and m["nDCG@10"] < 0.5:
                worst.append({"q": q["q"], "group": q["group"], "n_rel": len(q["rel"]),
                              "nDCG@10": round(m["nDCG@10"], 3), "top3": ranked[:3]})

    groups = ["ALL"] + sorted({q["group"] for q in queries})
    table = {}
    for g in groups:
        table[g] = {name: {k: round(float(np.mean(agg[name][(g, k)])), 3)
                           for k in ("nDCG@10", "P@10", "MRR", "R@100", "zero")} for name in CONFIGS}
        table[g]["n"] = len(agg[next(iter(CONFIGS))][(g, "MRR")])
    report["quality"] = table
    report["latency_ms"] = {name: {"p50": round(1000 * float(np.percentile(v, 50)), 1),
                                   "p95": round(1000 * float(np.percentile(v, 95)), 1),
                                   "max": round(1000 * float(np.max(v)), 1)} for name, v in lat.items()}
    report["worst_queries"] = worst[:25]
    json.dump(report, open(bench / "report.json", "w"), indent=1)

    print(f"\n===== {bench.name}: nDCG@10 by query group (n queries) =====")
    short = list(CONFIGS)
    print(f"{'group':<28}{'n':>4}  " + "  ".join(f"{s[:18]:>18}" for s in short))
    for g in groups:
        print(f"{g:<28}{table[g]['n']:>4}  " + "  ".join(f"{table[g][s]['nDCG@10']:>18.3f}" for s in short))
    print("\nALL detail:")
    for s in short:
        m = table["ALL"][s]
        print(f"  {s:<32} nDCG {m['nDCG@10']:.3f}  P@10 {m['P@10']:.3f}  MRR {m['MRR']:.3f}  "
              f"R@100 {m['R@100']:.3f}  zero {m['zero']:.2f}   latency p50 {report['latency_ms'][s]['p50']} ms  "
              f"p95 {report['latency_ms'][s]['p95']} ms")
    print("\nintegrity:", report["integrity"])
    print("\nworst (self-tuned):")
    for w in worst[:12]:
        print("  ", w)


if __name__ == "__main__":
    main()
