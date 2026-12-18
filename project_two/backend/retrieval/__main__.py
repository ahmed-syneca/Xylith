"""CLI: python -m retrieval index|learn|search ...  (run from project_two/backend)."""

import argparse
import json

from .pipeline import ingest_folder, learn
from .query import Searcher
from .store import Store


def main():
    ap = argparse.ArgumentParser(prog="python -m retrieval")
    ap.add_argument("db", help="collection database file, e.g. data/retrieval/fashion.sqlite")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index"); i.add_argument("folder"); i.add_argument("--ocr", default="always",
                                                                         choices=["auto", "always", "never"])
    sub.add_parser("learn")
    s = sub.add_parser("search"); s.add_argument("query"); s.add_argument("--limit", type=int, default=10)
    a = ap.parse_args()
    store = Store(a.db)
    if a.cmd == "index":
        stats = ingest_folder(store, a.folder, ocr_mode=a.ocr,
                              progress=lambda p: print(f"  {p['done']}/{p['todo']}  {p['elapsed']:.0f}s", flush=True))
        print(json.dumps({k: v for k, v in stats.items() if k != "failed"} | {"failed": len(stats["failed"])}, indent=1))
        for f in stats["failed"][:20]:
            print("FAILED", f)
    elif a.cmd == "learn":
        print(json.dumps(learn(store), indent=1))
    else:
        out = Searcher(store).search(a.query, a.limit)
        print(json.dumps({k: out[k] for k in ("parsed", "relaxed_date_filter", "timing_ms")}, indent=1))
        for r in out["results"]:
            print(f"{r['score']:.4f}  {r['date']}  {r['path']}  {r['matched_by']}  dups={len(r['duplicates'])}")


if __name__ == "__main__":
    main()
