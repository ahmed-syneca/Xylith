"""Batch ingest of a folder and per-collection learning (no labels, no LLMs)."""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from .embed import Embedder, get_embedder
from .extract import extract
from .store import Store, flatten_values

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".gif"}


# ----------------------------------------------------------------- ingest
def ingest_folder(store: Store, folder: str | Path, embedder: Embedder | None = None, ocr_mode: str = "always",
                  batch: int = 32, workers: int | None = None,
                  progress: Callable[[dict], None] | None = None) -> dict:
    """Index every image under ``folder``. Unchanged files (same path+size+mtime) are skipped;
    changed files are fully re-extracted. Files that fail are reported, never silently dropped."""
    embedder = embedder or get_embedder()
    folder = Path(folder).resolve()
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    seen = {}
    for aid, rec in store.db.execute("SELECT id, record FROM assets"):
        f = json.loads(rec)["raw"]["file"]
        seen[f["path"]] = (f["bytes"], f["mtime"])
    todo = []
    for p in files:
        st = p.stat()
        from datetime import datetime, timezone
        key = (st.st_size, datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat())
        if seen.get(str(p)) != key:
            todo.append(p)
    stats = {"total": len(files), "skipped_unchanged": len(files) - len(todo), "indexed": 0, "failed": [],
             "seconds": {"extract": 0.0, "embed": 0.0, "store": 0.0}, "ocr_run": 0}
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    t_start = time.time()
    with ThreadPoolExecutor(workers) as pool:
        for s in range(0, len(todo), batch):
            chunk = todo[s:s + batch]
            t0 = time.time()
            results = list(pool.map(lambda p: _safe_extract(p, folder, ocr_mode), chunk))
            t1 = time.time()
            ok = [(p, r) for p, r in zip(chunk, results) if not isinstance(r, Exception)]
            for p, r in zip(chunk, results):
                if isinstance(r, Exception):
                    stats["failed"].append({"path": str(p), "error": f"{type(r).__name__}: {r}"})
            vecs = embedder.images([r[1] for _, r in ok]) if ok else []
            t2 = time.time()
            for (p, (record, _)), v in zip(ok, vecs):
                record["derived"]["embedding_model"] = embedder.model_id
                store.upsert(record, v, embedder.model_id)
                stats["ocr_run"] += bool(record["derived"]["ocr"].get("engine"))
            t3 = time.time()
            stats["indexed"] += len(ok)
            for k, dt in (("extract", t1 - t0), ("embed", t2 - t1), ("store", t3 - t2)):
                stats["seconds"][k] += dt
            if progress:
                progress({**stats, "done": s + len(chunk), "todo": len(todo), "elapsed": time.time() - t_start})
    stats["elapsed"] = time.time() - t_start
    return stats


def _safe_extract(path, root, ocr_mode):
    try:
        return extract(path, root, ocr_mode=ocr_mode)
    except Exception as exc:  # reported per file by the caller
        return exc


# ----------------------------------------------------------------- learning
def _auc(scores: np.ndarray, pos: np.ndarray) -> float:
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = scores.argsort().argsort() + 1
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def learn(store: Store, embedder: Embedder | None = None, k: int = 15, max_terms: int = 3000,
          visual_auc: float = 0.8) -> dict:
    """Mine vocabulary, ground it visually, propagate tags, cluster, and tune channel weights."""
    embedder = embedder or get_embedder()
    t0 = time.time()
    ids, V = store.matrix()
    n = len(ids)
    if n < 10:
        return {"error": "need at least 10 indexed images"}
    pos = {int(a): i for i, a in enumerate(ids)}

    # 1. vocabulary from every text field the collection has (names, folders, metadata, OCR)
    doc_terms: list[set[str]] = [set() for _ in range(n)]
    field_df: dict[str, Counter] = defaultdict(Counter)
    from .text import word_tokens

    confident_ocr = {}
    key_tokens: set[str] = set()  # metadata field NAMES (e.g. ImageLength) are searchable but are not vocabulary
    for aid, rec in store.db.execute("SELECT id, record FROM assets"):
        r = json.loads(rec)
        for section in ("exif", "iptc", "info", "image"):
            for key_path, _ in flatten_values(r["raw"].get(section, {})):
                key_tokens.update(word_tokens(key_path.replace(".", " ")))
        words = r["derived"].get("ocr", {}).get("words", [])
        confident_ocr[aid] = " ".join(word_tokens(" ".join(w["text"] for w in words if w["conf"] >= 70)))
    for aid, name, folder, meta in store.db.execute("SELECT rowid, name, folder, meta FROM fts"):
        if aid not in pos:
            continue
        # OCR words enter the learned vocabulary only when read confidently (they are all still searchable)
        for field, text in (("name", name), ("folder", folder), ("meta", meta), ("ocr", confident_ocr.get(aid, ""))):
            terms = {t for t in text.split() if len(t) >= 3 and t.isalpha() and t not in key_tokens}
            doc_terms[pos[aid]] |= terms
            field_df[field].update(terms)
    df = Counter(t for s in doc_terms for t in s)
    lo, hi = max(3, int(0.002 * n)), int(0.6 * n)
    vocab = [t for t, c in df.most_common() if lo <= c <= hi][:max_terms]

    # 2. visual grounding: does the image model separate images that mention the term from the rest?
    term_vecs = np.concatenate([embedder.texts(vocab[i:i + 64]) for i in range(0, len(vocab), 64)]) \
        if vocab else np.zeros((0, V.shape[1]))
    sims = V @ term_vecs.T if len(vocab) else np.zeros((n, 0))  # n x T
    has = np.zeros((n, len(vocab)), bool)
    col = {t: j for j, t in enumerate(vocab)}
    for i, terms in enumerate(doc_terms):
        for t in terms:
            j = col.get(t)
            if j is not None:
                has[i, j] = True
    aucs = np.array([_auc(sims[:, j], has[:, j]) for j in range(len(vocab))])
    rows = []
    for j, t in enumerate(vocab):
        fields = {f: field_df[f][t] for f in field_df if field_df[f][t]}
        kind = "visual" if aucs[j] >= visual_auc else "text"
        rows.append((t, int(df[t]), math.log(n / df[t]), json.dumps(fields), float(aucs[j]), kind))
    with store.lock, store.db:
        store.db.execute("DELETE FROM vocab")
        store.db.executemany("INSERT INTO vocab VALUES(?,?,?,?,?,?)", rows)

    # 3. k-NN graph over image vectors
    nbr_idx = np.zeros((n, k), np.int64)
    nbr_sim = np.zeros((n, k), np.float32)
    for s in range(0, n, 1024):
        S = V[s:s + 1024] @ V.T
        for r in range(S.shape[0]):
            S[r, s + r] = -1
        top = np.argpartition(-S, k, axis=1)[:, :k]
        nbr_idx[s:s + 1024] = top
        nbr_sim[s:s + 1024] = np.take_along_axis(S, top, 1)

    # 4. tag propagation for visually grounded terms: neighbours agree AND the model agrees
    visual_cols = [j for j in range(len(vocab)) if aucs[j] >= visual_auc]
    tag_rows = []
    w = np.clip(nbr_sim, 0, None)
    for j in visual_cols:
        vote = (w * has[nbr_idx, j]).sum(1) / np.maximum(w.sum(1), 1e-6)
        z = (sims[:, j] - sims[:, j].mean()) / (sims[:, j].std() + 1e-6)
        cand = np.where(~has[:, j] & (vote >= 0.5) & (z >= 1.0))[0]
        for i in cand:
            conf = float(vote[i] * (1 / (1 + math.exp(-(z[i] - 1.0)))))
            tag_rows.append((int(ids[i]), vocab[j], round(conf, 4), "propagated"))
    store.set_tags(tag_rows)

    # 5. clusters named by their most distinctive terms
    from sklearn.cluster import MiniBatchKMeans

    n_clusters = int(min(200, max(2, round(math.sqrt(n / 2)))))
    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=0, n_init=3, batch_size=2048).fit(V)
    labels = km.labels_
    meta_only = np.array([field_df["meta"][t] >= df[t] and not any(field_df[f][t] for f in ("name", "folder", "ocr"))
                          for t in vocab], bool)
    cent = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    names = []
    for c in range(n_clusters):
        members = np.where(labels == c)[0]
        if not len(members):
            continue
        inside = has[members].mean(0)
        overall = has.mean(0) + 1e-6
        lift = inside * np.log(inside / overall + 1e-6)
        lift[meta_only] = -np.inf  # name clusters by what files/images say, not by software/camera fields
        top = [vocab[j] for j in np.argsort(-lift)[:4] if inside[j] >= 0.2]
        names.append((c, json.dumps(top), int(len(members))))
    with store.lock, store.db:
        store.db.execute("DELETE FROM clusters")
        store.db.executemany("INSERT INTO clusters VALUES(?,?,?)",
                             [(int(ids[i]), int(labels[i]), float(V[i] @ cent[labels[i]])) for i in range(n)])
        store.db.execute("DELETE FROM cluster_names")
        store.db.executemany("INSERT INTO cluster_names VALUES(?,?,?)", names)

    # 6. channel weights: how well does the image vector retrieve what the collection's own text says?
    # chance-corrected: a term on 40% of images gets P@10 = 0.4 by luck, which is not understanding
    probe = [j for j in np.argsort(-has.sum(0))[:150]]
    lifts = []
    for j in probe:
        base = has[:, j].mean()
        top = np.argsort(-sims[:, j])[:10]
        lifts.append((has[top, j].mean() - base) / max(1e-6, 1 - base))
    lift = float(np.clip(np.mean(lifts), 0, 1)) if lifts else 0.0
    # how much of this collection's own language can the image model see?
    grounded = len(visual_cols) / max(1, len(vocab))
    vec_quality = float(np.clip(3 * grounded, 0, 1))
    weights = {"keyword": 1.0, "keyword_any": 0.25, "ident": 3.0,
               "vector": round(max(0.1, 1.5 * vec_quality), 3),
               "tags": round(max(0.1, 0.75 * vec_quality), 3), "colour": round(0.2 + 0.4 * vec_quality, 3)}
    store.set_setting("weights", weights)
    summary = {"assets": n, "vocab": len(vocab), "visual_terms": len(visual_cols), "propagated_tags": len(tag_rows),
               "clusters": n_clusters, "vector_probe_lift@10": round(lift, 3), "visually_grounded_share": round(grounded, 3), "weights": weights,
               "seconds": round(time.time() - t0, 1),
               "top_visual_terms": [vocab[j] for j in sorted(visual_cols, key=lambda j: -aucs[j])[:25]]}
    store.set_setting("learn_summary", summary)
    return summary
