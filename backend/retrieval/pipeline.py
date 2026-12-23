"""Batch ingest of a folder and per-collection learning (no labels, no LLMs)."""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from .embed import ENABLED as SIGLIP_ENABLED, Embedder, get_embedder
from .extract import extract
from .store import Store, flatten_values

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".gif"}


# ----------------------------------------------------------------- ingest
def ingest_folder(store: Store, folder: str | Path, embedder: Embedder | None = None, ocr_mode: str = "always",
                  batch: int = 32, workers: int | None = None,
                  progress: Callable[[dict], None] | None = None,
                  should_stop: Callable[[], bool] | None = None) -> dict:
    """Index every image under ``folder``. Unchanged files (same path+size+mtime) are skipped;
    changed files are fully re-extracted. Files that fail are reported, never silently dropped.
    ``should_stop`` is checked between batches; a stopped run resumes where it left off next time,
    because everything already stored is skipped as unchanged."""
    # image vectors only when the picture-similarity model is switched on (off by default: Mirage only)
    embedder = embedder or (get_embedder() if SIGLIP_ENABLED else None)
    folder = Path(folder).resolve()
    files = list_images(folder)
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
    if progress:
        progress({**stats, "done": 0, "todo": len(todo), "elapsed": 0.0})
    with ThreadPoolExecutor(workers) as pool:
        for s in range(0, len(todo), batch):
            if should_stop and should_stop():
                stats["stopped"] = True
                break
            chunk = todo[s:s + batch]
            t0 = time.time()
            results, last_report = [], 0.0
            for r in pool.map(lambda p: _safe_extract(p, folder, ocr_mode), chunk):  # yields in order as files finish
                results.append(r)
                if progress and time.time() - last_report > 0.5:  # per-image progress, at most twice a second
                    last_report = time.time()
                    progress({**stats, "done": s + len(results), "todo": len(todo), "elapsed": time.time() - t_start})
            t1 = time.time()
            ok = [(p, r) for p, r in zip(chunk, results) if not isinstance(r, Exception)]
            for p, r in zip(chunk, results):
                if isinstance(r, Exception):
                    stats["failed"].append({"path": str(p), "error": f"{type(r).__name__}: {r}"})
            vecs = embedder.images([r[1] for _, r in ok]) if ok and embedder else [None] * len(ok)
            t2 = time.time()
            for (p, (record, _)), v in zip(ok, vecs):
                model_id = embedder.model_id if embedder else None
                record["derived"]["embedding_model"] = model_id
                store.upsert(record, v, model_id)
                stats["ocr_run"] += bool(record["derived"]["ocr"].get("engine"))
            t3 = time.time()
            stats["indexed"] += len(ok)
            for k, dt in (("extract", t1 - t0), ("embed", t2 - t1), ("store", t3 - t2)):
                stats["seconds"][k] += dt
            if progress:
                progress({**stats, "done": s + len(chunk), "todo": len(todo), "elapsed": time.time() - t_start})
    stats["elapsed"] = time.time() - t_start
    return stats


def list_images(folder: str | Path) -> list[Path]:
    """Every image file under ``folder``, subfolders included (the same set ``ingest_folder`` indexes)."""
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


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
    """Mine vocabulary, ground it visually, propagate tags, cluster, and tune channel weights.

    With the picture-similarity model off (the default, Mirage only) there are no image vectors:
    the vocabulary is still mined from the collection's text, nothing is grounded or propagated,
    and the groups are the objects Mirage named (see _learn_without_vectors)."""
    t0 = time.time()
    ids, V = store.matrix()
    use_vectors = len(ids) > 0
    if use_vectors:
        embedder = embedder or get_embedder()
    else:
        ids = np.array([r[0] for r in store.db.execute("SELECT id FROM assets ORDER BY id")], np.int64)
    n = len(ids)
    # picture-vector groups need a few images to compare; Mirage's object groups work from the first one
    if n < (10 if use_vectors else 1):
        return {"error": "need at least 10 indexed images" if use_vectors else "no images yet"}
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
    if not use_vectors:
        return _learn_without_vectors(store, t0, n, vocab, df, field_df)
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

    # 4. tag propagation for visually grounded terms: neighbours agree AND the model agrees.
    # Concepts a person hid are never propagated.
    # People's corrections take part: a confirmed concept counts as a positive example, and a rejected
    # one is never propagated back onto that image.
    from .entities import concept_feedback
    confirmed, rejected = concept_feedback(store)
    blocked = np.zeros_like(has)
    for term, aids in confirmed.items():
        j = col.get(term)
        for aid in aids:
            if j is not None and aid in pos:
                has[pos[aid], j] = True
    from .entities import hidden_concepts
    for term in hidden_concepts(store):
        j = col.get(term)
        if j is not None:
            blocked[:, j] = True
    for term, aids in rejected.items():
        j = col.get(term)
        for aid in aids:
            if j is not None and aid in pos:
                has[pos[aid], j] = False
                blocked[pos[aid], j] = True
    visual_cols = [j for j in range(len(vocab)) if aucs[j] >= visual_auc]
    tag_rows = []
    w = np.clip(nbr_sim, 0, None)
    for j in visual_cols:
        vote = (w * has[nbr_idx, j]).sum(1) / np.maximum(w.sum(1), 1e-6)
        z = (sims[:, j] - sims[:, j].mean()) / (sims[:, j].std() + 1e-6)
        cand = np.where(~has[:, j] & ~blocked[:, j] & (vote >= 0.5) & (z >= 1.0))[0]
        for i in cand:
            conf = float(vote[i] * (1 / (1 + math.exp(-(z[i] - 1.0)))))
            tag_rows.append((int(ids[i]), vocab[j], round(conf, 4), "propagated"))
    store.set_tags(tag_rows)

    # 5. clusters named by their most distinctive terms
    from sklearn.cluster import MiniBatchKMeans

    n_clusters = int(min(200, max(2, round(math.sqrt(n / 2)))))
    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=0, n_init=3, batch_size=2048).fit(V)
    labels = km.labels_
    cent = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    with store.lock, store.db:
        store.db.execute("DELETE FROM clusters")
        store.db.executemany("INSERT INTO clusters VALUES(?,?,?)",
                             [(int(ids[i]), int(labels[i]), float(V[i] @ cent[labels[i]])) for i in range(n)])
    name_clusters(store)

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
    from .entities import build as build_entities  # entities use the vocabulary and tags learned above
    summary["entities"] = build_entities(store)
    store.set_setting("learn_summary", summary)
    return summary


def _learn_without_vectors(store: Store, t0: float, n: int, vocab: list[str], df: Counter,
                           field_df: dict[str, Counter]) -> dict:
    """learn() for Mirage only: text vocabulary (nothing is visual), no propagated tags, and one group
    per object Mirage named (images it has not labelled, or named nothing in, are in no group)."""
    from .vlm import ensure_schema

    rows = [(t, int(df[t]), math.log(n / df[t]), json.dumps({f: field_df[f][t] for f in field_df if field_df[f][t]}),
             0.5, "text") for t in vocab]
    with store.lock, store.db:
        store.db.execute("DELETE FROM vocab")
        store.db.executemany("INSERT INTO vocab VALUES(?,?,?,?,?,?)", rows)
    store.set_tags([])  # tags spread by picture similarity no longer apply

    ensure_schema(store)
    labelled = store.db.execute("SELECT asset_id, object, coalesce(object_conf, 1.0) FROM vlm_labels "
                                "WHERE object IS NOT NULL AND asset_id IN (SELECT id FROM assets)").fetchall()
    group_of = {o: g for g, o in enumerate(sorted({o for _, o, _ in labelled}))}
    with store.lock, store.db:
        store.db.execute("DELETE FROM clusters")
        store.db.executemany("INSERT INTO clusters VALUES(?,?,?)",
                             [(aid, group_of[o], float(c)) for aid, o, c in labelled])
    name_clusters(store)

    weights = {"keyword": 1.0, "keyword_any": 0.25, "ident": 3.0, "vector": 0.0, "tags": 0.1, "colour": 0.6,
               "vlm": 2.0}
    store.set_setting("weights", weights)
    summary = {"assets": n, "vocab": len(vocab), "visual_terms": 0, "propagated_tags": 0,
               "clusters": len(group_of), "grouped_by": "Mirage object labels", "labelled": len(labelled),
               "weights": weights, "seconds": round(time.time() - t0, 1), "top_visual_terms": []}
    from .entities import build as build_entities
    summary["entities"] = build_entities(store)
    store.set_setting("learn_summary", summary)
    return summary


CLUSTER_NAMES_VERSION = 6


def _compound(term: str, words: set[str]) -> bool:
    """'moviepostersunsortedscans' is 'movie posters unsorted scans' glued together (kept for search,
    useless as a name)."""
    if len(term) < 8:
        return False
    n = len(term)
    best = [0] + [-1] * n  # best[i]: most pieces covering term[:i]
    for i in range(1, n + 1):
        for j in range(max(0, i - 20), i - 2):
            piece = term[j:i]
            if best[j] >= 0 and piece != term and piece in words:
                best[i] = max(best[i], best[j] + 1)
    # three glued words, or two in a long run; 'sunflower' and 'notebook' stay words
    return best[n] >= 3 or (best[n] == 2 and n >= 12)


def name_clusters(store: Store, max_terms: int = 3) -> int:
    """Name each visual group by the words that are much more common inside it than outside: words from
    file names, folders, confidently read text and the vision model's object names (retrieval/vlm.py),
    never filler words ('the'), glued folder names or metadata field values. Groups with no such word
    are called 'Mixed'."""
    from .entities import STOP, hidden_concepts
    from .text import word_tokens

    db = store.db
    members: dict[int, list[int]] = defaultdict(list)
    for aid, c in db.execute("SELECT asset_id, cluster FROM clusters"):
        members[c].append(aid)
    if not members:
        return 0
    vocab = {t: json.loads(f or "{}") for t, f in db.execute("SELECT term, fields FROM vocab")}
    docs: dict[int, set[str]] = {}
    words: set[str] = set()
    folders: dict[int, str] = {}
    for aid, rec in db.execute("SELECT id, record FROM assets"):
        r = json.loads(rec)
        f = r["raw"]["file"]
        ocr = " ".join(w["text"] for w in r["derived"].get("ocr", {}).get("words", []) if w["conf"] >= 70)
        folders[aid] = f.get("folder") or ""
        toks = set(word_tokens(" ".join([Path(f["filename"]).stem, f.get("folder") or "", ocr])))
        words |= {t for t in toks if t.isalpha() and len(t) >= 3}
        docs[aid] = toks
    hidden = hidden_concepts(store)
    # what the vision model saw (e.g. 'cap', 'sari'): the only names a collection of numbered files has
    seen: set[str] = set()
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='tags'").fetchone():
        for aid, term in db.execute("SELECT asset_id, term FROM tags WHERE source = 'vlm' AND conf >= 0.5"):
            if aid in docs and term.isalpha() and len(term) >= 3:
                docs[aid].add(term)
                seen.add(term)
    # camera and scanner prefixes (IMG_4801, DSC0042): the word mostly sits right before a number
    numbered = Counter()
    for (key,) in db.execute("SELECT key FROM entities WHERE type = 'identifier'"):
        m = re.match(r"([a-z]{2,6})\d", key)
        if m:
            numbered[m[1]] += 1
    usable = [t for t, fields in vocab.items()
              if t not in STOP and t not in hidden and any(fields.get(k) for k in ("name", "folder", "ocr"))
              and not _compound(t, words) and numbered[t] < 0.5 * max(fields.get("name", 0), 1)]
    usable += [t for t in seen - set(usable) if t not in STOP and t not in hidden]
    n = len(docs)
    folder_n = Counter(folders.values())
    overall = Counter(t for d in docs.values() for t in d if t in set(usable))
    names = []
    for c, aids in members.items():
        inside = Counter(t for a in aids for t in docs.get(a, ()) if t in overall)
        scored = []
        for t, k in inside.items():
            p_in, p_all = k / len(aids), overall[t] / n
            if p_in >= 0.2 and p_in >= 1.5 * p_all:  # common here, and clearly more common than elsewhere
                scored.append((p_in * math.log(p_in / p_all + 1e-6), t))
        top = [t for _, t in sorted(scored, reverse=True)[:max_terms]]
        if not top and inside:  # a group that is most of the collection: the word most of it shares
            t, k = inside.most_common(1)[0]
            if k / len(aids) >= 0.5:
                top = [t]
        if not top:  # no distinctive word: the folder most of the group sits in, if any
            f, k = Counter(folders.get(a, "") for a in aids).most_common(1)[0]
            if f and k / len(aids) >= 0.4 and k / len(aids) >= 1.2 * folder_n[f] / n:
                top = [f.rstrip("/").rsplit("/", 1)[-1]]
        names.append((c, json.dumps(top), len(aids)))
    with store.lock, db:
        db.execute("DELETE FROM cluster_names")
        db.executemany("INSERT INTO cluster_names VALUES(?,?,?)", names)
    store.set_setting("cluster_names_version", CLUSTER_NAMES_VERSION)
    return len(names)
