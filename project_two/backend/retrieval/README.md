# Domain-agnostic image retrieval (`retrieval/`)

Search any image collection — fashion photos today, engineering drawings tomorrow — with
no LLMs, no GPU and no hardcoded label lists. Each collection teaches the system its own
vocabulary from its file names, folders, metadata and the text inside the images.

## What runs per image (CPU)

| Step | How | Notes |
|---|---|---|
| File facts | SHA-256, size, path, mtime/ctime | original file is never modified; `/verify` re-hashes it |
| Metadata | every EXIF / GPS / IPTC / XMP / PIL field | stored verbatim under `record.raw` |
| Dates | EXIF > XMP > path > file mtime (+ OCR dates kept separately) | every candidate kept with its source |
| Text in image | Tesseract, two passes (full-res layout + half-res sparse) | every word kept with confidence, box, pass |
| Colours | k-means in Lab on the foreground, named from `data/colors.json` | classic CV |
| Near-duplicates | 64-bit DCT perceptual hash | duplicates are grouped in results, never removed |
| Image vector | `ViT-B-32-SigLIP2-256` (open_clip), ~40–90 ms/img on CPU | set `RETRIEVAL_MODEL` / `RETRIEVAL_PRETRAINED` |

## What runs per collection (`learn`)

1. **Vocabulary** – terms that recur across names/folders/metadata/confident OCR words.
2. **Visual grounding** – AUC of the image model separating images that mention a term from
   the rest; terms with AUC ≥ 0.8 are "visual".
3. **Tag propagation** – an image gets a visual term when most of its k-NN neighbours carry it
   *and* the model agrees (fills in badly named files like `IMG_4821.jpg`).
4. **Clusters** – k-means, each named by its most distinctive terms ("more like this", browsing).
5. **Self-tuning** – chance-corrected precision of the image vector on the collection's own
   terms sets how much the vector channel is trusted (high for photos, low for drawings).

## Query time

Rules + editable tables, no LLM: years, ISO dates, months, seasons/quarters and events
(`data/calendar.json`, e.g. `diwali 2025` → 20 Sep–27 Oct 2025) become a date window;
colour words come from `data/colors.json`; anything with a digit is an identifier
(`S-235` = `S235`, tolerant of OCR look-alikes O/0, l/1, S/5, B/8). Channels — keyword
(BM25, stemmed), identifier (exact → look-alike → sub-part → substring), image vector,
learned tags, colour — are fused with weighted reciprocal-rank fusion. Nothing typed is
discarded: date words also search names and text, years also search as identifiers.

## Use

```bash
# CLI (from project_two/backend)
python -m retrieval data/retrieval/fashion.sqlite index /path/to/images
python -m retrieval data/retrieval/fashion.sqlite learn
python -m retrieval data/retrieval/fashion.sqlite search "diwali 2025 red sarees"
```

HTTP (mounted in `main.py`): `POST /api/retrieval/collections/{name}/index {"folder": ...}`,
`POST .../search {"query": ...}`, `GET .../assets/{id}` (full lossless record + tags + cluster),
`GET .../assets/{id}/similar`, `GET .../assets/{id}/verify`, `GET .../assets/{id}/file`,
`GET /api/retrieval/parse?q=...`. Server-side indexing is limited to `RETRIEVAL_ALLOWED_ROOTS`
(defaults to the data directory).

Benchmarks: see `../../benchmarks/`.

## Scale notes

Prototype storage is one SQLite file per collection with vectors held in memory (exact search).
That is fine to ~1M images; for a 20 TB archive (~5–10M images) keep SQLite/Postgres FTS for
text and move vectors to an ANN index (Qdrant/pgvector HNSW with int8 quantisation). The
`Store.matrix()` / `Searcher` vector step is the only part that changes.
