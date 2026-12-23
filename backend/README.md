# Syneca backend

One FastAPI app (`main.py`) serving the knowledge studio, image search (`retrieval/`, see [retrieval/README.md](retrieval/README.md)) and LedgerLens (`app/`). Full setup: [../readme.md](../readme.md).

Run from `backend/` with Python 3.12: create a virtual environment, install `requirements.txt`, then run `uvicorn main:app --reload`. The first vector operation downloads `all-MiniLM-L6-v2`; PaddleOCR downloads its OCR models on the first image/scanned-PDF request. Install ExifTool separately for EXIF metadata; ingestion continues if it is unavailable.

## Workflow and API

- `POST /api/workspaces`, `GET /api/workspaces`: create/list isolated workspaces.
- `POST /api/workspaces/{id}/ingest`: upload multiple PNG/JPEG/WEBP/TIFF/BMP/PDF files. Each file is capped at 30 MB. Extraction is parallel (configurable with `INGEST_WORKERS`, 1–8), persisted in batches of 16, and retries each extraction method up to three times. Poll `/batches/{batch_id}` for progress and errors.
- Extraction combines ExifTool metadata, selectable PDF text parsing, and PaddleOCR for images/scanned PDFs. OCR stores text regions, bounding polygons, and confidence scores as layout metadata.
- ChromaDB stores MiniLM vectors scoped to the workspace. Embedded Kuzu stores workspaces, assets, extracted entities, and `CONTAINS`/`MENTIONS` relationships.
- `GET /assets`, `PATCH /assets/{asset_id}`, `/assets/{asset_id}/file`: inspect/preview, correct extracted metadata, and approve results.
- `POST /search` supports `hybrid`, `vector`, and `graph`. `GET /graph` returns nodes and edges.
- `POST /evaluate` runs metadata, OCR coverage, schema, and pending-review checks. `POST /finalize` blocks finalization until findings are resolved and assets approved.
- `GET /export?format=zip` downloads a portable bundle containing `manifest.json`, its JSON Schema, and original assets. `GET /export?format=json` returns the manifest alone. Schema: `docs/export-schema.json`.

Data is kept under `backend/data/` by default; set `XYLITH_DATA_DIR` to change it. This local prototype has no user authentication, so keep it on your machine or a trusted network. Candidate entities are generated from metadata/OCR text and need human review.

## Backend file map

- `main.py` — creates the FastAPI app and attaches the studio, image-search (`/api/retrieval`) and LedgerLens (`/api/ledgerlens`) route groups.
- `retrieval/` — image search: lossless extraction, then Mirage (Cactus-Compute/mirage, 22 MB) names each image's objects, colours, boxes and relations; search, groups and "More like this" use only those labels plus file names, metadata and printed text. The SigLIP2 picture-similarity model is off unless `RETRIEVAL_SIGLIP=1`.
- `app/` — LedgerLens finance-PDF assistant (its data lives in `data/ledgerlens/`).
- `app_state.py` — shared data folder, database connections, manifest, and workspace path helper.
- `schemas.py` — request-body validation models.
- `routers/workspaces.py` — workspace create/list/delete and health check.
- `routers/assets.py` — upload batches, asset preview/review, and image reindex endpoints.
- `routers/search.py` — hybrid retrieval, visual filters, and graph browsing.
- `routers/quality.py` — evaluation, finalization, and JSON/ZIP export.
- `routers/images.py` — single-image upload, visual search, and image-file serving.
- `services/ingestion.py` — batch extraction and background visual-index workflows.
- `image_search.py` — FashionCLIP embeddings and Qdrant vector indexing/search.
- `services/vision_labeler.py` — LFM2.5-VL-450M model loading, image prompt, and object/color label parsing.
- `exif_services.py` — EXIF and file metadata extraction via ExifTool.
- `ocr_service.py` — OCR and text-layout extraction.
- `graph_db.py` — Kuzu graph storage and relationship queries.
- `vector_db.py` — ChromaDB text-vector storage and retrieval.

Run `uvicorn main:app --reload` from this `backend/` folder, as before.

LFM2.5-VL-450M is lazy-loaded the first time an image is ingested or reindexed. Its model files must be downloaded once; after that it can label images offline. FashionCLIP remains the image/text embedding model for similarity search. Existing images can be relabeled from the Playground with **Index existing images**.

## LedgerLens (finance PDFs)

Served under `/api/ledgerlens`: `GET /health`, `GET /documents`, `POST /documents` (PDF multipart upload), `POST /chat` (`{"question":"..."}`). It is loaded only if its dependencies import; otherwise the server logs a warning and starts without it. Neo4j is optional (`docker compose up -d` from the repository root).
