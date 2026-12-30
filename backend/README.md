# Syneca backend

One FastAPI app (`main.py`) serving image search and document reading (`retrieval/`, see [retrieval/README.md](retrieval/README.md)) under `/api/retrieval`. Full setup: [../readme.md](../readme.md).

Run from `backend/` with Python 3.12: create a virtual environment, install `requirements.txt`, then run `uvicorn main:app --reload`.

Data is kept under `backend/data/` by default; set `XYLITH_DATA_DIR` to change it. This local prototype has no user authentication, so keep it on your machine or a trusted network.

## Backend file map

- `main.py`: creates the FastAPI app and attaches the image-search routes (`/api/retrieval`).
- `retrieval/`: image search and documents. Lossless extraction, then Mirage (Cactus-Compute/mirage, 22 MB) names each image's objects, colours, boxes and relations; search, groups and "More like this" use only those labels plus file names, metadata and printed text. The SigLIP2 picture-similarity model is off unless `RETRIEVAL_SIGLIP=1`. The Documents tabs read text with Mirage (and PaddleOCR in the full reader), label fields with rules and GLiNER, and answer questions.
- `services/vision_labeler.py`: loads Mirage and other small image models, and parses their object and colour labels.
