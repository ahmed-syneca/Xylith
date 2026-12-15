# XylithNoir — Project Two

A local-first image/document knowledge base with isolated workspaces, batch extraction, hybrid ChromaDB + Kuzu storage, human review, evaluation, search/graph playground, and a portable ZIP export.

## Run locally

1. In `backend/`, create a Python 3.11 virtual environment, install `requirements.txt`, and run `uvicorn main:app --reload`.
2. In `frontend/`, run `npm install` and `npm run dev`.
3. Open the Vite page, create a workspace, and upload a batch.

See [backend setup/API and file map](backend/README.md) and the [export contract](docs/export-schema.json).

## Offline image labels

Workspace image ingestion uses local Marqo-FashionCLIP embeddings for fashion
search and SmolVLM2-500M to estimate each product's object and dominant color.
The labels are stored as `visual_object`, `visual_color`, and `visual_labels` in
asset metadata. Both models run locally after their files have been downloaded;
the first run needs internet access if those files are not cached. SmolVLM2 is
larger and slower than CLIP, especially on CPU. Use **Index existing images** to
rebuild old vectors and regenerate labels for images already in a workspace.
SmolVLM2's labels are estimates, so check or correct them in Human Review before
approval.
