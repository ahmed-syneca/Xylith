"""Syneca API. Run from this folder with: python -m uvicorn main:app --reload

One server, three features:
  * Knowledge studio  - workspaces, batch analysis, review, evaluation, export   (routers/, services/)
  * Image search      - lossless indexing + hybrid search for large archives     (retrieval/, /api/retrieval)
  * LedgerLens        - finance-PDF question answering                           (app/, /api/ledgerlens)

LedgerLens is optional: if its dependencies are missing it is skipped and the rest still starts.
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# Settings from backend/.env (see .env.example). Real environment variables take precedence.
load_dotenv(Path(__file__).resolve().with_name(".env"))

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from retrieval.api import router as retrieval_router  # noqa: E402
from routers import assets, images, quality, search, workspaces  # noqa: E402
from services.ingestion import recover_interrupted_image_indexes  # noqa: E402

log = logging.getLogger("xylith")

app = FastAPI(title="Syneca API", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

for feature_router in (
    workspaces.router,
    assets.router,
    search.router,
    quality.router,
    images.router,
    retrieval_router,
):
    app.include_router(feature_router)


# LedgerLens keeps its own Qdrant folder: local Qdrant locks its directory, so it must not share data/qdrant.
os.environ.setdefault("APP_DATA_DIR", os.path.join(os.getenv("XYLITH_DATA_DIR", "data"), "ledgerlens"))
try:
    from app.api.routes import router as ledgerlens_router
    from app.services.context_constructor import context_constructor as ledgerlens
except Exception as exc:  # missing optional packages (neo4j, PyMuPDF, ...) must not stop the image features
    ledgerlens = None
    log.warning("LedgerLens disabled: %s", exc)
else:
    app.include_router(ledgerlens_router, prefix="/api/ledgerlens", tags=["ledgerlens"])


@app.on_event("startup")
def on_startup() -> None:
    recover_interrupted_image_indexes()
    if ledgerlens is not None:
        ledgerlens.connect_graph()  # works offline: reports "graph not connected" when Neo4j is not running


@app.on_event("shutdown")
def on_shutdown() -> None:
    if ledgerlens is not None:
        ledgerlens.close()
