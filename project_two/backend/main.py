"""FastAPI application entry point. Feature routes live in ``routers/``."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from retrieval.api import router as retrieval_router
from routers import assets, images, quality, search, workspaces
from services.ingestion import recover_interrupted_image_indexes


app = FastAPI(title="Xylith Knowledge Base API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def recover_index_jobs() -> None:
    recover_interrupted_image_indexes()

for feature_router in (
    workspaces.router,
    assets.router,
    search.router,
    quality.router,
    images.router,
    retrieval_router,
):
    app.include_router(feature_router)
