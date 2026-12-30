"""Syneca API: image search and document reading (retrieval/, /api/retrieval).

Run from this folder with: python -m uvicorn main:app --reload
"""

from pathlib import Path

from dotenv import load_dotenv

# Settings from backend/.env (see .env.example). Real environment variables take precedence.
load_dotenv(Path(__file__).resolve().with_name(".env"))

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from retrieval.api import router as retrieval_router  # noqa: E402

app = FastAPI(title="Syneca API", version="0.4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(retrieval_router)
