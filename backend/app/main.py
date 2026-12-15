from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load backend/.env before importing services that read their configuration.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from app.api.routes import router
from app.services.context_constructor import context_constructor


@asynccontextmanager
async def lifespan(_: FastAPI):
    context_constructor.connect_graph()
    yield
    context_constructor.close()


app = FastAPI(
    title="LedgerLens API",
    description="Finance PDF chat with semantic search, a knowledge graph, and an explicit finance ontology.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router, prefix="/api")
