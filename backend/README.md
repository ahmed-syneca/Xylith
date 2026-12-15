# LedgerLens API

FastAPI service for finance-PDF ingestion and grounded retrieval. See the repository [README](../README.md) for the full local setup, including Neo4j and the React frontend.

Run from this directory after installing `requirements.txt` and copying `.env.example` to `.env`:

```powershell
python -m uvicorn main:app --reload
```

Useful endpoints: `GET /api/health`, `GET /api/documents`, `POST /api/documents` (PDF multipart upload), and `POST /api/chat` (`{"question":"..."}`). Interactive API docs are at `/docs`.
