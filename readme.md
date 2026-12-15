# LedgerLens

LedgerLens is a local-first demo for asking questions about finance PDFs. React/Vite provides the interface; FastAPI extracts text and prepares evidence; Qdrant stores semantic vectors; and Neo4j stores an explicit finance knowledge graph. The context constructor combines passages found by vector similarity with passages connected through graph entities, then returns page citations.

## What the ontology and context constructor do

- `backend/app/services/ontology.py` defines shared concepts such as `Document`, `Page`, `Chunk`, `Organization`, `Account`, `Metric`, and `Policy`, plus their relationships.
- On upload, the backend extracts selectable PDF text, splits it into page-aware passages, embeds each passage with `all-MiniLM-L6-v2`, and saves vectors in Qdrant. When Neo4j is running, it also records document → page → passage → mentioned-entity relationships.
- On a question, the context constructor searches Qdrant for semantically similar passages, asks Neo4j for related passages by entity, merges and deduplicates the evidence, then includes the source filename and page in the response.
- The default answer mode shows retrieved evidence without calling an external LLM. An optional OpenAI-compatible chat model can synthesize an answer from that evidence.

This is a learning/demo ontology with simple finance-term and organization detection. It is not a production accounting ontology, financial advice system, or guaranteed entity resolver.

## Requirements

- Node.js 18+ and npm
- Python 3.10+
- Docker Desktop (to run Neo4j locally)

## Start the graph database

From the repository root:

```powershell
docker compose up -d
```

Neo4j Browser is available at `http://localhost:7474`. Local demo login: `neo4j` / `ledgerlens-local`. Change this password before exposing the database beyond your own machine.

## Start the backend

In a new PowerShell terminal:

```powershell
cd backend
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

If PowerShell blocks activation, use the virtual environment executable directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

The API is at `http://127.0.0.1:8000`; API docs are at `http://127.0.0.1:8000/docs`. First startup downloads the MiniLM embedding model. The model and Qdrant index are kept under `backend/data/`.

## Start the frontend

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal (usually `http://localhost:5173`). The Vite development proxy forwards `/api` requests to FastAPI.

## Use it

1. Upload a finance PDF in the app. It must contain selectable text; scanned image-only PDFs need OCR first.
2. Ask a question. The answer includes passages, page numbers, and whether each result came from semantic search or the graph.
3. For a synthesized answer, add your own compatible model credentials to `backend/.env` (`OPENAI_API_KEY`, and optionally `OPENAI_BASE_URL` and `CHAT_MODEL`) and restart the backend. Retrieved document text will then be sent to that configured provider. Do not use real confidential finance documents with an external provider unless your organization permits it.

Without a running Neo4j container, vector search still works and the app indicates the graph is offline. The local app does not require an API key to index PDFs or show retrieved evidence.

## Main folders

```text
frontend/src/app/                React interface
backend/app/api/                 FastAPI routes
backend/app/services/ontology.py Finance concepts and relationships
backend/app/services/context_constructor.py PDF ingestion and evidence assembly
backend/app/services/vector_store.py Qdrant + MiniLM semantic retrieval
backend/app/services/graph_store.py Neo4j graph storage and retrieval
docker-compose.yml               Local Neo4j service
```

Uploaded PDFs, extracted index metadata, and the local Qdrant database are runtime data in `backend/data/`; they are excluded from Git.
