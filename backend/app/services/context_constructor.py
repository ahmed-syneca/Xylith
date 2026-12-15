import json
import os
import re
from pathlib import Path
from uuid import uuid4

import fitz
import httpx

from app.services.graph_store import GraphStore
from app.services.ontology import ONTOLOGY, RELATIONSHIPS
from app.services.vector_store import VectorStore


class ContextConstructor:
    """Build per-question evidence from vector retrieval, graph traversal, and ontology."""

    def __init__(self):
        self.data_dir = Path(os.getenv("APP_DATA_DIR", "data"))
        self.upload_dir = self.data_dir / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.data_dir / "documents.json"
        self.documents = self._load_index()
        self.vector = VectorStore()
        self.graph = GraphStore()

    def _load_index(self):
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def _save_index(self):
        self.index_path.write_text(json.dumps(self.documents, indent=2), encoding="utf-8")

    def connect_graph(self):
        self.graph.connect()

    def close(self):
        self.graph.close()
        self.vector.close()

    def status(self):
        return {
            "vector_database": "local Qdrant",
            "embedding_model": self.vector.model_name,
            "graph_database": "connected" if self.graph.connected else "not connected",
            "graph_detail": self.graph.error,
            "answer_model": "configured" if os.getenv("OPENAI_API_KEY") else "evidence mode (no LLM key)",
            "ontology_types": len(ONTOLOGY),
        }

    def list_documents(self):
        return self.documents

    @staticmethod
    def _chunks(text: str, target_words: int = 180, overlap: int = 35):
        words = re.findall(r"\S+", text)
        if not words:
            return []
        chunks = []
        start = 0
        while start < len(words):
            end = min(start + target_words, len(words))
            part = " ".join(words[start:end]).strip()
            if part:
                chunks.append(part)
            if end == len(words):
                break
            start = end - overlap
        return chunks

    def ingest_pdf(self, filename: str, data: bytes):
        try:
            pdf = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise ValueError("This PDF could not be opened. It may be damaged or encrypted.") from exc
        if pdf.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported. Upload an unlocked copy.")
        document_id = str(uuid4())
        safe_name = Path(filename).name.replace("..", "_")
        stored_path = self.upload_dir / f"{document_id}.pdf"
        stored_path.write_bytes(data)
        chunks = []
        page_count = len(pdf)
        for page_number, page in enumerate(pdf, start=1):
            page_text = page.get_text("text").strip()
            for ordinal, part in enumerate(self._chunks(page_text)):
                chunks.append({
                    "chunk_id": f"{document_id}:{page_number}:{ordinal}",
                    "document_id": document_id,
                    "filename": safe_name,
                    "page": page_number,
                    "text": part,
                })
        pdf.close()
        if not chunks:
            stored_path.unlink(missing_ok=True)
            raise ValueError("No selectable text was found. Scanned PDFs need OCR before upload.")
        try:
            self.vector.add_chunks(chunks)
        except Exception as exc:
            stored_path.unlink(missing_ok=True)
            raise RuntimeError(f"Could not embed/index the PDF: {exc}") from exc
        self.graph.add_document(document_id, safe_name, chunks)
        record = {
            "id": document_id,
            "filename": safe_name,
            "pages": page_count,
            "chunks": len(chunks),
            "graph_indexed": self.graph.connected,
        }
        self.documents.insert(0, record)
        self._save_index()
        return {"document": record, "message": "PDF indexed for semantic search."}

    async def _llm_answer(self, question: str, evidence: list[dict]) -> str | None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        endpoint = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        system = (
            "Answer questions about uploaded financial PDFs using only supplied evidence. "
            "If evidence is insufficient or conflicting, say so. Never invent numbers. "
            "Cite filename and page for factual claims. This is document search, not financial advice."
        )
        payload = {
            "model": os.getenv("CHAT_MODEL", "gpt-4o-mini"),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps({"question": question, "ontology": ONTOLOGY, "evidence": evidence}, ensure_ascii=False)},
            ],
            "temperature": 0.1,
        }
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(endpoint, headers={"Authorization": f"Bearer {api_key}"}, json=payload)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]

    async def answer(self, question: str):
        if not self.documents:
            return {"answer": "Upload a finance PDF first. I can then search its text and cite matching pages.", "sources": [], "graph_matches": [], "mode": "awaiting_documents"}
        vector_hits = self.vector.search(question, limit=6)
        graph_hits = self.graph.search_context(question, limit=6)
        merged = {}
        for hit in vector_hits:
            merged[hit["chunk_id"]] = {**hit, "retrieved_by": ["semantic search"]}
        for hit in graph_hits:
            current = merged.get(hit["chunk_id"])
            if current:
                current["retrieved_by"].append("graph")
                current["entities"] = hit.get("entities", [])
            else:
                merged[hit["chunk_id"]] = {**hit, "score": None, "retrieved_by": ["graph"]}
        evidence = list(merged.values())[:8]
        answer = await self._llm_answer(question, evidence)
        mode = "llm_grounded" if answer else "retrieved_evidence"
        if answer is None:
            answer = (
                "I found these relevant passages. Configure a chat model in backend/.env to get a synthesized answer; "
                "the excerpts below are the evidence retrieved for your question."
                if evidence else "I couldn’t find a matching passage in the uploaded PDFs. Try different wording or upload another document."
            )
        sources = [
            {
                "filename": item.get("filename", "Unknown PDF"), "page": item.get("page"),
                "excerpt": item.get("text", ""), "score": item.get("score"),
                "retrieved_by": item.get("retrieved_by", []), "entities": item.get("entities", []),
            }
            for item in evidence
        ]
        return {
            "answer": answer, "sources": sources,
            "graph_matches": [item for item in graph_hits if item.get("entities")],
            "mode": mode, "ontology": {"types": ONTOLOGY, "relationships": RELATIONSHIPS},
        }


context_constructor = ContextConstructor()
