from pathlib import Path
from threading import Lock
from typing import Any
import json

import chromadb
from sentence_transformers import SentenceTransformer


class VectorStore:
    def __init__(self, path: str | Path):
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(name="media_collection", metadata={"hnsw:space": "cosine"})
        self._model = None
        self._model_lock = Lock()

    @property
    def model(self):
        with self._model_lock:
            if self._model is None:
                self._model = SentenceTransformer("all-MiniLM-L6-v2")
        return self._model

    def status(self):
        return {"database": "ChromaDB", "collection": self.collection.name, "count": self.collection.count()}

    def upsert_many(self, items: list[dict[str, Any]], batch_size: int = 32):
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            vectors = self.model.encode([item["text"] for item in batch], batch_size=batch_size, show_progress_bar=False).tolist()
            self.collection.upsert(ids=[x["id"] for x in batch], documents=[x["text"] for x in batch],
                                   embeddings=vectors, metadatas=[
                                       {"workspace_id": x["metadata"]["workspace_id"],
                                        "filename": x["metadata"]["filename"],
                                        "record_json": json.dumps(x["metadata"], ensure_ascii=False)}
                                       for x in batch
                                   ])

    def search(self, query: str, workspace_id: str, limit: int = 10):
        result = self.collection.query(query_embeddings=[self.model.encode(query).tolist()], n_results=limit,
                                       where={"workspace_id": workspace_id}, include=["documents", "metadatas", "distances"])
        items = []
        for i, asset_id in enumerate(result["ids"][0]):
            stored = result["metadatas"][0][i]
            try:
                record = json.loads(stored.get("record_json", "{}"))
            except (TypeError, json.JSONDecodeError):
                record = {}
            items.append({**record, "id": asset_id, "text": result["documents"][0][i],
                          "score": 1 - result["distances"][0][i]})
        return items

    def delete_workspace(self, workspace_id: str):
        self.collection.delete(where={"workspace_id": workspace_id})
