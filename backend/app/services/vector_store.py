import os
from pathlib import Path
from uuid import uuid4

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


class VectorStore:
    """Persistent local Qdrant index with MiniLM embeddings."""

    def __init__(self):
        data_dir = Path(os.getenv("APP_DATA_DIR", "data"))
        data_dir.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(data_dir / "qdrant"))
        self.collection = os.getenv("QDRANT_COLLECTION", "finance_chunks")
        self.model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self._model = None
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
            )

    @property
    def model(self):
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def add_chunks(self, chunks: list[dict]) -> None:
        vectors = self.model.encode([item["text"] for item in chunks], normalize_embeddings=True)
        points = [
            models.PointStruct(id=str(uuid4()), vector=vector.tolist(), payload=item)
            for item, vector in zip(chunks, vectors)
        ]
        if points:
            self.client.upsert(collection_name=self.collection, points=points, wait=True)

    def search(self, query: str, limit: int = 5) -> list[dict]:
        vector = self.model.encode(query, normalize_embeddings=True).tolist()
        result = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=limit,
            with_payload=True,
        )
        return [{**(point.payload or {}), "score": float(point.score)} for point in result.points]

    def close(self):
        self.client.close()
