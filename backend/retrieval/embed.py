"""One small open-vocabulary image-text model, loaded lazily, CPU by default."""

from __future__ import annotations

import os
from threading import Lock

import numpy as np

# Image search runs on Mirage alone (retrieval/vlm.py): this picture-similarity model is off unless
# RETRIEVAL_SIGLIP=1. When off, no image vectors are made or read, and nothing below is loaded.
ENABLED = os.getenv("RETRIEVAL_SIGLIP", "0") == "1"

DEFAULT_MODEL = os.getenv("RETRIEVAL_MODEL", "ViT-B-32-SigLIP2-256")
DEFAULT_PRETRAINED = os.getenv("RETRIEVAL_PRETRAINED", "webli")


class Embedder:
    def __init__(self, name: str = DEFAULT_MODEL, pretrained: str = DEFAULT_PRETRAINED):
        self.name, self.pretrained = name, pretrained
        self._lock = Lock()
        self._model = None

    @property
    def model_id(self) -> str:
        return f"{self.name}/{self.pretrained}"

    def _load(self):
        with self._lock:
            if self._model is None:
                import open_clip
                import torch

                torch.set_num_threads(int(os.getenv("RETRIEVAL_THREADS", str(max(1, (os.cpu_count() or 2) // 2)))))
                model, _, preprocess = open_clip.create_model_and_transforms(self.name, pretrained=self.pretrained)
                self._model, self._pre = model.eval(), preprocess
                self._tok = open_clip.get_tokenizer(self.name)
        return self._model

    def images(self, images) -> np.ndarray:
        import torch

        m = self._load()
        with torch.inference_mode():
            v = m.encode_image(torch.stack([self._pre(i) for i in images]))
        return torch.nn.functional.normalize(v.float(), dim=-1).numpy()

    def texts(self, texts: list[str]) -> np.ndarray:
        import torch

        m = self._load()
        with torch.inference_mode():
            v = m.encode_text(self._tok(texts))
        return torch.nn.functional.normalize(v.float(), dim=-1).numpy()


_shared: dict[str, Embedder] = {}


def get_embedder(name: str = DEFAULT_MODEL, pretrained: str = DEFAULT_PRETRAINED) -> Embedder:
    key = f"{name}/{pretrained}"
    if key not in _shared:
        _shared[key] = Embedder(name, pretrained)
    return _shared[key]
