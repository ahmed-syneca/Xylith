import logging
import os
from io import BytesIO
from pathlib import Path
from threading import Lock
from uuid import uuid4

from PIL import Image, UnidentifiedImageError
from qdrant_client import QdrantClient, models
from services.vision_labeler import (
    COLOR_LABELS,
    MODEL_NAME as VISION_MODEL_NAME,
    OBJECT_LABELS,
    get_labeler,
)


logger = logging.getLogger(__name__)

OBJECT_CANDIDATES = tuple(label for label in OBJECT_LABELS if label != "other item")
COLOR_CANDIDATES = COLOR_LABELS
# Cosine-score gaps smaller than this are treated as ambiguous.
LABEL_SCORE_MARGIN = 0.01


class ImageSearch:
    def __init__(self):
        data_dir = Path(os.getenv("XYLITH_DATA_DIR", "./data"))
        data_dir.mkdir(parents=True, exist_ok=True)

        self.image_dir = data_dir / "images"
        self.image_dir.mkdir(parents=True, exist_ok=True)

        self.client = QdrantClient(path=str(data_dir / "qdrant"))
        self.collection = os.getenv("IMAGE_COLLECTION", "images")
        # Keep image search pinned to the fashion-tuned model; do not silently
        # fall back to the old generic clip-ViT-B-32 model via an env setting.
        self.model_name = "Marqo/marqo-fashionCLIP"
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._device = None
        self._model_lock = Lock()
        self._label_embeddings = None
        self._label_lock = Lock()
        self.labeler = get_labeler()

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=512,
                    distance=models.Distance.COSINE,
                ),
            )

    @property
    def model_version(self) -> str:
        # Include the labeler so an index made with the previous classifier is
        # considered stale and its metadata gets regenerated.
        return f"{self.model_name}+fashionclip-labels-v2+{VISION_MODEL_NAME}"

    @property
    def model(self):
        # Load the fashion-tuned model only when visual search is first used.
        with self._model_lock:
            if self._model is None:
                import open_clip
                import torch

                model_ref = self.model_name
                if not model_ref.startswith("hf-hub:"):
                    model_ref = f"hf-hub:{model_ref}"
                self._model, _, self._preprocess = open_clip.create_model_and_transforms(model_ref)
                self._tokenizer = open_clip.get_tokenizer(model_ref)
                requested_device = os.getenv("IMAGE_DEVICE", "auto").lower()
                self._device = (
                    "cuda" if requested_device == "auto" and torch.cuda.is_available()
                    else "cpu" if requested_device == "auto"
                    else requested_device
                )
                self._model = self._model.to(self._device).eval()
        return self._model

    def _encode_images(self, images) -> list:
        import torch

        model = self.model
        batch = torch.stack([self._preprocess(image) for image in images]).to(self._device)
        with torch.inference_mode():
            vectors = model.encode_image(batch, normalize=True)
        return vectors.float().cpu().numpy()

    def _encode_texts(self, texts: list[str]) -> list:
        import torch

        model = self.model
        tokens = self._tokenizer(texts).to(self._device)
        with torch.inference_mode():
            vectors = model.encode_text(tokens, normalize=True)
        return vectors.float().cpu().numpy()

    @staticmethod
    def _top_label(scores, candidates: tuple[str, ...]) -> tuple[str, bool]:
        runner_up, best = scores.argsort()[-2:]
        return candidates[best], bool(scores[best] - scores[runner_up] < LABEL_SCORE_MARGIN)

    def _fallback_label(
        self, image: Image.Image, question: str, candidates: tuple[str, ...],
    ) -> str | None:
        try:
            return self.labeler.choose_label(image, question, candidates)
        except Exception:
            logger.warning("%s could not resolve a visual label", self.labeler.name, exc_info=True)
            return None

    def _vlm_labels(self, image: Image.Image, shortlist: tuple[str, ...]) -> tuple[str | None, str | None, list]:
        """Object (chosen from FashionCLIP's shortlist), colour and detected objects from the vision model."""
        try:
            found = self.labeler.look(image, shortlist)
            return found["object"], found["color"], {"objects": found.get("detections", []),
                                                      "relations": found.get("relations", [])}
        except Exception:
            logger.warning("%s could not label the image", self.labeler.name, exc_info=True)
            return None, None, {"objects": [], "relations": []}

    def _label_image(self, image: Image.Image, vector) -> dict:
        with self._label_lock:
            if self._label_embeddings is None:
                prompts = [f"a catalog photo of a {name}" for name in OBJECT_CANDIDATES]
                self._label_embeddings = self._encode_texts(prompts)

        # FashionCLIP's zero-shot guess is the backup; the vision model (Mirage
        # by default, see services/vision_labeler.py) looks at every image and
        # its answer is used whenever it is a valid label. Set VLM_EVERY_IMAGE=0
        # to ask it only about FashionCLIP's close calls.
        every_image = os.getenv("VLM_EVERY_IMAGE", "1") != "0"
        tag = self.labeler.tag
        object_scores = self._label_embeddings @ vector
        clip_object, object_ambiguous = self._top_label(object_scores, OBJECT_CANDIDATES)
        vlm_object = vlm_color = None
        detections = {"objects": [], "relations": []}
        if every_image:
            # The vision model chooses among FashionCLIP's five best guesses: Mirage is
            # unreliable when asked to choose from the whole label list.
            shortlist = tuple(OBJECT_CANDIDATES[j] for j in object_scores.argsort()[::-1][:5])
            vlm_object, vlm_color, detections = self._vlm_labels(image, shortlist)
        if not every_image and object_ambiguous:
            vlm_object = self._fallback_label(
                image, "What is the main product in this image?", OBJECT_CANDIDATES,
            )
        object_name = vlm_object or clip_object
        object_source = f"{tag}_visual_estimate" if vlm_object else "fashionclip_visual_estimate"

        color_prompts = [
            f"a catalog photo of a {color} {object_name}" for color in COLOR_CANDIDATES
        ]
        clip_color, color_ambiguous = self._top_label(
            self._encode_texts(color_prompts) @ vector, COLOR_CANDIDATES,
        )
        if not every_image and color_ambiguous:
            vlm_color = self._fallback_label(
                image,
                f"What is the main visible color of the {object_name}? Ignore the background.",
                COLOR_CANDIDATES,
            )
        color_name = vlm_color or clip_color
        color_source = f"{tag}_visual_estimate" if vlm_color else "fashionclip_visual_estimate"

        return {
            "method": f"{tag}_with_fashionclip_backup" if every_image
                      else f"fashionclip_zero_shot_with_{tag}_fallback",
            "model": self.model_name,
            "vision_model": VISION_MODEL_NAME,
            "object": object_name,
            "object_source": object_source,
            "clip_object": clip_object,
            "color": color_name,
            "color_source": color_source,
            "clip_color": clip_color,
            "description": f"{color_name} {object_name}",
            # Detected objects (boxes [x1, y1, x2, y2] and outlines on a 0-1000 scale of the
            # image) and the relations between them, as positions in that list.
            "detections": detections,
        }

    def index_files(
        self,
        items: list[dict],
        batch_size: int = 16,
        progress_callback=None,
    ) -> dict:
        """Embed and label images, reporting progress and failures per asset."""
        indexed, skipped, errors = 0, 0, []
        batch_size = max(1, min(batch_size, 32))

        def report(event):
            if progress_callback:
                progress_callback(event)

        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            images, valid = [], []
            for item in batch:
                try:
                    with Image.open(item["path"]) as source:
                        image = source.convert("RGB")
                        image.load()
                    images.append(image)
                    valid.append(item)
                except (OSError, ValueError, KeyError) as exc:
                    error = {"asset_id": item.get("id"), "error": str(exc)}
                    skipped += 1
                    errors.append(error)
                    report({"stage": "reading_images", "processed": True,
                            "indexed": False, "error": error, "item": item})

            if not valid:
                continue

            report({"stage": "embedding_images", "processed": False})
            try:
                vectors = self._encode_images(images)
            except Exception as exc:
                for item in valid:
                    error = {"asset_id": item.get("id"), "error": str(exc)}
                    skipped += 1
                    errors.append(error)
                    report({"stage": "embedding_images", "processed": True,
                            "indexed": False, "error": error, "item": item})
                continue

            for item, image, vector in zip(valid, images, vectors):
                report({"stage": "labeling_image", "processed": False, "item": item})
                try:
                    visual_labels = self._label_image(image, vector)
                    record = item.get("record")
                    metadata = record.get("metadata") if isinstance(record, dict) else None
                    if not isinstance(metadata, dict):
                        metadata = item.setdefault("metadata", {})
                    metadata["visual_labels"] = visual_labels
                    metadata["visual_object"] = visual_labels["object"]
                    metadata["visual_color"] = visual_labels["color"]
                    payload = {
                        "image_id": item["id"],
                        "asset_id": item["id"],
                        "workspace_id": item["workspace_id"],
                        "embedding_model": self.model_version,
                        "filename": item.get("filename", ""),
                        "path": str(Path(item["path"]).resolve()),
                        "metadata": metadata,
                        "record": item.get("record") or {},
                    }
                    point = models.PointStruct(
                        id=item["id"], vector=vector.tolist(), payload=payload,
                    )
                    self.client.upsert(
                        collection_name=self.collection, points=[point], wait=True,
                    )
                    indexed += 1
                    report({"stage": "labeling_image", "processed": True,
                            "indexed": True, "item": item})
                except Exception as exc:
                    error = {"asset_id": item.get("id"), "error": str(exc)}
                    skipped += 1
                    errors.append(error)
                    report({"stage": "labeling_image", "processed": True,
                            "indexed": False, "error": error, "item": item})

        return {"indexed": indexed, "skipped": skipped, "errors": errors}

    def count_workspace(self, workspace_id: str) -> int:
        workspace_filter = models.Filter(must=[
            models.FieldCondition(
                key="workspace_id",
                match=models.MatchValue(value=workspace_id),
            ),
            models.FieldCondition(
                key="embedding_model",
                match=models.MatchValue(value=self.model_version),
            ),
        ])
        return self.client.count(
            collection_name=self.collection,
            count_filter=workspace_filter,
            exact=True,
        ).count

    def search_workspace(self, query: str, workspace_id: str, limit: int = 10) -> list[dict]:
        workspace_filter = models.Filter(must=[
            models.FieldCondition(
                key="workspace_id",
                match=models.MatchValue(value=workspace_id),
            ),
            models.FieldCondition(
                key="embedding_model",
                match=models.MatchValue(value=self.model_version),
            ),
        ])
        if self.count_workspace(workspace_id) == 0:
            return []
        vector = self._encode_texts([query])[0].tolist()
        result = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            query_filter=workspace_filter,
            limit=max(1, min(limit, 100)),
            with_payload=True,
        )
        items = []
        for point in result.points:
            payload = point.payload or {}
            items.append({
                **(payload.get("record") or {}),
                **payload,
                "id": payload.get("asset_id"),
                "score": float(point.score),
            })
        return items

    def add_image(
        self,
        filename: str,
        image_bytes: bytes,
        metadata: dict | None = None,
    ) -> dict:
        try:
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
            image.load()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError("Could not read this image.") from exc

        image_id = str(uuid4())
        stored_path = self.image_dir / f"{image_id}.jpg"

        try:
            image.save(stored_path, format="JPEG", quality=92)
            vector = self._encode_images([image])[0]
            visual_labels = self._label_image(image, vector)
            metadata = dict(metadata or {})
            metadata.update({
                "visual_labels": visual_labels,
                "visual_object": visual_labels["object"],
                "visual_color": visual_labels["color"],
            })

            payload = {
                "image_id": image_id,
                "embedding_model": self.model_version,
                "filename": Path(filename).name,
                "path": str(stored_path.resolve()),
                "metadata": metadata,
            }

            self.client.upsert(
                collection_name=self.collection,
                points=[
                    models.PointStruct(
                        id=image_id,
                        vector=vector.tolist(),
                        payload=payload,
                    )
                ],
                wait=True,
            )
        except Exception:
            stored_path.unlink(missing_ok=True)
            raise

        return {
            "image_id": image_id,
            "filename": Path(filename).name,
        }

    def search(self, query: str, limit: int = 10) -> list[dict]:
        vector = self._encode_texts([query])[0].tolist()

        result = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=max(1, min(limit, 100)),
            with_payload=True,
        )

        return [
            {
                **(point.payload or {}),
                "score": float(point.score),
            }
            for point in result.points
        ]

    def close(self) -> None:
        self.client.close()


image_search = ImageSearch()
