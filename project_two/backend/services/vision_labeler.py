"""Use SmolVLM2 to estimate the main object and its dominant color."""

import json
import re
from threading import Lock

from PIL import Image


MODEL_NAME = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

OBJECT_LABELS = (
    "t-shirt", "shirt", "blouse", "dress", "skirt", "pants", "jeans",
    "shorts", "jacket", "coat", "sweater", "hoodie", "suit", "uniform",
    "shoe", "sneaker", "boot", "sandal", "high heel", "slipper",
    "handbag", "backpack", "wallet", "belt", "hat", "cap", "scarf",
    "gloves", "socks", "watch", "sunglasses", "jewelry", "necklace",
    "ring", "earrings", "furniture", "chair", "table", "lamp", "phone",
    "laptop", "book", "toy", "bottle", "cup", "dish", "food", "plant",
    "dog", "cat", "person", "car", "bicycle", "sports equipment", "other item",
)
COLOR_LABELS = (
    "black", "white", "gray", "brown", "beige", "red", "orange", "yellow",
    "green", "blue", "purple", "pink", "multicolored",
)


class SmolVLM2Labeler:
    """Lazy-loaded, local image labeler. Model files download on first use."""

    def __init__(self):
        self._pipeline = None
        self._lock = Lock()

    def _get_pipeline(self):
        with self._lock:
            if self._pipeline is None:
                import torch
                from transformers import pipeline

                device = 0 if torch.cuda.is_available() else -1
                self._pipeline = pipeline(
                    "image-text-to-text",
                    model=MODEL_NAME,
                    device=device,
                    # This checkpoint advertises bfloat16 weights. Force FP32
                    # so preprocessing/generation tensors use one dtype on
                    # Windows CPU and GPU backends.
                    model_kwargs={"torch_dtype": torch.float32},
                )
        return self._pipeline

    @staticmethod
    def _assistant_text(result) -> str:
        generated = result[0].get("generated_text", "") if result else ""
        if isinstance(generated, str):
            return generated
        if isinstance(generated, list):
            for message in reversed(generated):
                if message.get("role") != "assistant":
                    continue
                content = message.get("content", "")
                if isinstance(content, list):
                    return " ".join(
                        part.get("text", "") for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                return str(content)
        return str(generated)

    @staticmethod
    def _normalize_color(value: str) -> str:
        value = re.sub(r"[^a-z -]", " ", value.casefold()).strip()
        aliases = {
            "tan": "brown", "camel": "brown", "chocolate": "brown",
            "cream": "beige", "ivory": "beige", "navy": "blue",
            "maroon": "red", "burgundy": "red", "olive": "green",
            "grey": "gray", "multi-colored": "multicolored",
        }
        for alias, normalized in aliases.items():
            if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", value):
                return normalized
        for label in sorted(COLOR_LABELS, key=len, reverse=True):
            if re.search(rf"(?<![a-z]){re.escape(label)}(?![a-z])", value):
                return label
        return "unknown"

    @staticmethod
    def _normalize_object(value: str) -> str:
        value = re.sub(r"[^a-z0-9 -]", " ", value.casefold()).strip()
        aliases = {
            "shoes": "shoe", "sneakers": "sneaker", "trainers": "sneaker",
            "boots": "boot", "sandals": "sandal", "heels": "high heel",
            "handbags": "handbag", "backpacks": "backpack", "t shirts": "t-shirt",
            "tee shirt": "t-shirt", "sweatshirt": "hoodie", "sweatshirts": "hoodie",
            "trousers": "pants", "slacks": "pants",
        }
        for alias, normalized in aliases.items():
            if value == alias or re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", value):
                value = normalized
                break
        for label in sorted(OBJECT_LABELS, key=len, reverse=True):
            if value == label or value == f"{label}s" or re.search(
                rf"(?<![a-z0-9]){re.escape(label)}s?(?![a-z0-9])", value
            ):
                return label
        return "other item"

    def label(self, image: Image.Image) -> dict:
        """Return normalized visual labels and a short caption for one image."""
        prompt = (
            "Analyze this catalog image. Identify the main purchasable product, "
            "not the person or background. Estimate the dominant visible color "
            "of that product. If worn by a model, describe the clothing item. "
            f"Choose object from [{', '.join(OBJECT_LABELS)}] and color from "
            f"[{', '.join(COLOR_LABELS)}] or unknown. Return only JSON with keys "
            'object, color, description. Example: '
            '{"object":"shoe","color":"brown","description":"brown leather shoe"}.'
        )
        messages = [{"role": "user", "content": [
            {"type": "image", "url": image},
            {"type": "text", "text": prompt},
        ]}]
        result = self._get_pipeline()(
            text=messages, max_new_tokens=80, do_sample=False,
        )
        raw = self._assistant_text(result).strip()
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.IGNORECASE).strip()
        match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
        try:
            parsed = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            parsed = {}

        object_name = self._normalize_object(str(parsed.get("object", "")))
        color_name = self._normalize_color(str(parsed.get("color", "")))
        description = str(parsed.get("description", "")).strip()
        return {
            "method": "smolvlm2_visual_analysis",
            "model": MODEL_NAME,
            "object": object_name,
            "color": color_name,
            "color_source": "smolvlm2_visual_estimate",
            "description": description or f"{color_name} {object_name}",
        }
