"""Resolve ambiguous visual labels with SmolVLM2."""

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
    "dog", "cat", "person", "car", "bicycle", "sports equipment", "other item","zebra","cat",    # Farm animals and pets
    "horse", "donkey", "cow", "buffalo", "goat", "sheep", "pig",
    "rabbit", "hamster", "guinea pig", "chicken", "duck", "goose", "turkey",

    # Wild mammals
    "zebra", "lion", "tiger", "leopard", "cheetah", "elephant",
    "giraffe", "rhinoceros", "hippopotamus", "deer", "moose",
    "camel", "bear", "panda", "wolf", "fox", "hyena",
    "monkey", "gorilla", "chimpanzee", "orangutan", "kangaroo",
    "koala", "sloth", "squirrel", "raccoon", "otter", "bat","mouse"

    # Birds
    "eagle", "hawk", "owl", "parrot", "pigeon", "crow", "peacock",
    "flamingo", "penguin", "ostrich", "swan", "sparrow", "hummingbird",

    # Reptiles and amphibians
    "snake", "lizard", "gecko", "chameleon", "iguana",
    "crocodile", "alligator", "turtle", "tortoise", "frog", "salamander",

    # Aquatic animals
    "fish", "shark", "stingray", "seahorse", "dolphin", "whale",
    "seal", "walrus", "octopus", "squid", "jellyfish",
    "starfish", "crab", "lobster", "shrimp",

    # Insects and other small animals
    "butterfly", "moth", "bee", "ant", "beetle", "ladybug",
    "dragonfly", "grasshopper", "spider", "scorpion", "snail", "worm",
)
COLOR_LABELS = (
    "black", "white", "gray", "brown", "beige", "red", "orange", "yellow",
    "green", "blue", "purple", "pink", "multicolored",
)


class SmolVLM2Labeler:
    """Lazy-loaded, local image describer. Model files download on first use."""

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

    def choose_label(
        self, image: Image.Image, question: str, candidates: tuple[str, ...],
    ) -> str | None:
        prompt = f"{question} Reply with exactly one label from: {', '.join(candidates)}."
        messages = [{"role": "user", "content": [
            {"type": "image", "url": image},
            {"type": "text", "text": prompt},
        ]}]
        result = self._get_pipeline()(
            text=messages, max_new_tokens=16, do_sample=False,
            return_full_text=False,
        )
        label = self._assistant_text(result).strip().strip(" .!" + chr(34) + chr(39)).casefold()
        return label if label in candidates else None
