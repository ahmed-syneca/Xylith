"""Resolve ambiguous visual labels with LFM2.5-VL-450M."""

from threading import Lock

from PIL import Image


MODEL_NAME = "LiquidAI/LFM2.5-VL-450M"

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


def _load_processor():
    """Build the LFM2-VL processor from the model's files.

    The checkpoint's tokenizer settings name a tokenizer class that only exists
    in transformers 5.x, so AutoProcessor fails on 4.57; the parts are loaded
    directly instead.
    """
    import json

    from huggingface_hub import hf_hub_download
    from transformers import (
        Lfm2VlImageProcessorFast,
        Lfm2VlProcessor,
        PreTrainedTokenizerFast,
    )

    def read(name: str) -> str:
        return open(hf_hub_download(MODEL_NAME, name), encoding="utf-8").read()

    tokenizer_config = json.loads(read("tokenizer_config.json"))
    image_tokens = ("image_token", "image_start_token", "image_end_token", "image_thumbnail")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(MODEL_NAME, "tokenizer.json"),
        bos_token=tokenizer_config["bos_token"],
        eos_token=tokenizer_config["eos_token"],
        pad_token=tokenizer_config["pad_token"],
        extra_special_tokens={key: tokenizer_config[key] for key in image_tokens},
    )
    image_config = json.loads(read("processor_config.json"))["image_processor"]
    image_config.pop("image_processor_type", None)
    # Tiling cuts each photo into up to 10 extra 512px tiles, which makes CPU
    # labeling several times slower; one downscaled view is enough for picking
    # a product type and color.
    image_config["do_image_splitting"] = False
    return Lfm2VlProcessor(
        image_processor=Lfm2VlImageProcessorFast(**image_config),
        tokenizer=tokenizer,
        chat_template=read("chat_template.jinja"),
    )


class LFMVisionLabeler:
    """Lazy-loaded, local image describer. Model files download on first use."""

    def __init__(self):
        self._model = None
        self._processor = None
        self._lock = Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                import torch
                from transformers import AutoModelForImageTextToText

                device = "cuda" if torch.cuda.is_available() else "cpu"
                self._processor = _load_processor()
                # FP32 on CPU: bfloat16 is much slower on laptop CPUs.
                self._model = AutoModelForImageTextToText.from_pretrained(
                    MODEL_NAME,
                    dtype=torch.float32 if device == "cpu" else torch.bfloat16,
                ).to(device).eval()
                # LFM2.5-VL has no projector LayerNorm (projector_use_layernorm
                # is false), but transformers 4.57 always builds one and fills
                # it with untrained weights; make it a pass-through instead.
                if getattr(self._model.config, "projector_use_layernorm", True) is False:
                    self._model.model.multi_modal_projector.layer_norm = torch.nn.Identity()
        return self._model, self._processor

    def _ask(self, image: Image.Image, prompt: str, max_new_tokens: int) -> str:
        import torch

        model, processor = self._load()
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(model.device)
        inputs.pop("token_type_ids", None)  # the tokenizer adds it; the model takes no such input
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return processor.batch_decode(
            output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
        )[0]

    def choose_label(
        self, image: Image.Image, question: str, candidates: tuple[str, ...],
    ) -> str | None:
        prompt = f"{question} Reply with exactly one label from: {', '.join(candidates)}."
        answer = self._ask(image, prompt, max_new_tokens=16)
        label = answer.strip().strip(" .!" + chr(34) + chr(39)).casefold()
        return label if label in candidates else None
