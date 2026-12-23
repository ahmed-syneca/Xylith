"""Name the object and colour in an image with a small local vision model.

Mirage (Cactus Compute, 22 MB) is the default. It chooses well from a short list but
poorly from a long one, so look() gives it the five likeliest objects (ranked by the
caller's CLIP-style image model) and takes the colour from Mirage's own description of
the main object. About 4-5 s an image on a free laptop CPU (two Mirage passes).
Set VISION_BACKEND=lfm to use LFM2.5-VL-450M instead (about 9 s an image).
"""

import os
from threading import Lock

from PIL import Image


LFM_MODEL_NAME = "LiquidAI/LFM2.5-VL-450M"
MIRAGE_MODEL_NAME = "Cactus-Compute/mirage"
BACKEND = os.getenv("VISION_BACKEND", "mirage").strip().lower()
if BACKEND not in ("mirage", "lfm"):
    raise ValueError("VISION_BACKEND must be 'mirage' or 'lfm'")
# Part of every stored label's model version, so switching backends marks old labels stale.
MODEL_NAME = MIRAGE_MODEL_NAME if BACKEND == "mirage" else LFM_MODEL_NAME

# Mirage's description lists parts and people as objects too; these never name the product.
PART_WORDS = {
    "logo", "text", "number", "letter", "collar", "zipper", "zip", "button", "buttons", "label", "tag",
    "pocket", "sleeve", "cuff", "strap", "crest", "badge", "emblem", "sole", "lace", "laces", "brim",
    "buckle", "print", "pattern", "stripe", "stripes", "hood", "drawstring", "seam", "hem", "graphic",
}
# What a part alone tells about the whole, when Mirage named only parts (collar -> shirt).
PART_OWNERS = {"collar": "shirt", "sleeve": "shirt", "cuff": "shirt", "sole": "shoe", "lace": "shoe",
               "laces": "shoe", "brim": "hat", "hood": "hoodie"}
PEOPLE_WORDS = {"person", "woman", "man", "girl", "boy", "model", "face", "hand", "hands", "arm", "leg", "legs", "people"}
# Colour words in descriptions, mapped onto COLOR_LABELS (first match in the text wins).
COLOR_WORDS = {
    "black": "black", "white": "white", "gray": "gray", "grey": "gray", "silver": "gray", "charcoal": "gray",
    "brown": "brown", "tan": "brown", "khaki": "beige", "beige": "beige", "cream": "beige", "red": "red",
    "maroon": "red", "burgundy": "red", "orange": "orange", "yellow": "yellow", "gold": "yellow",
    "mustard": "yellow", "green": "green", "olive": "green", "teal": "green", "blue": "blue", "navy": "blue",
    "turquoise": "blue", "purple": "purple", "violet": "purple", "lavender": "purple", "magenta": "pink",
    "pink": "pink", "peach": "pink", "multicolored": "multicolored", "multicolor": "multicolored",
    "patterned": "multicolored", "printed": "multicolored", "colorful": "multicolored",
}


def color_label(text: str | None) -> str | None:
    """The first colour word in a description (e.g. 'purple and white' -> 'purple'), as a COLOR_LABELS value."""
    import re

    for word in re.findall(r"[a-z]+", (text or "").casefold()):
        if word in COLOR_WORDS:
            return COLOR_WORDS[word]
    return None


def general_label(name: str) -> str:
    """Mirage's own name reduced to a general OBJECT_LABELS entry when one ends it ('polo shirt' -> 'shirt',
    'baseball cap' -> 'cap', 'running shoes' -> 'shoe'); otherwise Mirage's name is kept ('sari')."""
    import re

    words = re.findall(r"[a-z]+", name.casefold().replace("t-shirt", "tshirt"))
    labels = {label.replace("t-shirt", "tshirt"): label for label in OBJECT_LABELS}
    labels |= {"jersey": "shirt", "tee": "t-shirt", "sneakers": "sneaker", "trainers": "sneaker"}
    for n in range(len(words), 0, -1):  # longest ending first: 'high heel' before 'heel'
        tail = " ".join(words[-n:])
        for form in (tail, tail[:-1] if tail.endswith("s") and len(tail) > 3 else None):
            if form in labels:
                return labels[form]
    return name.strip().casefold()


def _relations(scene: dict, index_of: dict) -> list[dict]:
    """Mirage's relations between detected objects ('logo attached to cap'), with subject and
    object given as positions in the detections list."""
    out = []
    for rel in scene.get("relations") or []:
        subject, obj = index_of.get(rel.get("subject")), index_of.get(rel.get("object"))
        predicate = str(rel.get("predicate") or "").replace("_", " ").strip()
        if subject is not None and obj is not None and predicate and subject != obj:
            out.append({"subject": subject, "predicate": predicate, "object": obj})
    return out


# Generic questions for label(); the LFM backend asks them one field at a time.
QUESTIONS = {
    "object": "What is the main object in this image?",
    "color": "What is the main visible color of the main object? Ignore the background.",
}

OBJECT_LABELS = (
    "t-shirt", "shirt", "blouse", "dress", "skirt", "pants", "jeans",
    "shorts", "jacket", "coat", "sweater", "hoodie", "suit", "uniform",
    "shoe", "sneaker", "boot", "sandal", "high heel", "slipper",
    "handbag", "backpack", "wallet", "belt", "hat", "cap", "scarf",
    "gloves", "socks", "watch", "sunglasses", "jewelry", "necklace",
    "ring", "earrings", "furniture", "chair", "table", "lamp", "phone",
    "laptop", "book", "toy", "bottle", "cup", "dish", "food", "plant",
    "dog", "cat", "person", "car", "bicycle", "sports equipment", "other item",

    # Farm animals and pets
    "horse", "donkey", "cow", "buffalo", "goat", "sheep", "pig",
    "rabbit", "hamster", "guinea pig", "chicken", "duck", "goose", "turkey",

    # Wild mammals
    "zebra", "lion", "tiger", "leopard", "cheetah", "elephant",
    "giraffe", "rhinoceros", "hippopotamus", "deer", "moose",
    "camel", "bear", "panda", "wolf", "fox", "hyena",
    "monkey", "gorilla", "chimpanzee", "orangutan", "kangaroo",
    "koala", "sloth", "squirrel", "raccoon", "otter", "bat", "mouse",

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
        return open(hf_hub_download(LFM_MODEL_NAME, name), encoding="utf-8").read()

    tokenizer_config = json.loads(read("tokenizer_config.json"))
    image_tokens = ("image_token", "image_start_token", "image_end_token", "image_thumbnail")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(LFM_MODEL_NAME, "tokenizer.json"),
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

    name = "LFM2.5-VL"
    tag = "lfm2.5vl"

    def __init__(self):
        self._model = None
        self._processor = None
        self._lock = Lock()
        # One generation at a time: the Playground and Image search share this model.
        self._run_lock = Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                import torch
                from transformers import AutoModelForImageTextToText

                device = "cuda" if torch.cuda.is_available() else "cpu"
                self._processor = _load_processor()
                # FP32 on CPU: bfloat16 is much slower on laptop CPUs.
                self._model = AutoModelForImageTextToText.from_pretrained(
                    LFM_MODEL_NAME,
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
        with self._run_lock, torch.inference_mode():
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

    def label(self, image: Image.Image, fields: dict) -> dict:
        """{field: (label or None, confidence)}; LFM gives no probabilities, so confidence is 1.0."""
        out = {}
        for field, candidates in fields.items():
            value = self.choose_label(image, QUESTIONS.get(field, f"What is the {field}?"), tuple(candidates))
            out[field] = (value, 1.0 if value else 0.0)
        return out

    def look(self, image: Image.Image, object_candidates: tuple[str, ...]) -> dict:
        """Same result shape as MirageVisionLabeler.look (LFM gives no probabilities or extra names)."""
        obj = self.choose_label(image, QUESTIONS["object"], tuple(object_candidates))
        color = self.choose_label(
            image, f"What is the main visible color of the {obj or 'main object'}? Ignore the background.",
            COLOR_LABELS)
        return {"object": obj, "object_conf": 1.0 if obj else 0.0,
                "color": color, "color_conf": 1.0 if color else 0.0, "names": [], "detections": [],
                "relations": []}


class MirageVisionLabeler:
    """Cactus Compute's Mirage: fills every field of a form from its label list in one pass."""

    name = "Mirage"
    tag = "mirage"

    def __init__(self):
        self._model = None
        self._lock = Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                # The cactus package reports anonymous usage counts unless this is off.
                os.environ.setdefault("CACTUS_TELEMETRY", "0")
                import cactus

                self._model = cactus.Mirage()  # downloads the 22 MB model on first use
        return self._model

    def label(self, image: Image.Image, fields: dict) -> dict:
        """{field: (label or None, probability)} for each field's candidate labels."""
        form = {field: {"enum": list(dict.fromkeys(candidates))} for field, candidates in fields.items()}
        answer = self._load().extract(image.convert("RGB"), form).get("form", {})
        out = {}
        for field, candidates in fields.items():
            item = answer.get(field) or {}
            value = item.get("value")
            probability = float((item.get("probabilities") or {}).get(value, 0.0))
            out[field] = (value, probability) if value in candidates else (None, 0.0)
        return out

    def choose_label(
        self, image: Image.Image, question: str, candidates: tuple[str, ...],
    ) -> str | None:
        return self.label(image, {"value": candidates})["value"][0]

    def _main_object(self, image: Image.Image, scene: dict) -> tuple[str | None, float]:
        """The thing the picture is of, from Mirage's own detections (people and parts left out)."""
        best: dict[str, float] = {}
        from_parts: dict[str, float] = {}
        for item in scene.get("objects") or []:
            name = str(item.get("name") or "").strip().casefold()
            words = set(name.split())
            score = float(item.get("score") or 0.0)
            if not name or words & PEOPLE_WORDS:
                continue
            if words & PART_WORDS:
                # only parts seen (a shirt described by its collar): the part says what it belongs to
                for part, owner in PART_OWNERS.items():
                    if part in words:
                        from_parts[owner] = max(from_parts.get(owner, 0.0), 0.75 * score)
                continue
            label = general_label(name)
            best[label] = max(best.get(label, 0.0), score)
        best = best or from_parts
        if not best:
            return None, 0.0
        ranked = sorted(best, key=lambda n: -best[n])[:5]
        if len(ranked) == 1:
            return ranked[0], best[ranked[0]]
        chosen, probability = self.label(image, {"object": tuple(ranked)})["object"]
        return (chosen, probability) if chosen else (ranked[0], best[ranked[0]])

    def look(self, image: Image.Image, object_candidates: tuple[str, ...] | None = None) -> dict:
        """Object, its colour, and the other things Mirage named.

        With object_candidates (keep it to about five: with a long list Mirage's answers spread out
        and turn to noise; it rated 'spider' above 'shirt' for a red shirt), Mirage chooses among them.
        Without, Mirage alone decides: it names what it detects in its own words ('polo shirt'), each
        name is reduced to its general label ('shirt'), and if it saw several things Mirage is asked
        which one the picture is of."""
        image = image.convert("RGB")
        scene = self._load().describe(image)
        if object_candidates:
            # Photos of worn products show a person; Mirage then answers "person" instead of the product.
            candidates = tuple(c for c in object_candidates if c not in PEOPLE_WORDS) or tuple(object_candidates)
            obj, obj_conf = self.label(image, {"object": candidates})["object"]
        else:
            obj, obj_conf = self._main_object(image, scene)
        things, detections, index_of = [], [], {}
        for item in scene.get("objects") or []:
            name = str(item.get("name") or "").strip().casefold()
            if not name:
                continue
            words = set(name.split())
            description = item.get("description") or {}
            score = float(item.get("score") or 0.0)
            # Every detected object, people and parts included, with its box and outline:
            # [x1, y1, x2, y2] and a flat [x, y, x, y, ...] polygon, both on a 0-1000 scale of the image.
            index_of[item.get("id")] = len(detections)
            detections.append({
                "name": name, "score": round(score, 3), "bbox": item.get("bbox"), "mask": item.get("mask"),
                "color": description.get("color"), "position": item.get("position"),
                "attributes": description,  # all of Mirage's notes on it: clothing, posture, shape, material...
                "kind": "person" if words & PEOPLE_WORDS else "part" if words & PART_WORDS else "object",
            })
            if words & PEOPLE_WORDS:
                continue
            things.append({"name": name, "color": description.get("color"), "score": score,
                           "part": bool(words & PART_WORDS)})
        # Colour of the main thing: the most confident whole object, else the most confident part
        # (a shirt is often described only by its collar and print), never text or logos.
        whole = sorted((t for t in things if not t["part"]), key=lambda t: -t["score"])
        parts = sorted((t for t in things if t["part"] and not set(t["name"].split()) & {"logo", "text", "number",
                        "letter", "crest", "badge", "emblem", "label", "tag", "graphic", "print"}),
                       key=lambda t: -t["score"])
        color, color_conf = None, 0.0
        for thing in whole + parts:
            color = color_label(thing["color"])
            if color:
                color_conf = thing["score"]
                break
        return {"object": obj, "object_conf": obj_conf, "color": color, "color_conf": color_conf,
                "names": [(t["name"], t["score"]) for t in whole], "detections": detections,
                "relations": _relations(scene, index_of),
                # everything else Mirage said, kept whole: words it read, scene, regions, events, reasoning
                "text": [{"text": str(t.get("string") or "").strip(), "bbox": t.get("bbox"),
                          "score": round(float(t.get("score") or 0.0), 3)}
                         for t in scene.get("text") or [] if str(t.get("string") or "").strip()],
                "describe": scene}


_shared = None
_shared_lock = Lock()


def get_labeler():
    """The one vision-model instance for this process (loaded once, on first use)."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = MirageVisionLabeler() if BACKEND == "mirage" else LFMVisionLabeler()
        return _shared
