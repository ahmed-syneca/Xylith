from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Any

_OCR_INIT_LOCK = Lock()
_OCR_RUN_LOCK = Lock()


def _ocr_images(images: list[tuple[int, Any]]) -> tuple[dict[int, str], list[dict[str, Any]]]:
    import numpy as np
    from paddleocr import PaddleOCR

    with _OCR_INIT_LOCK:
        if not hasattr(_ocr_images, "engine"):
            # the same two PaddleOCR models as image search (retrieval/lineocr.py), so only one set is kept
            _ocr_images.engine = PaddleOCR(use_doc_orientation_classify=True,
                                           use_doc_unwarping=False,
                                           use_textline_orientation=False,
                                           text_detection_model_name="PP-OCRv6_tiny_det",
                                           text_recognition_model_name="PP-OCRv6_medium_rec",
                                           enable_mkldnn=False)
    texts, regions = {}, []
    for page_number, image in images:
        with _OCR_RUN_LOCK:
            results = _ocr_images.engine.predict(np.asarray(image))
        page_lines = []
        for result in results:
            data = result.json if isinstance(result.json, dict) else json.loads(result.json)
            payload = data.get("res", data)
            lines = payload.get("rec_texts", [])
            page_lines.extend(lines)
            boxes = payload.get("rec_polys", payload.get("dt_polys", []))
            scores = payload.get("rec_scores", [])
            for index, line in enumerate(lines):
                box = boxes[index] if index < len(boxes) else []
                if hasattr(box, "tolist"):
                    box = box.tolist()
                score = float(scores[index]) if index < len(scores) else None
                regions.append({"page": page_number, "text": line, "polygon": box, "confidence": score})
        texts[page_number] = "\n".join(page_lines)
    return texts, regions


def extract_text(file_path: str) -> tuple[str, dict[str, Any]]:
    """Extract selectable PDF text, OCR image/scanned pages, and keep layout hints."""
    path = Path(file_path)
    if path.suffix.lower() == ".pdf":
        import fitz
        from PIL import Image

        pdf = fitz.open(path)
        pages = [page.get_text("text").strip() for page in pdf]
        missing = [i for i, text in enumerate(pages) if not text]
        if not missing:
            pdf.close()
            output = "\n".join(f"[Page {i + 1}]\n{text}" for i, text in enumerate(pages))
            return output, {"extraction_method": "pdf_text_parser", "page_count": len(pages),
                            "text_chars": len(output), "ocr_used": False}
        images = []
        for index in missing:
            pixmap = pdf[index].get_pixmap(alpha=False)
            images.append((index + 1, Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)))
        page_count = len(pages)
        pdf.close()
        ocr_text, layout_regions = _ocr_images(images)
        for page_number, text in ocr_text.items():
            pages[page_number - 1] = text
        output = "\n".join(f"[Page {i + 1}]\n{text}" for i, text in enumerate(pages) if text)
        return output, {"extraction_method": "pdf_text_parser+paddleocr", "page_count": page_count,
                       "text_regions": len(layout_regions), "layout_regions": layout_regions,
                       "text_chars": len(output), "ocr_used": True,
                       "ocr_pages": [page for page, _ in images]}

    from PIL import Image
    with Image.open(path) as image_file:
        image = image_file.convert("RGB")
    text_by_page, layout_regions = _ocr_images([(1, image)])
    text = text_by_page.get(1, "")
    return text, {"extraction_method": "paddleocr", "page_count": 1,
                  "text_regions": len(layout_regions), "layout_regions": layout_regions,
                  "text_chars": len(text), "ocr_used": True}
