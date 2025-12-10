# app/services/image_ocr.py
import io
import statistics
from typing import Dict, Any, List

from PIL import Image
import pytesseract


def ocr_image_bytes(img_bytes: bytes) -> Dict[str, Any]:
    """
    Accept image bytes, run pytesseract to extract text and compute average confidence.
    Returns: {"text": str, "avg_confidence": float}
    """
    try:
        img = Image.open(io.BytesIO(img_bytes))
    except Exception:
        # If PIL can't open, return empty
        return {"text": "", "avg_confidence": 0.0}

    # Ensure RGB
    if img.mode != "RGB":
        img = img.convert("RGB")

    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    words = data.get("text", [])
    confs = data.get("conf", [])

    extracted_words: List[str] = []
    numeric_confs: List[float] = []
    for w, c in zip(words, confs):
        if w and w.strip():
            extracted_words.append(w)
            try:
                ci = float(c)
                if ci >= 0:
                    numeric_confs.append(ci)
            except Exception:
                pass

    text = " ".join(extracted_words).strip()
    avg_conf = float(statistics.mean(numeric_confs)) if numeric_confs else 0.0
    return {"text": text, "avg_confidence": avg_conf}
