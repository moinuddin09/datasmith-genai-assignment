# app/services/pdf_extractor.py
import io
import statistics
from typing import Dict, Any, List

import pdfplumber
import fitz  # PyMuPDF
from PIL import Image
import pytesseract


def _clean_text(text: str) -> str:
    """Minimal cleaning for extracted text."""
    # normalize line endings and remove excessive blank lines
    lines = [ln.rstrip() for ln in text.splitlines()]
    # remove empty runs longer than 1
    cleaned = "\n".join([ln for ln in lines if ln.strip() != ""])
    return cleaned.strip()


def _ocr_image_to_text_and_confidence(pil_image: Image.Image) -> Dict[str, Any]:
    """
    Run pytesseract on a PIL image and return extracted text and average confidence.
    Uses pytesseract.image_to_data which returns confidences per word (as strings).
    """
    # Ensure image is RGB
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    # Use tesseract to get word confidences
    data = pytesseract.image_to_data(pil_image, output_type=pytesseract.Output.DICT)
    words = data.get("text", [])
    confs = data.get("conf", [])

    # Build joined text and compute numeric confidences (ignore '-1' and empty)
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


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> Dict[str, Any]:
    """
    Primary function to extract text from PDF bytes.
    Returns:
      {
        "text": "<cleaned transcript>",
        "pages": n,
        "ocr_used": bool,
        "ocr_confidence": float  # average across pages when OCR used, else 0.0
      }
    Behavior:
      - Try pdfplumber text extraction first (good for text PDFs).
      - If the extracted text is empty or whitespace, fallback to rendering pages with PyMuPDF
        and running pytesseract OCR on each page. We compute an average confidence.
    """
    result = {"text": "", "pages": 0, "ocr_used": False, "ocr_confidence": 0.0}
    # Try text extraction using pdfplumber
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            pages_text = []
            for page in pdf.pages:
                txt = page.extract_text() or ""
                pages_text.append(txt)
            joined = "\n\n".join(pages_text).strip()
            result["pages"] = len(pages_text)
            if joined and joined.strip():
                result["text"] = _clean_text(joined)
                result["ocr_used"] = False
                result["ocr_confidence"] = 0.0
                return result
    except Exception:
        # If pdfplumber fails (corrupt PDF etc), we'll fallback to OCR below
        pass

    # OCR fallback using PyMuPDF to render pages to images and pytesseract for OCR
    ocr_text_pages: List[str] = []
    page_confidences: List[float] = []
    try:
        # load doc with fitz
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        result["pages"] = doc.page_count
        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            # Render at 150 dpi (scaling matrix). Adjust zoom for better OCR if needed.
            zoom = 2  # 2.0 -> approx 150-200 dpi depending on default
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            mode = "RGB"
            img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
            ocr_res = _ocr_image_to_text_and_confidence(img)
            ocr_text_pages.append(ocr_res["text"])
            page_confidences.append(ocr_res["avg_confidence"])
    except Exception:
        # If OCR fails completely, return empty text and mark as OCR used with 0 confidence
        result["text"] = ""
        result["ocr_used"] = True
        result["ocr_confidence"] = 0.0
        return result

    full_text = "\n\n".join([p for p in ocr_text_pages if p and p.strip()])
    result["text"] = _clean_text(full_text)
    result["ocr_used"] = True
    result["ocr_confidence"] = float(statistics.mean(page_confidences)) if page_confidences else 0.0
    return result
