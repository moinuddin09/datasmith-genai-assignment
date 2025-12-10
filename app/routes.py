# app/routes.py
import io
import mimetypes
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from app.services.pdf_extractor import extract_text_from_pdf_bytes
from app.services.image_ocr import ocr_image_bytes

router = APIRouter()


def _detect_intent_from_text(text: str) -> str:
    """
    Very lightweight intent detector:
    returns one of: 'summary', 'sentiment', 'explain_code', 'action_items', 'general', or ''
    """
    if not text or not text.strip():
        return ""
    t = text.lower()
    if "summar" in t:
        return "summary"
    if "sentiment" in t or "tone" in t:
        return "sentiment"
    if "explain" in t or "what does this code" in t or "explain this code" in t:
        return "explain_code"
    if "action item" in t or "action items" in t or "what are the action items" in t:
        return "action_items"
    # fallback - we cannot be sure from text alone
    return "general"


@router.post("/process")
async def process(file: UploadFile | None = File(None), text_input: str = Form(None)):
    """
    Main processing endpoint.
    - If file present: extract/transcribe depending on file type.
    - If only text_input: use that as extracted text.
    - Minimal intent detection; if ambiguous, ask a short follow-up question.
    """
    extracted_text = ""
    metadata = {"source": None, "pages": 0, "ocr_used": False, "ocr_confidence": 0.0}

    if file:
        contents = await file.read()
        filename = file.filename or "uploaded"
        # Determine by filename/mimetype
        mime, _ = mimetypes.guess_type(filename)
        ext = (filename.split(".")[-1] if "." in filename else "").lower()
        # Handle PDFs
        if ext == "pdf" or mime == "application/pdf":
            pdf_res = extract_text_from_pdf_bytes(contents)
            extracted_text = pdf_res.get("text", "")
            metadata.update({"source": "pdf", "pages": pdf_res.get("pages", 0),
                             "ocr_used": pdf_res.get("ocr_used", False),
                             "ocr_confidence": pdf_res.get("ocr_confidence", 0.0)})
        # Handle images (jpg/jpeg/png)
        elif ext in ("jpg", "jpeg", "png") or (mime and mime.startswith("image/")):
            ocr_res = ocr_image_bytes(contents)
            extracted_text = ocr_res.get("text", "")
            metadata.update({"source": "image", "ocr_used": True,
                             "ocr_confidence": ocr_res.get("avg_confidence", 0.0)})
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type. Only PDF and JPG/PNG supported for now.")
    elif text_input:
        extracted_text = text_input
        metadata.update({"source": "text", "ocr_used": False, "ocr_confidence": 0.0})
    else:
        raise HTTPException(status_code=400, detail="No input provided. Please send a file or paste text.")

    # Intent detection
    intent = _detect_intent_from_text(extracted_text)
    if intent == "" or intent == "general":
        # Follow-up question rule: must ask short clarification
        follow_up = "Could you clarify whether you want a summary, sentiment analysis, or code explanation?"
        return JSONResponse(
            status_code=200,
            content={
                "extracted_text": extracted_text,
                "metadata": metadata,
                "next_action": "clarify",
                "follow_up_question": follow_up
            },
        )

    # If we have a clear intent, respond with a minimal acknowledgment (executor to be added later)
    # For now, we return extracted_text + detected intent. Downstream steps (summarize, sentiment, etc.)
    # will be executed in later steps when we add LLM/processing functions.
    return JSONResponse(
        status_code=200,
        content={
            "extracted_text": extracted_text,
            "metadata": metadata,
            "next_action": "proceed",
            "intent": intent,
            "final_result": None
        },
    )
