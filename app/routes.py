# app/routes.py
import io
import mimetypes
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse

from app.services.pdf_extractor import extract_text_from_pdf_bytes
from app.services.audio_stt import transcribe_audio_bytes
from app.services.image_ocr import ocr_image_bytes
from app.services.llm_executor import summarize_text, sentiment_analysis, explain_code

router = APIRouter()


def _detect_intent_from_text(text: str) -> str:
    if not text or not text.strip():
        return ""
    t = text.lower()
    if "summar" in t or "tl;dr" in t:
        return "summary"
    if "sentiment" in t or "tone" in t:
        return "sentiment"
    if "explain" in t or "what does this code" in t or "explain this code" in t:
        return "explain_code"
    if "action item" in t or "action items" in t or "what are the action items" in t:
        return "action_items"
    return "general"


@router.post("/process")
async def process(file: UploadFile | None = File(None), text_input: str = Form(None)):
    extracted_text = ""
    metadata = {"source": None, "pages": 0, "ocr_used": False, "ocr_confidence": 0.0}

    if file:
        contents = await file.read()
        filename = file.filename or "uploaded"
        mime, _ = mimetypes.guess_type(filename)
        ext = (filename.split(".")[-1] if "." in filename else "").lower()

        # PDF handling
        if ext == "pdf" or (mime and mime == "application/pdf"):
            pdf_res = extract_text_from_pdf_bytes(contents)
            extracted_text = pdf_res.get("text", "")
            metadata.update({
                "source": "pdf",
                "pages": pdf_res.get("pages", 0),
                "ocr_used": pdf_res.get("ocr_used", False),
                "ocr_confidence": pdf_res.get("ocr_confidence", 0.0)
            })

        # Image handling (jpg/png)
        elif ext in ("jpg", "jpeg", "png") or (mime and mime.startswith("image/")):
            ocr_res = ocr_image_bytes(contents)
            extracted_text = ocr_res.get("text", "")
            metadata.update({
                "source": "image",
                "ocr_used": True,
                "ocr_confidence": ocr_res.get("avg_confidence", 0.0)
            })

        # Audio handling (mp3/wav/m4a and other audio/* mime types)
        elif ext in ("mp3", "wav", "m4a", "flac", "aac") or (mime and mime.startswith("audio/")):
            stt_res = transcribe_audio_bytes(contents)
            extracted_text = stt_res.get("text", "")
            metadata.update({
                "source": "audio",
                "language": stt_res.get("language", "unknown"),
                "ocr_used": False,
                "ocr_confidence": 0.0
            })

        else:
            raise HTTPException(status_code=400, detail="Unsupported file type. Supported: PDF, JPG/PNG images, and audio files (MP3/WAV/M4A).")

    elif text_input:
        extracted_text = text_input
        metadata.update({"source": "text", "ocr_used": False, "ocr_confidence": 0.0})
    else:
        raise HTTPException(status_code=400, detail="No input provided. Please send a file or paste text.")

    # Intent detection
    intent = _detect_intent_from_text(extracted_text)
    if intent == "" or intent == "general":
        follow_up = "Could you clarify whether you want a summary, sentiment analysis, or code explanation?"
        return JSONResponse(status_code=200, content={
            "extracted_text": extracted_text,
            "metadata": metadata,
            "next_action": "clarify",
            "follow_up_question": follow_up
        })

    # Executor stage
    final_result = None
    if intent == "summary":
        final_result = summarize_text(extracted_text)
    elif intent == "sentiment":
        final_result = sentiment_analysis(extracted_text)
    elif intent == "explain_code":
        final_result = explain_code(extracted_text)
    elif intent == "action_items":
        # find lines that look like action items: contain 'action' or start with dash/bullet
        lines = [ln.strip() for ln in extracted_text.splitlines() if ln.strip()]
        actions = [
            ln for ln in lines
            if "action" in ln.lower() or ln.startswith("-") or ln.startswith("•") or ln.lower().startswith("action:")
        ]
        final_result = {"action_items": actions}
    else:
        final_result = {"message": "Intent recognized but no executor implemented."}

    return JSONResponse(status_code=200, content={
        "extracted_text": extracted_text,
        "metadata": metadata,
        "next_action": "done",
        "intent": intent,
        "final_result": final_result
    })
