# DataSmith GenAI Assignment

Author: Moinuddin Navalur

## Summary
Agentic FastAPI app that accepts Text, Image (JPG/PNG), PDF (text or scanned), and (optionally) Audio.
Implemented features:
- PDF parsing with OCR fallback
- Image OCR
- Intent detection (summary / sentiment / code explanation / action items)
- Summarization (1-line, 3 bullets, 5-sentence)
- Sentiment analysis (label + confidence + one-line justification)
- Code explanation (functionality, bug hints, complexity)
- YouTube transcript fetcher (detects URL)
- FastAPI backend + minimal UI
- Tests for PDF extractor and LLM executor

## Audio note
Audio transcription (Whisper) is included but currently disabled in automated tests on Windows due to an ffmpeg/permission issue. The feature exists in `app/services/audio_stt.py` and will work on systems where ffmpeg is available and temp files are accessible.

## How to run (local)
1. Create venv:
   `python -m venv .venv`
2. Activate:
   `.venv\Scripts\activate`
3. Install:
   `pip install -r requirements.txt`
4. Add env (do NOT commit real keys):
   Create `.env` with:
GOOGLE_API_KEY=REPLACE_ME
GENAI_MODEL=models/gemini-2.5-flash

5. Start server:
`uvicorn app.main:app --reload --port 8000`

## Tests
Run:
`pytest -q tests`

## Notes for reviewers
- LLM usage is limited and documented (see `app/services/llm_executor.py`).
- Orchestration and fallbacks implemented; ambiguous inputs trigger a short follow-up question.

