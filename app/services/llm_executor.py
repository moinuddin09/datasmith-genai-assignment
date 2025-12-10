# app/services/llm_executor.py
import os
import json
import logging
import re
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Try to import the official Google Gen AI SDK (python-genai / google-genai)
_GENAI_AVAILABLE = False
_genai_client = None
try:
    from google import genai
    _genai_client = genai.Client()
    _GENAI_AVAILABLE = True
except Exception:
    try:
        import google_genai as _gg
        _genai_client = _gg.Client()
        _GENAI_AVAILABLE = True
    except Exception:
        _GENAI_AVAILABLE = False

MODEL_NAME = os.environ.get("GENAI_MODEL", "models/gemini-2.5-flash")
logger.info(f"LLM_EXECUTOR: GENAI_AVAILABLE={_GENAI_AVAILABLE}, MODEL_NAME={MODEL_NAME}")


def _call_genai(prompt: str, temperature: float = 0.0, max_output_tokens: int = 512) -> Optional[str]:
    """
    Call GenAI if available. Return model text output (string) or None on failure.
    Uses generate_content when available (preferred). Handles SDKs that don't accept 'temperature'
    by retrying the call without that kwarg.
    """
    if not _GENAI_AVAILABLE:
        logger.info("GenAI SDK not available; skipping external call.")
        return None

    try:
        # Prefer generate_content interface
        if hasattr(_genai_client, "models") and hasattr(_genai_client.models, "generate_content"):
            # Try with temperature if supported; otherwise retry without it
            try:
                resp = _genai_client.models.generate_content(
                    model=MODEL_NAME,
                    contents=prompt,
                    temperature=temperature,
                )
            except TypeError:
                logger.info("generate_content() does not accept 'temperature'; retrying without it.")
                resp = _genai_client.models.generate_content(
                    model=MODEL_NAME,
                    contents=prompt,
                )
            # response may have candidates with content.parts list
            try:
                if hasattr(resp, "candidates") and resp.candidates:
                    parts = resp.candidates[0].content.parts
                    text = "".join([p.text for p in parts if hasattr(p, "text")])
                    logger.info("GenAI call succeeded (generate_content).")
                    return text
                if isinstance(resp, dict) and "candidates" in resp and resp["candidates"]:
                    cand = resp["candidates"][0]
                    if isinstance(cand, dict) and "content" in cand:
                        cont = cand["content"]
                        if isinstance(cont, dict) and "parts" in cont:
                            return "".join(cont["parts"])
                    return str(resp)
                return str(resp)
            except Exception:
                return str(resp)
        # fallback: older generate API
        if hasattr(_genai_client, "generate"):
            try:
                resp = _genai_client.generate(model=MODEL_NAME, prompt=prompt, temperature=temperature)
            except TypeError:
                logger.info("generate() does not accept 'temperature'; retrying without it.")
                resp = _genai_client.generate(model=MODEL_NAME, prompt=prompt)
            if hasattr(resp, "text"):
                return resp.text
            return str(resp)
    except Exception as e:
        logger.exception("GenAI call failed")
        return None
    return None


# -----------------------
# Local fallback helpers (deterministic)
# -----------------------
def _naive_sentence_split(text: str) -> List[str]:
    import re
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]
    if not sents:
        sents = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return sents


def local_summarize(text: str) -> Dict[str, Any]:
    sents = _naive_sentence_split(text)
    one_line = sents[0] if sents else text[:200]
    bullets = sents[1:4] if len(sents) > 1 else [one_line] * 3
    bullets = (bullets + [one_line] * 3)[:3]
    five_sent = " ".join(sents[:5]) if sents else one_line
    return {"one_line": one_line, "bullets": bullets, "five_sentence": five_sent}


def local_sentiment(text: str) -> Dict[str, Any]:
    # simple heuristic
    t = text.lower()
    pos = sum(1 for w in ("good","great","excellent","positive","improve","success","benefit") if w in t)
    neg = sum(1 for w in ("bad","poor","fail","problem","bug","error","negative","issue") if w in t)
    if pos > neg:
        label = "positive"
        conf = min(0.95, 0.5 + 0.1 * (pos - neg))
    elif neg > pos:
        label = "negative"
        conf = min(0.95, 0.5 + 0.1 * (neg - pos))
    else:
        label = "neutral"
        conf = 0.6
    return {"label": label, "confidence": round(conf, 2), "justification": f"Counts -> pos={pos}, neg={neg}"}


def local_explain_code(text: str) -> Dict[str, Any]:
    sents = _naive_sentence_split(text)
    preview = "\n".join(sents[:5])
    explanation = f"(Local fallback) Code preview: {preview}\nProvide a Gemini API key for full explanation."
    bugs = []
    if "TODO" in text or "FIXME" in text:
        bugs.append("Found TODO/FIXME markers.")
    complexity = "O(n) (heuristic)"
    return {"explanation": explanation, "bugs": bugs, "time_complexity": complexity}


# -----------------------
# JSON helpers
# -----------------------
def _extract_json_candidate(text: str) -> Optional[Dict[str, Any]]:
    """
    Try extract JSON substring from text and parse. Return dict or None.
    """
    if not text or not text.strip():
        return None
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start:i+1]
                try:
                    return json.loads(candidate)
                except Exception:
                    cleaned = re.sub(r",\s*}", "}", candidate)
                    cleaned = re.sub(r",\s*]", "]", cleaned)
                    try:
                        return json.loads(cleaned)
                    except Exception:
                        return None
    return None


def _validate_summary_json(j: Dict[str, Any]) -> bool:
    if not isinstance(j, dict):
        return False
    if not all(k in j for k in ("one_line", "bullets", "five_sentence")):
        return False
    if not isinstance(j["one_line"], str):
        return False
    if not isinstance(j["bullets"], list) or len(j["bullets"]) != 3:
        return False
    if not isinstance(j["five_sentence"], str):
        return False
    for b in j["bullets"]:
        if not isinstance(b, str):
            return False
        wc = len(b.split())
        if wc < 6 or wc > 18:
            return False
    if len(_naive_sentence_split(j["five_sentence"])) != 5:
        return False
    return True


# -----------------------
# Public Executors (with strict prompting & validation)
# -----------------------
def summarize_text(text: str) -> Dict[str, Any]:
    from app.services.utils import clean_text_for_summarization

    cleaned = clean_text_for_summarization(text)

    prompt = (
        "You are an assistant. Ignore any header lines, contact info, and file artifacts. "
        "Return ONLY valid JSON with keys: one_line, bullets, five_sentence.\n"
        "Constraints:\n"
        " - one_line: a single concise sentence (<= 30 words) summarizing the candidate's profile or document.\n"
        " - bullets: an array of exactly 3 short bullet strings; each bullet must be between 6 and 18 words and capture a distinct key point.\n"
        " - five_sentence: a coherent paragraph consisting of EXACTLY five sentences.\n\n"
        "Produce JSON ONLY and nothing else. Example:\n"
        '{"one_line":"...","bullets":["...","...","..."],"five_sentence":"Sentence1. Sentence2. Sentence3. Sentence4. Sentence5."}\n\n'
        "Content (cleaned):\n"
        f"{cleaned}\n\n"
        "Respond with strict JSON only."
    )
    gen = _call_genai(prompt)
    if gen:
        logger.info("Raw model output (summarize): " + (gen[:1000] if len(gen)>1000 else gen))
        j = _extract_json_candidate(gen)
        if j and _validate_summary_json(j):
            return j
        repair_prompt = (
            "The JSON you returned does not meet constraints. Please REPLY WITH VALID JSON ONLY using the same keys.\n"
            "Constraints (again): bullets=3 items (6-18 words each), five_sentence=exactly 5 sentences.\n"
            "Here is the model output that failed validation:\n"
            f"{gen}\n\nReply with corrected JSON only."
        )
        repair = _call_genai(repair_prompt)
        if repair:
            j2 = _extract_json_candidate(repair)
            if j2 and _validate_summary_json(j2):
                return j2
        logger.warning("GenAI output could not be validated; falling back to local summarizer.")
        return local_summarize(cleaned)
    return local_summarize(cleaned)


def sentiment_analysis(text: str) -> Dict[str, Any]:
    prompt = (
        "Return ONLY valid JSON with keys: label, confidence, justification.\n"
        "label: one of positive, neutral, negative. confidence: float 0-1. justification: one-line.\n\n"
        "Content:\n"
        f"{text}\n\nRespond with JSON only."
    )
    gen = _call_genai(prompt)
    if gen:
        logger.info("Raw model output (sentiment): " + (gen[:500] if len(gen)>500 else gen))
        j = _extract_json_candidate(gen)
        if j and isinstance(j.get("label"), str) and isinstance(j.get("confidence"), (int,float)):
            return {"label": j["label"], "confidence": float(j["confidence"]), "justification": j.get("justification","")}
        return local_sentiment(text)
    return local_sentiment(text)


def explain_code(text: str) -> Dict[str, Any]:
    prompt = (
        "Return ONLY valid JSON with keys: explanation, bugs, time_complexity.\n"
        "explanation: 3-6 sentences. bugs: array of strings (or empty). time_complexity: e.g., O(n).\n\n"
        "Code:\n"
        f"{text}\n\nRespond with JSON only."
    )
    gen = _call_genai(prompt)
    if gen:
        logger.info("Raw model output (explain_code): " + (gen[:1000] if len(gen)>1000 else gen))
        j = _extract_json_candidate(gen)
        if j and "explanation" in j:
            return {"explanation": j.get("explanation",""), "bugs": j.get("bugs",[]), "time_complexity": j.get("time_complexity","")}
        return local_explain_code(text)
    return local_explain_code(text)
