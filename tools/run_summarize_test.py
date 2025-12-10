# tools/run_summarize_test.py

import os, sys
# Add project root to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
load_dotenv()

from app.services.utils import clean_text_for_summarization
from app.services.llm_executor import _call_genai, _extract_json_candidate

# load a sample file (use the same PDF you tested)
with open("sample_text_for_summarize.txt", "r", encoding="utf-8") as f:
    extracted = f.read()

cleaned = clean_text_for_summarization(extracted)
print("===== CLEANED TEXT SENT TO MODEL (first 1000 chars) =====")
print(cleaned[:1000])
print("\n\n===== RAW MODEL RESPONSE =====")
# build the same prompt llm_executor uses: simplified here to check raw output
prompt = (
    "You are an assistant. Ignore any header lines, contact info, and file artifacts. "
    "Return ONLY valid JSON with keys: one_line, bullets, five_sentence.\n"
    "Constraints:\n"
    " - one_line: a single concise sentence (<= 30 words) summarizing the candidate's profile or document.\n"
    " - bullets: an array of exactly 3 short bullet strings; each bullet must be between 6 and 18 words and capture a distinct key point.\n"
    " - five_sentence: a coherent paragraph consisting of EXACTLY five sentences.\n\n"
    "Produce JSON ONLY and nothing else.\n\n"
    f"Content (cleaned):\n{cleaned}\n\nRespond with strict JSON only."
)
resp = _call_genai(prompt)
print(resp)
print("\n\n===== EXTRACTED JSON CANDIDATE (if any) =====")
if resp:
    j = _extract_json_candidate(resp)
    print(j)
else:
    print("No model response (None).")
