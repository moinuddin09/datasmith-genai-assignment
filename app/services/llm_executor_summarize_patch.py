def summarize_text(text: str) -> Dict[str, Any]:
    """
    Strict JSON output required:
    - one_line: single sentence
    - bullets: array of exactly 3 bullets (6-18 words each)
    - five_sentence: exactly 5 sentences
    """
    from app.services.utils import clean_text_for_summarization

    cleaned = clean_text_for_summarization(text)

    prompt = (
        "You are an assistant. Ignore any header lines, contact info, and file artifacts. "
        "Return ONLY valid JSON with keys: one_line, bullets, five_sentence.\n"
        "Constraints:\n"
        " - one_line: a single concise sentence (<= 30 words) summarizing the candidate's profile or document.\n"
        " - bullets: an array of exactly 3 short bullet strings; each bullet must be between 6 and 18 words and capture a distinct key point.\n"
        " - five_sentence: a coherent paragraph consisting of EXACTLY five sentences summarizing the main content.\n\n"
        "Produce JSON ONLY and nothing else. Example:\n"
        '{"one_line":"...","bullets":["...","...","..."],"five_sentence":"Sentence1. Sentence2. Sentence3. Sentence4. Sentence5."}\n\n'
        "Content (cleaned):\n"
        f"{cleaned}\n\n"
        "Respond with strict JSON only."
    )
    gen = _call_genai(prompt)
    if gen:
        logger.info("Raw model output (summarize): " + gen[:1000])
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
