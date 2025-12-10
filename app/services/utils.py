# app/services/utils.py
import re

def clean_text_for_summarization(text: str, max_leading_chars: int = 1000) -> str:
    """
    Clean resume / PDF extraction artifacts before summarization:
    - Remove common contact lines (emails, phones, LinkedIn/GitHub tokens)
    - Remove all-caps title/header lines at top if they look like name / address blocks
    - Replace bullet markers with simple dashes
    - Collapse excessive blank lines
    - Trim very long leading header blocks (first N chars) that typically contain contact info
    """
    if not text:
        return ""

    t = text

    # normalize line endings
    t = t.replace("\r\n", "\n").replace("\r", "\n")

    # remove emails
    t = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w{2,}\b", "", t)

    # remove phone numbers (various formats)
    t = re.sub(r"(\+?\d{1,3}[-.\s]?)?(\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{3,4}", lambda m: "" if len(re.sub(r'\D','',m.group(0)))>=7 else m.group(0), t)

    # remove common tokens like LinkedIn|GitHub lines
    t = re.sub(r"\b(linkedin|github|portfolio)\b[:\s/-]*\S*", "", t, flags=re.IGNORECASE)

    # Replace PDF bullet markers and weird bullets with hyphens
    t = re.sub(r"[•\u2022\u2023\u25E6\*\u2024]+", "-", t)

    # Remove multiple consecutive blank lines
    t = re.sub(r"\n{3,}", "\n\n", t)

    # Remove header if it's mostly uppercase and within first few lines
    header_candidates = []
    lines = t.splitlines()
    for i, ln in enumerate(lines[:10]):
        stripped = ln.strip()
        # if line is all caps and short, consider it a header/contact line
        if stripped and len(stripped) < 120 and stripped.upper() == stripped:
            header_candidates.append(i)
    if header_candidates:
        # drop consecutive leading uppercase lines
        drop_until = 0
        for idx in header_candidates:
            if idx == drop_until:
                drop_until += 1
        lines = lines[drop_until:]

    t = "\n".join(lines).strip()

    # Remove long lines that are just punctuation or separators
    t = re.sub(r"^[\-\=\_]{3,}$", "", t, flags=re.MULTILINE)

    # Trim extremely long leading block that looks like contact info
    if len(t) > max_leading_chars:
        t = t[:max_leading_chars] + "\n\n" + t[max_leading_chars:]

    # Final cleanup: collapse spaces
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()
