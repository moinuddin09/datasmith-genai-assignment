# tests/test_llm_executor.py
from app.services.llm_executor import summarize_text, sentiment_analysis, explain_code

def test_summarize_local_fallback():
    text = "This is a test document. It contains multiple sentences. The goal is to test summarization fallback."
    res = summarize_text(text)
    assert isinstance(res, dict)
    assert "one_line" in res and "bullets" in res and "five_sentence" in res

def test_sentiment_local_fallback():
    text = "This was an excellent outcome and improved performance significantly."
    res = sentiment_analysis(text)
    assert isinstance(res, dict)
    assert "label" in res and "confidence" in res and "justification" in res

def test_explain_code_local_fallback():
    code = "def add(a, b):\\n    return a + b"
    res = explain_code(code)
    assert isinstance(res, dict)
    assert "explanation" in res and "bugs" in res and "time_complexity" in res
