# tools/test_genai_call.py
from dotenv import load_dotenv
load_dotenv()
import os
from google import genai

print("GOOGLE_API_KEY present:", bool(os.getenv("GOOGLE_API_KEY")))
client = genai.Client()
resp = client.models.generate_content(model=os.getenv("GENAI_MODEL","gemini-1.5"), contents="Summarize: Hello world. In 1 line.")
print("Resp type:", type(resp))
print(resp)
