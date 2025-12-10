# tools/list_genai_models.py
from dotenv import load_dotenv
load_dotenv()
import os
print("GOOGLE_API_KEY present:", bool(os.getenv("GOOGLE_API_KEY")))
try:
    from google import genai
    client = genai.Client()
    models = client.models.list()
    print("Available models (first 50):")
    for m in models[:50]:
        # print some identifying info for each model
        print(f"- name: {m.get('name') if isinstance(m, dict) else getattr(m, 'name', m)}")
except Exception as e:
    print("Error listing models:", type(e).__name__, e)
