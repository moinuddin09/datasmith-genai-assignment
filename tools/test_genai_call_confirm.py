from dotenv import load_dotenv
load_dotenv()
import os

print("MODEL:", os.getenv("GENAI_MODEL"))
print("GOOGLE_API_KEY present:", bool(os.getenv("GOOGLE_API_KEY")))

try:
    from google import genai
    client = genai.Client()
    model = os.getenv("GENAI_MODEL")

    # Try the modern generate_content
    if hasattr(client.models, "generate_content"):
        resp = client.models.generate_content(model=model, contents="Summarize: Hello world in 1 line.")
        print("generate_content response:", resp)
    else:
        # fallback for older SDKs
        resp = client.generate(model=model, prompt="Summarize: Hello world in 1 line.")
        print("generate response:", resp)

except Exception as e:
    print("GenAI call error:", type(e).__name__, e)
