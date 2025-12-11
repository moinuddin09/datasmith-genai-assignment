from dotenv import load_dotenv
import os, traceback

load_dotenv()
print("ENV KEY present in python:", bool(os.getenv("GOOGLE_API_KEY")))
print("GENAI_MODEL:", os.getenv("GENAI_MODEL"))

try:
    import google.genai as genai
    print("google.genai imported OK")
    try:
        c = genai.Client()
        print("Client created:", type(c))
    except Exception:
        print("Client creation FAILED")
        traceback.print_exc()
except Exception:
    print("Import google.genai FAILED")
    traceback.print_exc()
