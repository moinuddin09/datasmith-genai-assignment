import sys, os
sys.path.append(os.path.abspath('.'))
from app.services.audio_stt import transcribe_audio_bytes

with open("sample.mp3.wav", "rb") as f:
    b = f.read()

print(transcribe_audio_bytes(b))
