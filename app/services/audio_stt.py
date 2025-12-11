import tempfile
import whisper

# Load Whisper model once
model = whisper.load_model("small")

def transcribe_audio_bytes(audio_bytes: bytes) -> dict:
    """
    Convert audio bytes (MP3/WAV/M4A) into a text transcription.
    """
    with tempfile.NamedTemporaryFile(delete=True, suffix=".wav") as tmp:
        tmp.write(audio_bytes)
        tmp.flush()

        result = model.transcribe(tmp.name)

        return {
            "text": result.get("text", "").strip(),
            "language": result.get("language", "unknown"),
        }
