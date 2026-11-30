"""
ClaimVani — Speech-to-Text module using Groq Whisper Large V3
Includes proper language normalization, segment confidence detection, and Gemini audio fallback.
"""
import os
import tempfile
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

LANG_NAME_TO_CODE = {
    "hindi": "hi", "hi": "hi",
    "english": "en", "en": "en",
    "tamil": "ta", "ta": "ta",
    "telugu": "te", "te": "te",
    "marathi": "mr", "mr": "mr",
    "gujarati": "gu", "gu": "gu",
    "bengali": "bn", "bn": "bn",
    "kannada": "kn", "kn": "kn",
    "malayalam": "ml", "ml": "ml",
    "punjabi": "pa", "pa": "pa",
    "urdu": "hi",
}


def normalize_language_code(lang: str | None) -> str:
    """Convert Whisper full language name (e.g. 'marathi') or code to 2-letter code."""
    if not lang:
        return "hi"
    cleaned = lang.strip().lower()
    return LANG_NAME_TO_CODE.get(cleaned, cleaned[:2] if len(cleaned) >= 2 else "hi")


def transcribe_audio(audio_bytes: bytes, filename: str = "recording.wav") -> dict:
    """
    Transcribe audio bytes using Groq's Whisper Large V3.
    Returns dict with 'text', 'language' (2-letter code), and 'low_confidence_segments'.
    Falls back to Gemini multimodal audio if GROQ_API_KEY is absent.
    """
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key and not groq_key.startswith("your_"):
        client = Groq(api_key=groq_key)
        suffix = os.path.splitext(filename)[1] or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            with open(tmp_path, "rb") as audio_file:
                transcription = client.audio.transcriptions.create(
                    model="whisper-large-v3",
                    file=audio_file,
                    language=None,
                    response_format="verbose_json",
                    prompt=(
                        "Insurance claim rejection appeal India IRDAI GRO pre-existing disease "
                        "policy premium Hinglish Star Health HDFC Ergo ICICI Lombard Bajaj Allianz"
                    ),
                )

            text = transcription.text if hasattr(transcription, "text") else str(transcription)
            raw_lang = getattr(transcription, "language", "hi")
            low_conf = []
            for seg in getattr(transcription, "segments", []) or []:
                avg_lp = seg.get("avg_logprob", 0) if isinstance(seg, dict) else getattr(seg, "avg_logprob", 0)
                no_speech = seg.get("no_speech_prob", 0) if isinstance(seg, dict) else getattr(seg, "no_speech_prob", 0)
                seg_text = (seg.get("text", "") if isinstance(seg, dict) else getattr(seg, "text", "")).strip()
                if seg_text and (avg_lp < -0.7 or no_speech > 0.5):
                    low_conf.append(seg_text)

            return {
                "text": text.strip(),
                "language": normalize_language_code(raw_lang),
                "low_confidence_segments": low_conf,
            }
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    # Fallback: Gemini Multimodal Audio
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key and not gemini_key.startswith("your_"):
        from google import genai
        from google.genai import types

        g_client = genai.Client(api_key=gemini_key)
        ext = os.path.splitext(filename)[1].lower()
        mime_map = {".wav": "audio/wav", ".mp3": "audio/mp3", ".ogg": "audio/ogg", ".m4a": "audio/mp4"}
        mime = mime_map.get(ext, "audio/wav")
        resp = g_client.models.generate_content(
            model="gemini-3.8-flash",
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_bytes(data=audio_bytes, mime_type=mime),
                        types.Part.from_text(
                            text="Transcribe this Indian insurance claim recording verbatim (keep Hinglish/regional mix as spoken). Return ONLY the transcript text."
                        ),
                    ],
                )
            ],
        )
        return {"text": resp.text.strip(), "language": "hi", "low_confidence_segments": []}

    raise RuntimeError("API key not set: Add GROQ_API_KEY (or GEMINI_API_KEY) to use live voice transcription, or try a Demo Case on the home screen.")


def get_language_name(code: str) -> str:
    """Map language code to display name."""
    lang_map = {
        "hi": "Hindi",
        "en": "English",
        "ta": "Tamil",
        "te": "Telugu",
        "mr": "Marathi",
        "gu": "Gujarati",
        "bn": "Bengali",
        "kn": "Kannada",
        "ml": "Malayalam",
        "pa": "Punjabi",
    }
    return lang_map.get(code, "Hindi")
