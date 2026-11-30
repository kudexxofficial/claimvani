"""
ClaimVani — Text-to-Speech module using edge-tts
Generates voice summaries in Indian regional languages.
"""
import asyncio
import os
import tempfile
import edge_tts


# Voice mapping for Indian languages
VOICE_MAP = {
    "hi": "hi-IN-SwaraNeural",      # Hindi Female
    "en": "en-IN-NeerjaNeural",      # English (India) Female
    "ta": "ta-IN-PallaviNeural",     # Tamil Female
    "te": "te-IN-ShrutiNeural",      # Telugu Female
    "mr": "mr-IN-AarohiNeural",      # Marathi Female
    "gu": "gu-IN-DhwaniNeural",      # Gujarati Female
    "bn": "bn-IN-TanishaaNeural",    # Bengali Female
    "kn": "kn-IN-SapnaNeural",       # Kannada Female
    "ml": "ml-IN-SobhanaNeural",     # Malayalam Female
}


async def _generate_speech(text: str, language: str = "hi", output_path: str = None) -> str:
    """Internal async function to generate speech audio."""
    voice = VOICE_MAP.get(language, VOICE_MAP["hi"])

    if output_path is None:
        output_path = tempfile.mktemp(suffix=".mp3")

    communicate = edge_tts.Communicate(text, voice, rate="-5%")
    await communicate.save(output_path)
    return output_path


def generate_speech(text: str, language: str = "hi", output_path: str = None) -> str:
    """
    Generate speech audio from text in the specified Indian language.
    Returns path to the generated MP3 file.
    """
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # If already in an async context (e.g., Streamlit)
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                result = pool.submit(
                    asyncio.run, _generate_speech(text, language, output_path)
                ).result()
            return result
        else:
            return loop.run_until_complete(_generate_speech(text, language, output_path))
    except RuntimeError:
        return asyncio.run(_generate_speech(text, language, output_path))


def generate_voice_summary_audio(text: str, language: str = "hi") -> bytes:
    """
    Generate speech and return audio bytes directly.
    """
    output_path = generate_speech(text, language)
    try:
        with open(output_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(output_path):
            os.unlink(output_path)
