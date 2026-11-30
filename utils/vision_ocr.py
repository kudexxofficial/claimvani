"""
ClaimVani — Vision OCR module
Uses Gemini Flash if GEMINI_API_KEY is set, otherwise uses Groq qwen/qwen3.8-27b Vision (and pypdf for PDFs).
"""
import os
import io
import json
import base64
from dotenv import load_dotenv

load_dotenv()

EXTRACTION_PROMPT = """You are an expert at reading Indian insurance claim rejection letters.
Extract the following fields from this document. Return ONLY valid JSON, no markdown.

{
  "insurer_name": "Full name of the insurance company",
  "claim_reference": "Claim reference or ID number",
  "policy_number": "Policy number",
  "rejection_clause": "The exact rejection reason or clause quoted",
  "rejection_reason_category": "One of: pre-existing disease | proportionate deduction | cashless denial | waiting period | exclusion | other",
  "rejection_date": "Date of rejection in YYYY-MM-DD format if visible",
  "claim_amount": "Claim amount as digits only (no commas or currency symbols)",
  "gro_email": "GRO email if printed on the letter, otherwise null",
  "policy_start_date": "Policy start date in YYYY-MM-DD if visible, otherwise null",
  "is_blurry_or_unreadable": false,
  "key_quotes": ["Any important exact quotes from the rejection reason"]
}

If the image is too blurry or cropped to read the rejection reason, set "is_blurry_or_unreadable" to true.
If a field is not visible or unclear, set it to null. Be precise with numbers and dates."""


def _parse_json_response(raw_text: str) -> dict:
    raw = (raw_text or "").strip()
    if raw.startswith("```"):
        lines = [l for l in raw.split("\n") if not l.strip().startswith("```")]
        raw = "\n".join(lines).strip()
    # Extract first JSON object if extra text wraps it
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        raw = raw[start : end + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {
            "insurer_name": None,
            "claim_reference": None,
            "policy_number": None,
            "rejection_clause": raw[:500],
            "rejection_reason_category": "other",
            "rejection_date": None,
            "claim_amount": None,
            "gro_email": None,
            "policy_start_date": None,
            "is_blurry_or_unreadable": True,
            "key_quotes": [],
            "parse_error": True,
        }


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages).strip()


def extract_from_image(image_bytes: bytes, mime_type: str = "image/jpeg") -> dict:
    """
    Extract structured data from a rejection letter image or PDF.
    Priority: Gemini Vision (if key valid) -> Groq qwen/qwen3.8-27b Vision / pypdf+Groq.
    """
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key and not gemini_key.startswith("your_"):
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=gemini_key)
        for model_name in ("gemini-3.8-flash", "gemini-2.5-flash"):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                                types.Part.from_text(text=EXTRACTION_PROMPT),
                            ],
                        )
                    ],
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        max_output_tokens=2048,
                        response_mime_type="application/json",
                    ),
                )
                return _parse_json_response(response.text)
            except Exception:
                continue

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key and not groq_key.startswith("your_"):
        from groq import Groq
        g_client = Groq(api_key=groq_key)

        if mime_type == "application/pdf":
            pdf_text = _extract_pdf_text(image_bytes)
            if not pdf_text:
                return {
                    "insurer_name": None,
                    "claim_reference": None,
                    "policy_number": None,
                    "rejection_clause": "Scanned PDF without selectable text. Please upload a screenshot/photo (JPEG/PNG) of the rejection letter.",
                    "rejection_reason_category": "other",
                    "is_blurry_or_unreadable": True,
                    "parse_error": True,
                }
            comp = g_client.chat.completions.create(
                model="qwen/qwen3.8-27b",
                messages=[
                    {"role": "user", "content": f"{EXTRACTION_PROMPT}\n\nDOCUMENT TEXT:\n{pdf_text[:8000]}"}
                ],
                temperature=0.1,
                max_tokens=1500,
            )
            return _parse_json_response(comp.choices[0].message.content)

        # Image via Groq Qwen3.8-27B Vision
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        data_url = f"data:{mime_type};base64,{b64}"
        comp = g_client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": EXTRACTION_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            temperature=0.1,
            max_tokens=1500,
        )
        return _parse_json_response(comp.choices[0].message.content)

    raise RuntimeError("API key not set: Add GROQ_API_KEY (or GEMINI_API_KEY) to use live letter OCR, or try a Demo Case on the home screen.")


def get_mime_type(filename: str) -> str:
    """Get MIME type from filename."""
    ext = os.path.splitext(filename)[1].lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".pdf": "application/pdf",
        ".webp": "image/webp",
    }
    return mime_map.get(ext, "image/jpeg")
