"""
ClaimVani — Reasoning Engine
Merges voice transcript + document OCR, matches IRDAI rules, generates GRO & Ombudsman appeals.
Includes deterministic rule-based offline fallback so demo/rate-limited flows never crash.
"""
import os
import re
import json
from datetime import date
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

with open(os.path.join(DATA_DIR, "irdai_rules.json"), "r", encoding="utf-8") as f:
    IRDAI_RULES = json.load(f)

with open(os.path.join(DATA_DIR, "insurer_gro.json"), "r", encoding="utf-8") as f:
    INSURER_DB = json.load(f)["insurers"]

with open(os.path.join(DATA_DIR, "insurance_vocab.json"), "r", encoding="utf-8") as f:
    VOCAB = json.load(f)


def _has_valid_gemini_key() -> bool:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(key) and not key.startswith("your_")


def _has_valid_groq_key() -> bool:
    key = os.getenv("GROQ_API_KEY", "").strip()
    return bool(key) and not key.startswith("your_")


def _has_any_llm_key() -> bool:
    return _has_valid_gemini_key() or _has_valid_groq_key()


def _llm_generate(contents: str, temperature: float = 0.2, max_tokens: int = 2048, json_mode: bool = False) -> str:
    """Call Gemini Flash (if key set) or Groq LLM (openai/gpt-oss-120b / qwen3.8-27b)."""
    last_err = None

    if _has_valid_gemini_key():
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY", "").strip())
        cfg = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            response_mime_type="application/json" if json_mode else None,
        )
        for model_name in ("gemini-3.8-flash", "gemini-2.5-flash"):
            try:
                resp = client.models.generate_content(model=model_name, contents=contents, config=cfg)
                return (resp.text or "").strip()
            except Exception as e:
                last_err = e

    if _has_valid_groq_key():
        from groq import Groq
        g_client = Groq(api_key=os.getenv("GROQ_API_KEY", "").strip())
        for model_name in ("openai/gpt-oss-120b", "qwen/qwen3.8-27b"):
            try:
                kwargs = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": contents}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                comp = g_client.chat.completions.create(**kwargs)
                text_out = (comp.choices[0].message.content or "").strip()
                if text_out:
                    return text_out
                last_err = RuntimeError(f"Empty response from {model_name}")
            except Exception as e:
                last_err = e

    raise last_err or RuntimeError("No valid LLM API key configured")


def find_insurer(name_spoken: str | None = None, name_from_doc: str | None = None) -> dict | None:
    """Match insurer from spoken name or document name against GRO database."""
    search_terms = [t.lower() for t in (name_from_doc, name_spoken) if t]
    for insurer in INSURER_DB:
        for term in search_terms:
            if any(short in term for short in insurer["short_names"]):
                return insurer
            if insurer["name"].lower() in term or term in insurer["name"].lower():
                return insurer
    return None


def _parse_year(val: str | int | None) -> int | None:
    if not val:
        return None
    m = re.search(r"(19|20)\d{2}", str(val))
    return int(m.group(0)) if m else None


def _offline_analyze_case(transcript_text: str, doc_data: dict) -> dict:
    """Deterministic fallback analyzer when Gemini API key is absent or rate-limited."""
    text_lower = (transcript_text or "").lower()
    doc_clause = (doc_data.get("rejection_clause") or "").lower()
    combined = f"{text_lower} {doc_clause}"

    insurer = find_insurer(transcript_text, doc_data.get("insurer_name"))
    start_year = _parse_year(doc_data.get("policy_start_date")) or _parse_year(transcript_text) or 2021
    policy_years = max(1, date.today().year - start_year)

    # Extract spoken amount if numeric present
    nums = re.findall(r"\b\d{4,7}\b", (transcript_text or "").replace(",", ""))
    voice_amt = nums[0] if nums else None
    doc_amt = str(doc_data.get("claim_amount") or "").replace(",", "").strip() or None
    final_amt = doc_amt or voice_amt or "100000"

    mismatch_flags = []
    if voice_amt and doc_amt and voice_amt != doc_amt:
        mismatch_flags.append(
            f"Letter mein ₹{doc_amt} likha hai, aapne ₹{voice_amt} kaha. Kaunsa sahi hai?"
        )

    # Determine applicable rules
    rule_ids = []
    category = doc_data.get("rejection_reason_category") or "other"
    if any(k in combined for k in ("pre-existing", "ped", "non-disclosure", "diabetes", "hypertension")):
        category = "pre-existing disease"
        if policy_years >= 5:
            rule_ids.append("moratorium_5year")
    elif any(k in combined for k in ("proportionate", "depreciation", "market value")):
        category = "proportionate deduction"
        rule_ids.append("proportionate_deduction")
    elif any(k in combined for k in ("cashless", "tpa", "network hospital")):
        category = "cashless denial"
        rule_ids.append("cashless_denial_network")
    elif "waiting" in combined or "port" in combined:
        category = "waiting period"
        rule_ids.append("waiting_period_miscalculation")

    days_since = None
    rej_date = doc_data.get("rejection_date")
    if rej_date:
        try:
            days_since = (date.today() - date.fromisoformat(str(rej_date)[:10])).days
        except ValueError:
            days_since = None

    prior_gro = None
    if "nahi kiya" in text_lower or "no gro" in text_lower:
        prior_gro = False

    # Fallback defaults in English (localized later if needed)
    gap_qs = []
    if prior_gro is None:
        gap_qs.append("Have you already emailed the insurer's Grievance Redressal Officer (GRO)?")
    if days_since is None:
        gap_qs.append("How many days ago did you receive the rejection letter?")
    if "break" not in text_lower:
        gap_qs.append("Was there ever a break or lapse in your policy renewals?")

    return {
        "insurer_name": insurer["name"] if insurer else (doc_data.get("insurer_name") or "Insurance Company"),
        "policy_number": doc_data.get("policy_number") or "[Policy Number]",
        "claim_reference": doc_data.get("claim_reference") or "[Claim Reference]",
        "claim_amount": final_amt,
        "voice_amount": voice_amt,
        "doc_amount": doc_amt,
        "policy_start_year": start_year,
        "policy_years": policy_years,
        "rejection_reason": doc_data.get("rejection_clause") or category,
        "rejection_reason_category": category,
        "applicable_rule_ids": rule_ids,
        "insurer_is_wrong": len(rule_ids) > 0,
        "confidence": "high" if rule_ids else "medium",
        "mismatch_flags": mismatch_flags,
        "missing_info": [],
        "gap_finder_questions": gap_qs[:3],
        "prior_gro_complaint": prior_gro,
        "days_since_rejection": days_since,
        "offline_fallback": True,
    }


def analyze_case(transcript_text: str, doc_data: dict, language: str = "hi") -> dict:
    """
    Merge voice transcript + document OCR, match IRDAI rules, and enrich with GRO details.
    """
    doc_data = doc_data or {}

    if _has_any_llm_key():
        rules_summary = json.dumps(
            [{"rule_id": r["rule_id"], "rule_name": r["rule_name"],
              "applicable_when": r["applicable_when"]} for r in IRDAI_RULES],
            indent=2,
        )
        analysis_prompt = f"""You are ClaimVani's legal reasoning engine. Analyze this Indian insurance claim rejection case.

VOICE TRANSCRIPT (user's story):
\"\"\"{transcript_text}\"\"\"

DOCUMENT EXTRACTION (from rejection letter photo):
{json.dumps(doc_data, indent=2, default=str)}

AVAILABLE IRDAI RULES:
{rules_summary}

TODAY'S DATE: {date.today().isoformat()}

Return ONLY valid JSON:
{{
  "insurer_name": "Matched insurer full name",
  "policy_number": "From document or voice, or null",
  "claim_reference": "From document, or null",
  "claim_amount": "Final best numeric amount as string without commas",
  "voice_amount": "Numeric amount spoken by user as string, or null",
  "doc_amount": "Numeric amount on document as string, or null",
  "policy_start_year": 2020,
  "policy_years": 6,
  "rejection_reason": "Brief plain-English rejection reason",
  "rejection_reason_category": "pre-existing disease | proportionate deduction | cashless denial | waiting period | exclusion | other",
  "applicable_rule_ids": ["List of matching rule_ids from IRDAI rules"],
  "insurer_is_wrong": true,
  "confidence": "high | medium | low",
  "mismatch_flags": ["Flag in plain English if voice_amount != doc_amount or timeline contradicts, else empty list"],
  "missing_info": ["Key information still needed"],
  "gap_finder_questions": ["1-3 short follow-up questions in English if GRO status / days / break is unknown"],
  "prior_gro_complaint": null,
  "days_since_rejection": null
}}

Be precise. If policy_years >= 5 and rejection is for PED/non-disclosure (not fraud), include "moratorium_5year"."""
        try:
            raw = _llm_generate(analysis_prompt, temperature=0.1, max_tokens=2048, json_mode=True)
            if raw.startswith("```"):
                raw = "\n".join(l for l in raw.split("\n") if not l.strip().startswith("```"))
            analysis = json.loads(raw)
        except Exception:
            analysis = _offline_analyze_case(transcript_text, doc_data)
    else:
        analysis = _offline_analyze_case(transcript_text, doc_data)

    # Enrich with matched insurer GRO info
    insurer = find_insurer(
        analysis.get("insurer_name") or transcript_text,
        doc_data.get("insurer_name"),
    )
    if insurer:
        analysis["gro_email"] = doc_data.get("gro_email") or insurer["gro_email"]
        analysis["gro_address"] = insurer["gro_address"]
        analysis["toll_free"] = insurer["toll_free"]
        analysis["ombudsman_jurisdiction"] = insurer["ombudsman_jurisdiction"]
        analysis["insurer_name"] = insurer["name"]
    else:
        analysis.setdefault("gro_email", doc_data.get("gro_email") or "gro@insurer.com")
        analysis.setdefault("gro_address", "Grievance Redressal Officer")
        analysis.setdefault("ombudsman_jurisdiction", "Nearest Insurance Ombudsman Office")

    # Attach matched IRDAI rules
    matched_rules = []
    for rule_id in analysis.get("applicable_rule_ids") or []:
        for rule in IRDAI_RULES:
            if rule["rule_id"] == rule_id:
                matched_rules.append(rule)
    analysis["matched_rules"] = matched_rules

    return analysis


def _format_rule_arguments(analysis: dict) -> list[str]:
    rule_arguments = []
    for rule in analysis.get("matched_rules") or []:
        template = rule.get("argument_template", "")
        filled = template.format(
            policy_number=analysis.get("policy_number") or "[Policy Number]",
            insurer_name=analysis.get("insurer_name") or "[Insurer Name]",
            policy_start_year=analysis.get("policy_start_year") or "[Year]",
            policy_years=analysis.get("policy_years") or "[X]",
            claim_reference=analysis.get("claim_reference") or "[Claim Reference]",
            claim_amount=analysis.get("claim_amount") or "[Amount]",
            rejection_clause=analysis.get("rejection_reason") or "[Rejection Clause]",
            gro_complaint_date=analysis.get("gro_complaint_date") or "[GRO Complaint Date]",
            current_date=date.today().strftime("%d %B %Y"),
            days_elapsed=analysis.get("days_since_rejection") or "15+",
            ombudsman_office=analysis.get("ombudsman_jurisdiction") or "[Ombudsman Office]",
            deduction_amount=analysis.get("deduction_amount") or "the deducted",
            settled_amount=analysis.get("settled_amount") or "[Settled Amount]",
            hospital_name=analysis.get("hospital_name") or "[Network Hospital Name]",
            previous_insurer=analysis.get("previous_insurer") or "[Previous Insurer]",
            port_date=analysis.get("port_date") or "[Port Date]",
            original_start_year=analysis.get("original_start_year") or "[Year]",
            waiting_years=analysis.get("waiting_years") or "[X]",
        )
        rule_arguments.append(filled)
    return rule_arguments


def generate_appeal_letter(analysis: dict) -> str:
    """Generate the formal English GRO appeal letter (with deterministic fallback)."""
    rule_arguments = _format_rule_arguments(analysis)
    rules_text = (
        "\n\n".join(rule_arguments)
        if rule_arguments
        else (
            f"The rejection of Claim No. {analysis.get('claim_reference') or '[Claim Reference]'} "
            f"citing '{analysis.get('rejection_reason') or '[Rejection Reason]'}' is arbitrary and "
            "contrary to the principles of fair claim settlement under IRDAI guidelines."
        )
    )

    if _has_any_llm_key():
        letter_prompt = f"""Write a formal legal appeal letter from an Indian insurance policyholder to the Grievance Redressal Officer.

CASE DETAILS:
- Insurer: {analysis.get('insurer_name') or '[Insurer]'}
- GRO Address: {analysis.get('gro_address') or '[GRO Address]'}
- GRO Email: {analysis.get('gro_email') or '[GRO Email]'}
- Policy Number: {analysis.get('policy_number') or '[Policy Number]'}
- Claim Reference: {analysis.get('claim_reference') or '[Claim Reference]'}
- Claim Amount: Rs. {analysis.get('claim_amount') or '[Amount]'}
- Rejection Reason: {analysis.get('rejection_reason') or '[Reason]'}
- Policy Active Since: {analysis.get('policy_start_year') or '[Year]'} ({analysis.get('policy_years') or 'X'} years)
- Today's Date: {date.today().strftime('%d %B %Y')}

LEGAL ARGUMENTS TO INCLUDE:
{rules_text}

FORMAT:
- Date at top, then "To, The Grievance Redressal Officer" with insurer name and address
- Clear Subject line with Policy No. and Claim Reference
- Brief factual chronology
- Exact IRDAI regulation citations
- "Relief Sought" requesting full settlement within 15 days, failing which escalation to IRDAI Bima Bharosa & Insurance Ombudsman
- Sign off with [Your Name] and [Your Contact]

Write ONLY the letter text."""
        try:
            return _llm_generate(letter_prompt, temperature=0.25, max_tokens=2500)
        except Exception:
            pass

    # Deterministic fallback letter
    return f"""Date: {date.today().strftime('%d %B %Y')}

To,
The Grievance Redressal Officer (GRO)
{analysis.get('insurer_name') or '[Insurer Name]'}
{analysis.get('gro_address') or ''}
Email: {analysis.get('gro_email') or '[GRO Email]'}

Subject: Formal Grievance & Appeal Against Unfair Rejection of Claim No. {analysis.get('claim_reference') or '[Claim Reference]'} (Policy No. {analysis.get('policy_number') or '[Policy Number]'})

Dear Sir/Madam,

I am writing to formally contest the rejection/short-settlement of Claim No. {analysis.get('claim_reference') or '[Claim Reference]'} under Policy No. {analysis.get('policy_number') or '[Policy Number]'} for Rs. {analysis.get('claim_amount') or '[Amount]'}.

1. Ground of Appeal & IRDAI Regulation:
{rules_text}

2. Relief Sought:
In view of the above facts and binding IRDAI regulations, I respectfully request that you review this claim and approve full settlement of Rs. {analysis.get('claim_amount') or '[Amount]'} at the earliest.

Please treat this as a formal grievance under IRDAI (Protection of Policyholders' Interests) Regulations. As mandated by IRDAI guidelines, kindly provide a written resolution within 15 days of receipt, failing which I shall be constrained to escalate this matter to IRDAI Bima Bharosa and the Jurisdictional Insurance Ombudsman ({analysis.get('ombudsman_jurisdiction') or 'Local Office'}).

Sincerely,

[Your Full Name]
[Your Phone Number]
[Your Email Address]
Enclosures: Rejection Letter Copy, Policy Schedule, Hospital Bills & Discharge Summary
"""


def generate_ombudsman_letter(analysis: dict) -> str:
    """Generate the dedicated Insurance Ombudsman escalation draft (post-15-day GRO window)."""
    rule_arguments = _format_rule_arguments(analysis)
    rules_text = "\n\n".join(rule_arguments) if rule_arguments else f"Violation of fair claim settlement norms regarding '{analysis.get('rejection_reason') or '[Rejection Reason]'}'."

    return f"""Date: {date.today().strftime('%d %B %Y')}

To,
The Insurance Ombudsman
Office of the Insurance Ombudsman, {analysis.get('ombudsman_jurisdiction') or '[Jurisdiction City]'}

Subject: Complaint under Insurance Ombudsman Rules, 2017 — Unresolved Claim No. {analysis.get('claim_reference') or '[Claim Reference]'} against {analysis.get('insurer_name') or '[Insurer Name]'}

Respected Sir/Madam,

I, the undersigned policyholder of Policy No. {analysis.get('policy_number') or '[Policy Number]'} issued by {analysis.get('insurer_name') or '[Insurer Name]'}, submit this complaint after exhausting the 15-day Grievance Redressal Officer (GRO) escalation period without satisfactory resolution.

1. Summary of Dispute:
- Claim Reference: {analysis.get('claim_reference') or '[Claim Reference]'}
- Disputed Amount: Rs. {analysis.get('claim_amount') or '[Amount]'}
- GRO Complaint Sent Date: [Insert Date of GRO Email] (15+ days elapsed)

2. Regulatory Grounds:
{rules_text}

3. Relief Sought:
I humbly request the Hon'ble Ombudsman to direct {analysis.get('insurer_name') or '[Insurer Name]'} to set aside the rejection and settle Rs. {analysis.get('claim_amount') or '[Amount]'} with applicable interest under IRDAI regulations.

Yours faithfully,

[Your Full Name]
[Your Address & Phone Number]
Enclosures: (1) Policy Copy, (2) Claim Rejection Letter, (3) GRO Complaint & Proof of 15-Day Expiry
"""


def generate_voice_summary(analysis: dict, language: str = "hi") -> str:
    """Generate a 20-second spoken summary in the user's language."""
    lang_name = {
        "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "mr": "Marathi",
        "gu": "Gujarati", "en": "English", "bn": "Bengali", "kn": "Kannada",
    }.get(language, "Hindi")

    rule_name = (analysis.get("matched_rules") or [{}])[0].get("rule_name", "IRDAI guidelines")

    if _has_any_llm_key():
        summary_prompt = f"""Write a 20-second spoken summary (50-60 words) in natural spoken {lang_name} (native script), speaking directly TO the policyholder ("आप" / "you") as ClaimVani explaining the appeal letter we just prepared for them.

FACTS (stay strictly accurate):
- Insurer: {analysis.get('insurer_name') or 'insurance company'}
- Addressed To: Grievance Redressal Officer (GRO — शिकायत निवारण अधिकारी)
- Claim Amount Demanded: Rs. {analysis.get('claim_amount') or 'unknown'}
- Why Insurer Was Wrong: Under {rule_name}, the insurer's rejection is INVALID, so our letter challenges the rejection and demands full payment.
- Next Step: If the GRO does not reply within 15 days, they can escalate to the Insurance Ombudsman.

Address the user as "आप" (e.g., "हमने आपके लिए ... का अपील पत्र तैयार कर दिया है"). Do NOT write from first-person "मैं कंपनी को लिख रहा हूँ". Do NOT expand GRO as anything other than Grievance Redressal Officer. Warm, simple, reassuring. Write ONLY the summary text."""
        try:
            out = _llm_generate(summary_prompt, temperature=0.4, max_tokens=1500)
            if out:
                return out
        except Exception:
            pass

    insurer = analysis.get("insurer_name") or "insurance company"
    amt = analysis.get("claim_amount") or ""
    if language == "en":
        return (
            f"We have prepared your formal appeal letter to the Grievance Redressal Officer of {insurer} "
            f"requesting full settlement of Rs. {amt} under {rule_name}. "
            "If they do not reply within 15 days, you can escalate directly to the Insurance Ombudsman."
        )
    return (
        f"Humne {insurer} ke Grievance Officer ko aapka formal appeal letter taiyar kar diya hai. "
        f"Isme {rule_name} ke tahat aapke {amt} rupaye ke poore claim ki maang ki gayi hai. "
        "Agar 15 din mein jawab nahi aata hai, toh aap seedhe Insurance Ombudsman ko complaint bhej sakte hain."
    )


DEFAULT_QUESTIONS_BY_LANG = {
    "en": [
        "Have you already emailed the insurer's Grievance Redressal Officer (GRO)?",
        "How many days ago did you receive the rejection letter?",
        "Was there ever a break or lapse in your policy renewals?",
    ],
    "hi": [
        "क्या आपने कंपनी के Grievance Officer (GRO) को पहले ईमेल भेजा है?",
        "रिजेक्शन लेटर आए कितने दिन हो गए?",
        "क्या पॉलिसी में कभी कोई ब्रेक आया था?",
    ],
    "ta": [
        "நீங்கள் ஏற்கனவே நிறுவனத்தின் Grievance Officer (GRO)-க்கு மின்னஞ்சல் அனுப்பியுள்ளீர்களா?",
        "நிராகரிப்பு கடிதம் வந்து எத்தனை நாட்கள் ஆகின்றன?",
        "உங்கள் பாலிசியில் எப்போதாவது இடைவெளி இருந்ததா?",
    ],
    "te": [
        "మీరు ఇప్పటికే కంపెనీ Grievance Officer (GRO)కు ఇమెయిల్ పంపారా?",
        "రిజెక్షన్ లెటర్ వచ్చి ఎన్ని రోజులైంది?",
        "పాలసీలో ఎప్పుడైనా బ్రేక్ లేదా గ్యాప్ వచ్చిందా?",
    ],
    "mr": [
        "तुम्ही कंपनीच्या Grievance Officer (GRO) ला आधीच ईमेल पाठवला आहे का?",
        "रिजेक्शन लेटर येऊन किती दिवस झाले?",
        "तुमच्या पॉलिसीमध्ये कधी खंड पडला होता का?",
    ],
    "gu": [
        "શું તમે કંપનીના Grievance Officer (GRO) ને પહેલેથી ઈમેલ મોકલ્યો છે?",
        "રિજેક્શન લેટર આવ્યાને કેટલા દિવસ થયા?",
        "શું તમારી પોલિसीમાં ક્યારેય કોઈ બ્રેક આવ્યો હતો?",
    ],
    "bn": [
        "আপনি কি আগে কোম্পানির Grievance Officer (GRO)-কে ইমেল পাঠিয়েছেন?",
        "রিজেকশন লেটার পাওয়ার পর কত দিন হয়েছে?",
        "আপনার পলিসিতে কি কখনো কোনো ব্রেক বা গ্যাপ ছিল?",
    ],
    "kn": [
        "ನೀವು ಈಗಾಗಲೇ ಕಂಪನಿಯ Grievance Officer (GRO) ಗೆ ಇಮೇಲ್ ಕಳುಹಿಸಿದ್ದೀರಾ?",
        "ತಿರಸ್ಕಾರ ಪತ್ರ ಬಂದು ಎಷ್ಟು ದಿನಗಳಾಗಿವೆ?",
        "ನಿಮ್ಮ ಪಾಲಿಸಿಯಲ್ಲಿ ಎಂದಾದರೂ ಬ್ರೇಕ್ ಅಥವಾ ಅಂತರವಿತ್ತೇ?",
    ],
}


def get_localized_questions(questions_en: list[str], language: str = "hi") -> list[str]:
    """Return up to 3 Gap-Finder questions localized to the selected voice language."""
    if language == "en":
        return (questions_en or DEFAULT_QUESTIONS_BY_LANG["en"])[:3]
    if not questions_en:
        return DEFAULT_QUESTIONS_BY_LANG.get(language, DEFAULT_QUESTIONS_BY_LANG["hi"])[:3]

    # If they match standard questions or no LLM key, use verified native translations
    lang_name = {
        "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "mr": "Marathi",
        "gu": "Gujarati", "bn": "Bengali", "kn": "Kannada",
    }.get(language)
    if not lang_name or not _has_any_llm_key():
        return DEFAULT_QUESTIONS_BY_LANG.get(language, questions_en)[:3]

    try:
        prompt = (
            f"Translate these short questions into natural spoken {lang_name} (native script). "
            f"Keep insurance terms like GRO or policy clear. Return ONLY a JSON array of strings.\n\n"
            f"{json.dumps(questions_en[:3])}"
        )
        raw = _llm_generate(prompt, temperature=0.2, max_tokens=800, json_mode=False)
        start, end = raw.find("["), raw.rfind("]")
        if start != -1 and end > start:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, list) and parsed:
                return [str(q) for q in parsed[:3]]
    except Exception:
        pass
    return DEFAULT_QUESTIONS_BY_LANG.get(language, DEFAULT_QUESTIONS_BY_LANG["en"])[:3]


def generate_insurer_mistake_explanation(analysis: dict, language: str = "hi") -> str:
    """Generate the 'Where the Insurer Went Wrong' card in English + selected voice language."""
    matched = analysis.get("matched_rules") or []
    if not matched:
        en_msg = (
            "No automatic IRDAI rule violation matched (or the policy is under the 5-year moratorium period). "
            "We have still prepared a factual GRO appeal requesting a transparent review."
        )
        if language == "en" or not _has_any_llm_key():
            return en_msg
        lang_name = {
            "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "mr": "Marathi",
            "gu": "Gujarati", "bn": "Bengali", "kn": "Kannada",
        }.get(language, "Hindi")
        try:
            return _llm_generate(
                f"Translate this clearly into natural spoken {lang_name} (native script, 2 sentences): {en_msg}",
                temperature=0.2,
                max_tokens=500,
            )
        except Exception:
            return en_msg

    rule = matched[0]
    if language == "en":
        return rule.get("irdai_citation") or rule.get("rule_name", "")

    lang_key = f"plain_explanation_{language}"
    explanation = rule.get(lang_key)

    if not explanation:
        # Translate Hindi/citation into the selected regional language
        base_en = rule.get("irdai_citation") or rule.get("rule_name", "")
        lang_name = {
            "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "mr": "Marathi",
            "gu": "Gujarati", "bn": "Bengali", "kn": "Kannada",
        }.get(language, "Hindi")
        if _has_any_llm_key():
            try:
                explanation = _llm_generate(
                    f"Explain this IRDAI insurance rule simply in 2-3 sentences of natural spoken {lang_name} (native script) "
                    f"for a policyholder whose policy is {analysis.get('policy_years') or 'several'} years old:\n{base_en}",
                    temperature=0.3,
                    max_tokens=600,
                )
            except Exception:
                explanation = rule.get("plain_explanation_hi") or base_en
        else:
            explanation = rule.get("plain_explanation_hi") or base_en

    replacements = {
        "{policy_years}": str(analysis.get("policy_years") or "X"),
        "{days_elapsed}": str(analysis.get("days_since_rejection") or "15+"),
        "{deduction_amount}": str(analysis.get("deduction_amount") or "some"),
        "{previous_insurer}": str(analysis.get("previous_insurer") or "previous insurer"),
        "{waiting_years}": str(analysis.get("waiting_years") or "X"),
    }
    for ph, val in replacements.items():
        explanation = explanation.replace(ph, val)
    return explanation
