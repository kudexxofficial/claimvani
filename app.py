"""
ClaimVani — Voice-First Insurance Claim Appeal Web App
English UI throughout; top language selector dynamically switches voice questions,
insurer violation explanation, and spoken summary audio across 8 Indian languages.
"""
import os
import html
import time
import urllib.parse
import streamlit as st
from dotenv import load_dotenv

from utils.speech_to_text import transcribe_audio, get_language_name
from utils.vision_ocr import extract_from_image, get_mime_type
from utils.reasoning import (
    analyze_case,
    generate_appeal_letter,
    generate_ombudsman_letter,
    generate_voice_summary,
    generate_insurer_mistake_explanation,
    get_localized_questions,
    find_insurer,
    INSURER_DB,
    VOCAB,
)
from utils.tts import generate_voice_summary_audio
from utils.pdf_generator import generate_appeal_pdf, generate_ombudsman_pdf

load_dotenv()

# Sync Streamlit Cloud secrets to os.environ when deployed
try:
    for _k in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass

st.set_page_config(
    page_title="ClaimVani — Voice-First Insurance Appeals",
    page_icon="🎙️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .main-header {
        text-align: center;
        padding: 0.4rem 0 0.6rem 0;
    }
    .reassurance {
        text-align: center;
        color: #4a5568;
        font-size: 0.95rem;
        margin-bottom: 1.1rem;
    }
    .pulse-mic {
        display: flex;
        justify-content: center;
        margin: 1rem 0;
    }
    .mic-circle {
        width: 96px;
        height: 96px;
        border-radius: 50%;
        background: linear-gradient(135deg, #1a73e8, #0d47a1);
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 2.5rem;
        box-shadow: 0 0 0 0 rgba(26, 115, 232, 0.5);
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(26, 115, 232, 0.55); }
        70% { box-shadow: 0 0 0 22px rgba(26, 115, 232, 0); }
        100% { box-shadow: 0 0 0 0 rgba(26, 115, 232, 0); }
    }
    .card-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #1a73e8;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .card-alert {
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-left: 5px solid #dc2626;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .card-muted {
        background: #f1f5f9;
        border: 1px dashed #94a3b8;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-top: 1rem;
        margin-bottom: 0.8rem;
    }
    .highlight-word {
        background-color: #fef08a;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULTS = {
    "screen": 1,
    "language": "hi",
    "transcript_text": "",
    "low_conf_segments": [],
    "dialect_changes": [],
    "confirmed_insurer": None,
    "doc_data": {},
    "analysis": {},
    "gap_answers": {},
    "gap_questions_cache": {},
    "gap_audio_cache": {},
    "appeal_letter": "",
    "ombudsman_letter": "",
    "mistake_cache": {},
    "voice_summary_cache": {},
    "voice_audio_cache": {},
    "selected_amount": None,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

LANG_OPTIONS = ["hi", "en", "ta", "te", "mr", "gu", "bn", "kn"]


def clear_downstream_state():
    """Reset analysis and generated outputs when inputs change."""
    st.session_state.analysis = {}
    st.session_state.gap_answers = {}
    st.session_state.gap_questions_cache = {}
    st.session_state.gap_audio_cache = {}
    st.session_state.appeal_letter = ""
    st.session_state.ombudsman_letter = ""
    st.session_state.mistake_cache = {}
    st.session_state.voice_summary_cache = {}
    st.session_state.voice_audio_cache = {}
    st.session_state.selected_amount = None


def normalize_dialect(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Apply dialect mapping for heavy rural/regional accents and track replacements."""
    words = text.split()
    mappings = VOCAB.get("dialect_mappings", {})
    normalized = []
    changes = []
    for w in words:
        stripped = w.lower().strip(".,!?")
        if stripped in mappings:
            rep = mappings[stripped]
            changes.append((w, rep))
            normalized.append(rep)
        else:
            normalized.append(w)
    return " ".join(normalized), changes


def render_language_strip():
    st.caption(f"Voice Language (switches spoken prompts & audio summary): **{get_language_name(st.session_state.language)} ({st.session_state.language.upper()})**")
    cols = st.columns(len(LANG_OPTIONS))
    for idx, code in enumerate(LANG_OPTIONS):
        with cols[idx]:
            btn_type = "primary" if st.session_state.language == code else "secondary"
            if st.button(code.upper(), key=f"lang_{code}", type=btn_type, use_container_width=True):
                if st.session_state.language != code:
                    st.session_state.language = code
                    st.rerun()


def load_demo_case(case_key: str):
    """Load pre-built realistic Indian claim rejection scenarios for instant demo."""
    clear_downstream_state()
    demos = {
        "star_ped": {
            "transcript": (
                "Haan toh baat ye hai ki mere papa ka Star Health insurance hai, 2020 se le rakha hai, "
                "kabhi break nahi hua. Abhi unka knee replacement hua tha September mein, bill aaya "
                "142000 ka. Humne claim kiya toh ye log bol rahe hain ki pre-existing "
                "disease hai, diabetes tha unko. Lekin bhai policy 6 saal purani hai, abhi tak GRO ko mail nahi kiya."
            ),
            "doc_data": {
                "insurer_name": "Star Health and Allied Insurance Co. Ltd.",
                "claim_reference": "CLM/2026/09/88421",
                "policy_number": "P/161112/01/2020/004519",
                "rejection_clause": "Clause 4.3 — Non-disclosure of Pre-Existing Disease (Type 2 Diabetes Mellitus)",
                "rejection_reason_category": "pre-existing disease",
                "rejection_date": "2026-11-18",
                "claim_amount": "142000",
                "gro_email": "gro@starhealth.in",
                "policy_start_date": "2020-04-10",
            },
        },
        "bajaj_motor": {
            "transcript": (
                "Meri car ka accident hua tha highway pe, Bajaj Allianz ka insurance hai. "
                "Surveyor aaya, sab dekha, 85000 ka bill tha par ye log proportionate deduction aur "
                "depreciation bol ke sirf 48000 de rahe hain. Bina proper hisab bataye paisa kaat liya."
            ),
            "doc_data": {
                "insurer_name": "Bajaj Allianz General Insurance Co. Ltd.",
                "claim_reference": "MOT/2026/11/55190",
                "policy_number": "OG-26-1901-1801-00012941",
                "rejection_clause": "Proportionate deduction & depreciation applied beyond standard schedule",
                "rejection_reason_category": "proportionate deduction",
                "rejection_date": "2026-11-20",
                "claim_amount": "85000",
                "gro_email": "gro@bajajallianz.co.in",
                "policy_start_date": "2024-01-15",
            },
        },
        "hdfc_cashless": {
            "transcript": (
                "HDFC Ergo ka health policy hai, network hospital mein admit hue the emergency mein. "
                "TPA ne cashless deny kar diya bina valid reason ke aur humein 95000 cash bharna pada."
            ),
            "doc_data": {
                "insurer_name": "HDFC Ergo General Insurance Co. Ltd.",
                "claim_reference": "CLM/2026/11/30912",
                "policy_number": "2825204198230100001",
                "rejection_clause": "Cashless authorization denied by TPA at network hospital",
                "rejection_reason_category": "cashless denial",
                "rejection_date": "2026-11-22",
                "claim_amount": "95000",
                "gro_email": "gro@hdfcergo.com",
                "policy_start_date": "2022-06-01",
            },
        },
    }
    d = demos[case_key]
    st.session_state.transcript_text = d["transcript"]
    st.session_state.doc_data = d["doc_data"]
    st.session_state.confirmed_insurer = d["doc_data"]["insurer_name"]
    st.session_state.screen = 4
    st.rerun()


# -------------------------------------------------------------------
# TOP BAR
# -------------------------------------------------------------------
render_language_strip()
st.markdown(
    "<div class='main-header'><h1>🎙️ ClaimVani</h1>"
    "<p class='reassurance'>No forms, no fees. Speak in any Indian language and upload your rejection letter.</p></div>",
    unsafe_allow_html=True,
)

has_groq = bool(os.getenv("GROQ_API_KEY", "").strip()) and not os.getenv("GROQ_API_KEY", "").startswith("your_")
has_gemini = bool(os.getenv("GEMINI_API_KEY", "").strip()) and not os.getenv("GEMINI_API_KEY", "").startswith("your_")
if not has_groq and not has_gemini:
    st.info("Offline/Demo Mode active: Demo cases work right away. Add `GROQ_API_KEY` (or `GEMINI_API_KEY`) in `.env` for live AI.")


# -------------------------------------------------------------------
# SCREEN 1: LANDING
# -------------------------------------------------------------------
if st.session_state.screen == 1:
    st.markdown(
        "<div class='pulse-mic'><div class='mic-circle'>🎙️</div></div>",
        unsafe_allow_html=True,
    )
    _, c2, _ = st.columns([1, 2, 1])
    with c2:
        if st.button("🎙️ Tell Your Story (Speak)", type="primary", use_container_width=True):
            st.session_state.screen = 2
            st.rerun()
        if st.button("📷 Upload Rejection Letter", use_container_width=True):
            st.session_state.screen = 3
            st.rerun()

    st.divider()
    st.caption("Quick Demo Scenarios (for instant testing):")
    dc1, dc2, dc3 = st.columns(3)
    with dc1:
        if st.button("Demo 1: Star Health PED", use_container_width=True):
            load_demo_case("star_ped")
    with dc2:
        if st.button("Demo 2: Bajaj Motor", use_container_width=True):
            load_demo_case("bajaj_motor")
    with dc3:
        if st.button("Demo 3: HDFC Cashless", use_container_width=True):
            load_demo_case("hdfc_cashless")


# -------------------------------------------------------------------
# SCREEN 2: VOICE RECORDING
# -------------------------------------------------------------------
elif st.session_state.screen == 2:
    st.subheader("Step 1: Tell Your Story (30–90 sec)")
    st.info("Take your time — explain what happened, when your policy started, the claim amount, and what the insurer said.")

    audio_input = st.audio_input("Tap mic to record (Hindi, Hinglish, Tamil, Telugu, Marathi, English...)")
    uploaded_audio = st.file_uploader("Or upload an audio file (.wav / .mp3 / .ogg / .m4a)", type=["wav", "mp3", "ogg", "m4a"])

    audio_source = audio_input or uploaded_audio
    if audio_source is not None:
        if st.button("Transcribe Voice →", type="primary", use_container_width=True):
            with st.spinner("Listening and transcribing..."):
                try:
                    res = transcribe_audio(audio_source.getvalue(), getattr(audio_source, "name", "recording.wav"))
                    norm_text, changes = normalize_dialect(res["text"])
                    st.session_state.transcript_text = norm_text
                    st.session_state.dialect_changes = changes
                    st.session_state.low_conf_segments = res.get("low_confidence_segments", [])
                    if res.get("language") in LANG_OPTIONS:
                        st.session_state.language = res["language"]
                    clear_downstream_state()
                    st.rerun()
                except Exception as e:
                    st.error(f"Transcription error: {e}")

    if st.session_state.transcript_text:
        if st.session_state.low_conf_segments:
            st.warning("Some words may have been unclear due to background noise — please verify:")
            highlighted = html.escape(st.session_state.transcript_text)
            for seg in st.session_state.low_conf_segments:
                esc_seg = html.escape(seg)
                highlighted = highlighted.replace(esc_seg, f"<span class='highlight-word'>{esc_seg}</span>")
            st.markdown(f"<div class='card-box'>{highlighted}</div>", unsafe_allow_html=True)

        if st.session_state.dialect_changes:
            pairs = ", ".join([f"'{a}' → '{b}'" for a, b in st.session_state.dialect_changes])
            st.caption(f"Dialect normalized: {pairs}")

        matched_ins = find_insurer(st.session_state.transcript_text)
        insurer_names = [ins["name"] for ins in INSURER_DB] + ["Other / Not listed"]
        default_idx = insurer_names.index(matched_ins["name"]) if matched_ins else len(insurer_names) - 1
        if matched_ins:
            st.success(f"Did you say **{matched_ins['name']}**? (Change below if different)")
        st.session_state.confirmed_insurer = st.selectbox(
            "Confirm Insurance Company:", insurer_names, index=default_idx
        )

        st.markdown("**Transcript (edit if needed):**")
        edited = st.text_area("Transcript", value=st.session_state.transcript_text, height=110, label_visibility="collapsed")
        if edited != st.session_state.transcript_text:
            st.session_state.transcript_text = edited
            clear_downstream_state()

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("← Back"):
                st.session_state.screen = 1
                st.rerun()
        with col_b:
            if st.button("Next: Upload Rejection Letter →", type="primary", use_container_width=True):
                st.session_state.screen = 3
                st.rerun()
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("← Back"):
                st.session_state.screen = 1
                st.rerun()
        with col_b:
            if st.button("Skip to Photo Upload →"):
                st.session_state.screen = 3
                st.rerun()


# -------------------------------------------------------------------
# SCREEN 3: PHOTO UPLOAD (OCR + CROSS-CHECK)
# -------------------------------------------------------------------
elif st.session_state.screen == 3:
    st.subheader("Step 2: Upload Rejection Letter")
    st.caption("Crop guide: If the photo is blurry, crop closely to the rejection reason paragraph.")

    uploaded_doc = st.file_uploader(
        "Upload Rejection Letter (JPEG, PNG, PDF, WhatsApp image)",
        type=["jpg", "jpeg", "png", "pdf", "webp"],
    )

    if uploaded_doc is not None:
        if uploaded_doc.type.startswith("image/"):
            st.image(uploaded_doc, caption="Uploaded Rejection Letter", use_container_width=True)

        if st.button("Read Letter & Cross-Check →", type="primary", use_container_width=True):
            with st.spinner("Extracting policy & rejection details..."):
                try:
                    mime = get_mime_type(uploaded_doc.name)
                    doc_data = extract_from_image(uploaded_doc.getvalue(), mime)
                    st.session_state.doc_data = doc_data
                    clear_downstream_state()
                    if doc_data.get("is_blurry_or_unreadable") or doc_data.get("parse_error"):
                        st.warning(
                            "The photo looks blurry or cropped. Please upload a clearer photo focusing on the rejection paragraph."
                        )
                except Exception as e:
                    st.error(f"Vision OCR error: {e}")

    if st.session_state.doc_data:
        st.success("Extracted Letter Details:")
        st.json(st.session_state.doc_data)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("← Back to Voice"):
                st.session_state.screen = 2
                st.rerun()
        with col2:
            if st.button("Next: Quick Verification →", type="primary", use_container_width=True):
                st.session_state.screen = 4
                st.rerun()
    else:
        col1, col2 = st.columns(2)
        with col1:
            if st.button("← Back to Voice"):
                st.session_state.screen = 2
                st.rerun()
        with col2:
            if st.button("Continue Without Photo →"):
                st.session_state.screen = 4
                st.rerun()


# -------------------------------------------------------------------
# SCREEN 4: GAP-FINDER (MAX 3 QUESTIONS + MISMATCH RESOLVER)
# -------------------------------------------------------------------
elif st.session_state.screen == 4:
    st.subheader("Step 3: Quick Verification (Up to 3 Questions)")

    if not st.session_state.analysis:
        with st.spinner("Matching your story against the letter and IRDAI rules..."):
            doc_payload = dict(st.session_state.doc_data or {})
            if st.session_state.confirmed_insurer and st.session_state.confirmed_insurer != "Other / Not listed":
                doc_payload.setdefault("insurer_name", st.session_state.confirmed_insurer)
            st.session_state.analysis = analyze_case(
                st.session_state.transcript_text,
                doc_payload,
                st.session_state.language,
            )

    analysis = st.session_state.analysis
    lang = st.session_state.language

    # Amount mismatch interactive resolver
    v_amt = analysis.get("voice_amount")
    d_amt = analysis.get("doc_amount")
    if v_amt and d_amt and str(v_amt) != str(d_amt):
        st.warning(f"Amount mismatch: Letter states ₹{d_amt}, you mentioned ₹{v_amt}. Which one is correct?")
        chosen = st.radio(
            "Select the correct claim amount:",
            [f"₹{d_amt} (From Letter)", f"₹{v_amt} (From Voice)"],
            horizontal=True,
        )
        analysis["claim_amount"] = d_amt if "Letter" in chosen else v_amt
        st.session_state.selected_amount = analysis["claim_amount"]
        st.session_state.analysis = analysis
    elif analysis.get("mismatch_flags"):
        st.warning("Mismatch detected between voice story and document:")
        for flag in analysis["mismatch_flags"]:
            st.write(f"- {flag}")

    # Localize questions into currently selected voice language (cached per language)
    if lang not in st.session_state.gap_questions_cache:
        base_qs = analysis.get("gap_finder_questions") or analysis.get("gap_finder_questions_hi") or []
        st.session_state.gap_questions_cache[lang] = get_localized_questions(base_qs, lang)

    questions = st.session_state.gap_questions_cache[lang]

    for i, q in enumerate(questions):
        q_col, audio_col = st.columns([4, 1])
        with q_col:
            st.markdown(f"**Question {i+1}:** {q}")
        with audio_col:
            if st.button(f"🔊 Listen ({lang.upper()})", key=f"play_q_{lang}_{i}"):
                try:
                    audio_q = generate_voice_summary_audio(q, lang)
                    st.session_state.gap_audio_cache[f"{lang}_{i}"] = audio_q
                except Exception:
                    pass
        cache_key = f"{lang}_{i}"
        if cache_key in st.session_state.gap_audio_cache:
            st.audio(st.session_state.gap_audio_cache[cache_key], format="audio/mp3")

        ans_voice = st.audio_input(f"Speak answer (Question {i+1})", key=f"gap_mic_{i}")
        ans_text = st.text_input("Or type your answer:", key=f"gap_txt_{i}")
        if ans_voice is not None and not ans_text:
            try:
                res = transcribe_audio(ans_voice.getvalue(), f"gap_{i}.wav")
                ans_text = res["text"]
                st.info(f"Transcribed: {ans_text}")
            except Exception as e:
                st.caption(f"Voice decode unavailable ({e}); please type your answer above.")
        st.session_state.gap_answers[f"q{i+1}"] = ans_text

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back"):
            st.session_state.screen = 3
            st.rerun()
    with col2:
        if st.button("Generate Appeal Packet →", type="primary", use_container_width=True):
            extra = " | ".join([f"{k}: {v}" for k, v in st.session_state.gap_answers.items() if v])
            if extra:
                st.session_state.transcript_text += f"\nFollow-up answers: {extra}"
                st.session_state.analysis = {}
            st.session_state.screen = 5
            st.rerun()


# -------------------------------------------------------------------
# SCREEN 5: PROCESSING (3 VISUAL STEPS)
# -------------------------------------------------------------------
elif st.session_state.screen == 5:
    st.subheader("Preparing Your Appeal Packet...")

    s1 = st.empty()
    s2 = st.empty()
    s3 = st.empty()

    s1.info("⏳ Understanding your story...")
    time.sleep(0.4)
    s1.success("✅ Understood your story")

    s2.info("⏳ Checking IRDAI regulations...")
    if not st.session_state.analysis:
        doc_payload = dict(st.session_state.doc_data or {})
        if st.session_state.confirmed_insurer and st.session_state.confirmed_insurer != "Other / Not listed":
            doc_payload.setdefault("insurer_name", st.session_state.confirmed_insurer)
        st.session_state.analysis = analyze_case(
            st.session_state.transcript_text,
            doc_payload,
            st.session_state.language,
        )
    if st.session_state.selected_amount:
        st.session_state.analysis["claim_amount"] = st.session_state.selected_amount
    s2.success("✅ Checked IRDAI regulations")

    s3.info("⏳ Drafting formal appeal & voice summary...")
    analysis = st.session_state.analysis
    lang = st.session_state.language

    st.session_state.appeal_letter = generate_appeal_letter(analysis)
    st.session_state.ombudsman_letter = generate_ombudsman_letter(analysis)
    st.session_state.mistake_cache[lang] = generate_insurer_mistake_explanation(analysis, lang)

    summary_txt = generate_voice_summary(analysis, lang)
    st.session_state.voice_summary_cache[lang] = summary_txt
    try:
        st.session_state.voice_audio_cache[lang] = generate_voice_summary_audio(summary_txt, lang)
    except Exception:
        st.session_state.voice_audio_cache[lang] = None

    s3.success("✅ Appeal packet ready!")
    time.sleep(0.3)
    st.session_state.screen = 6
    st.rerun()


# -------------------------------------------------------------------
# SCREEN 6: OUTPUT (4 ACTIONABLE CARDS — LIVE VOICE LANGUAGE SWITCHING)
# -------------------------------------------------------------------
elif st.session_state.screen == 6:
    analysis = st.session_state.analysis
    lang = st.session_state.language
    lang_label = get_language_name(lang)

    # Check if Ombudsman 1-year window expired
    days = analysis.get("days_since_rejection")
    if isinstance(days, (int, float)) and days > 365:
        st.error(
            "The Insurance Ombudsman accepts complaints within 1 year of rejection. "
            "Since more than 1 year has passed, you can file on the Consumer Forum (e-Jagriti portal), which allows up to 2 years."
        )

    # Dynamically regenerate voice explanation & TTS audio if user switched language at top
    if lang not in st.session_state.mistake_cache:
        with st.spinner(f"Translating explanation & voice summary into {lang_label}..."):
            st.session_state.mistake_cache[lang] = generate_insurer_mistake_explanation(analysis, lang)
    if lang not in st.session_state.voice_summary_cache:
        with st.spinner(f"Generating {lang_label} voice summary..."):
            summary_txt = generate_voice_summary(analysis, lang)
            st.session_state.voice_summary_cache[lang] = summary_txt
            try:
                st.session_state.voice_audio_cache[lang] = generate_voice_summary_audio(summary_txt, lang)
            except Exception:
                st.session_state.voice_audio_cache[lang] = None

    # CARD 1: Where Insurer Violated IRDAI Rules (in selected voice language)
    mistake_text = st.session_state.mistake_cache[lang]
    st.markdown(
        f"<div class='card-alert'><h3>⚖️ Card 1: Insurer Violation Explained ({lang_label})</h3>"
        f"<p>{html.escape(mistake_text)}</p></div>",
        unsafe_allow_html=True,
    )

    # CARD 2: GRO Appeal Letter PDF (Formal English)
    st.markdown("<div class='card-box'><h3>📄 Card 2: GRO Appeal Letter (Formal English — Ready to Send)</h3></div>", unsafe_allow_html=True)
    gro_email = st.text_input(
        "Pre-filled GRO Email (To):",
        value=analysis.get("gro_email") or "gro@insurer.com",
        key="gro_to_email",
    )

    with st.expander("Preview / Edit Appeal Letter", expanded=True):
        st.session_state.appeal_letter = st.text_area(
            "Appeal Letter",
            value=st.session_state.appeal_letter,
            height=260,
            label_visibility="collapsed",
        )

    live_appeal_pdf = bytes(generate_appeal_pdf(st.session_state.appeal_letter, analysis, "GRO Appeal"))
    claim_ref_safe = (analysis.get("claim_reference") or "case").replace("/", "_")

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "📄 Download GRO Appeal PDF",
            data=live_appeal_pdf,
            file_name=f"ClaimVani_GRO_Appeal_{claim_ref_safe}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
    with c2:
        subject = urllib.parse.quote(
            f"Formal Appeal Against Rejection - Claim {analysis.get('claim_reference') or ''}"
        )
        body = urllib.parse.quote(st.session_state.appeal_letter[:1500])
        mailto_url = f"mailto:{gro_email}?subject={subject}&body={body}"
        st.link_button("📧 Open Email Draft (Send to GRO)", mailto_url, use_container_width=True)

    # CARD 3: Dedicated Ombudsman Escalation Draft
    st.markdown(
        f"<div class='card-muted'><h3>🏛️ Card 3: Ombudsman Escalation Draft</h3>"
        f"<p><i>Send this only if the GRO fails to respond within 15 days.</i> "
        f"Jurisdiction: <b>{html.escape(str(analysis.get('ombudsman_jurisdiction') or 'Local Ombudsman'))}</b></p></div>",
        unsafe_allow_html=True,
    )
    with st.expander("Preview Ombudsman Escalation Draft", expanded=False):
        st.session_state.ombudsman_letter = st.text_area(
            "Ombudsman Letter",
            value=st.session_state.ombudsman_letter,
            height=200,
            label_visibility="collapsed",
        )
    live_omb_pdf = bytes(generate_ombudsman_pdf(st.session_state.ombudsman_letter, analysis))
    st.download_button(
        "📥 Download Ombudsman Draft PDF",
        data=live_omb_pdf,
        file_name=f"ClaimVani_Ombudsman_Draft_{claim_ref_safe}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

    # CARD 4: Voice Summary in Selected Language
    summary_text = st.session_state.voice_summary_cache[lang]
    st.markdown(
        f"<div class='card-box'><h3>🔊 Card 4: Voice Summary ({lang_label}) — Listen & Confirm</h3>"
        f"<p>{html.escape(summary_text)}</p></div>",
        unsafe_allow_html=True,
    )
    audio_bytes = st.session_state.voice_audio_cache.get(lang)
    if audio_bytes:
        st.audio(audio_bytes, format="audio/mp3")

    st.divider()
    if st.button("🔄 Start a New Case"):
        for k, v in DEFAULTS.items():
            st.session_state[k] = v
        st.rerun()
