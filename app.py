"""
ClaimVani — Voice-First Insurance Claim Appeal Web App
All 6 screens: Landing -> Voice Recording -> Photo Upload -> Gap-Finder -> Processing -> Output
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
    page_title="ClaimVani — Apna Haq Maangein",
    page_icon="🎙️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .main-header {
        text-align: center;
        padding: 0.4rem 0 0.8rem 0;
    }
    .reassurance {
        text-align: center;
        color: #4a5568;
        font-size: 0.95rem;
        margin-bottom: 1.2rem;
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
    "gap_audio_cache": {},
    "appeal_letter": "",
    "ombudsman_letter": "",
    "voice_summary_text": "",
    "voice_summary_audio": None,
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
    st.session_state.gap_audio_cache = {}
    st.session_state.appeal_letter = ""
    st.session_state.ombudsman_letter = ""
    st.session_state.voice_summary_text = ""
    st.session_state.voice_summary_audio = None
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
    cols = st.columns(len(LANG_OPTIONS))
    for idx, code in enumerate(LANG_OPTIONS):
        with cols[idx]:
            btn_type = "primary" if st.session_state.language == code else "secondary"
            if st.button(code.upper(), key=f"lang_{code}", type=btn_type, use_container_width=True):
                st.session_state.language = code
                st.rerun()


def load_demo_case(case_key: str):
    """Load pre-built realistic Indian claim rejection scenarios for instant demo."""
    clear_downstream_state()
    demos = {
        "star_ped": {
            "language": "hi",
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
            "language": "hi",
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
            "language": "hi",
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
    st.session_state.language = d["language"]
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
    "<p class='reassurance'>Koi form nahi, koi fees nahi. Bas bolein aur photo daalein.</p></div>",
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
        if st.button("🎙️ Apni kahani bolein / Tell your story", type="primary", use_container_width=True):
            st.session_state.screen = 2
            st.rerun()
        if st.button("📷 Rejection letter ki photo lein", use_container_width=True):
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
    st.subheader("Step 1: Apni kahani bolein (30–90 sec)")
    st.info("Aaram se bataiye — kya hua, kab hua, aur company ne kya kaha.")

    audio_input = st.audio_input("Tap mic to record (Hindi, Hinglish, Tamil, Telugu, Marathi...)")
    uploaded_audio = st.file_uploader("Ya audio file upload karein (.wav / .mp3 / .ogg / .m4a)", type=["wav", "mp3", "ogg", "m4a"])

    audio_source = audio_input or uploaded_audio
    if audio_source is not None:
        if st.button("Transcript banayein →", type="primary", use_container_width=True):
            with st.spinner("Sun rahe hain aur samajh rahe hain..."):
                try:
                    res = transcribe_audio(audio_source.getvalue(), getattr(audio_source, "name", "recording.wav"))
                    norm_text, changes = normalize_dialect(res["text"])
                    st.session_state.transcript_text = norm_text
                    st.session_state.dialect_changes = changes
                    st.session_state.low_conf_segments = res.get("low_confidence_segments", [])
                    if res.get("language") in LANG_OPTIONS:
                        st.session_state.language = res["language"]
                    clear_downstream_state()
                except Exception as e:
                    st.error(f"Transcription error: {e}")

    if st.session_state.transcript_text:
        # Highlight noisy/low-confidence segments if Whisper flagged any
        if st.session_state.low_conf_segments:
            st.warning("Shayad shor ki wajah se kuch shabd clear nahi the — kripya check karein:")
            highlighted = html.escape(st.session_state.transcript_text)
            for seg in st.session_state.low_conf_segments:
                esc_seg = html.escape(seg)
                highlighted = highlighted.replace(esc_seg, f"<span class='highlight-word'>{esc_seg}</span>")
            st.markdown(f"<div class='card-box'>{highlighted}</div>", unsafe_allow_html=True)

        if st.session_state.dialect_changes:
            pairs = ", ".join([f"'{a}' → '{b}'" for a, b in st.session_state.dialect_changes])
            st.caption(f"Dialect normalized: {pairs}")

        # Closed-vocabulary insurer confirmation
        matched_ins = find_insurer(st.session_state.transcript_text)
        insurer_names = [ins["name"] for ins in INSURER_DB] + ["Other / Not listed"]
        default_idx = insurer_names.index(matched_ins["name"]) if matched_ins else len(insurer_names) - 1
        if matched_ins:
            st.success(f"Kya aapne **{matched_ins['name']}** kaha tha? (Agar alag hai toh neeche badlein)")
        st.session_state.confirmed_insurer = st.selectbox(
            "Insurance Company Confirm Karein:", insurer_names, index=default_idx
        )

        st.markdown("**Aapne ye kaha (zaroorat ho toh edit karein):**")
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
            if st.button("Aage badhein: Photo daalein →", type="primary", use_container_width=True):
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
    st.subheader("Step 2: Rejection letter ki photo lein")
    st.caption("Crop guide: Agar photo dhundhli ho toh bas rejection wala paragraph saaf dikhayein.")

    uploaded_doc = st.file_uploader(
        "Upload Rejection Letter (JPEG, PNG, PDF, WhatsApp image)",
        type=["jpg", "jpeg", "png", "pdf", "webp"],
    )

    if uploaded_doc is not None:
        if uploaded_doc.type.startswith("image/"):
            st.image(uploaded_doc, caption="Uploaded Rejection Letter", use_container_width=True)

        if st.button("Letter padhein & Cross-check karein →", type="primary", use_container_width=True):
            with st.spinner("Rejection letter padh rahe hain..."):
                try:
                    mime = get_mime_type(uploaded_doc.name)
                    doc_data = extract_from_image(uploaded_doc.getvalue(), mime)
                    st.session_state.doc_data = doc_data
                    clear_downstream_state()
                    if doc_data.get("is_blurry_or_unreadable") or doc_data.get("parse_error"):
                        st.warning(
                            "Photo thodi dhundhli hai. Kya ek aur photo le sakte hain — bas rejection wala paragraph dikhayein."
                        )
                except Exception as e:
                    st.error(f"Vision OCR error: {e}")

    if st.session_state.doc_data:
        st.success("Letter se nikali gayi jaankari:")
        st.json(st.session_state.doc_data)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("← Voice pe wapas"):
                st.session_state.screen = 2
                st.rerun()
        with col2:
            if st.button("Aage badhein: Gap-Finder →", type="primary", use_container_width=True):
                st.session_state.screen = 4
                st.rerun()
    else:
        col1, col2 = st.columns(2)
        with col1:
            if st.button("← Voice pe wapas"):
                st.session_state.screen = 2
                st.rerun()
        with col2:
            if st.button("Bina photo ke aage badhein →"):
                st.session_state.screen = 4
                st.rerun()


# -------------------------------------------------------------------
# SCREEN 4: GAP-FINDER (MAX 3 QUESTIONS + MISMATCH RESOLVER)
# -------------------------------------------------------------------
elif st.session_state.screen == 4:
    st.subheader("Step 3: Bas 2-3 zaroori sawaal")

    if not st.session_state.analysis:
        with st.spinner("Aapki kahani aur letter match kar rahe hain..."):
            doc_payload = dict(st.session_state.doc_data or {})
            if st.session_state.confirmed_insurer and st.session_state.confirmed_insurer != "Other / Not listed":
                doc_payload.setdefault("insurer_name", st.session_state.confirmed_insurer)
            st.session_state.analysis = analyze_case(
                st.session_state.transcript_text,
                doc_payload,
                st.session_state.language,
            )

    analysis = st.session_state.analysis

    # Amount mismatch interactive resolver
    v_amt = analysis.get("voice_amount")
    d_amt = analysis.get("doc_amount")
    if v_amt and d_amt and str(v_amt) != str(d_amt):
        st.warning(f"Letter mein ₹{d_amt} likha hai, aapne ₹{v_amt} kaha. Kaunsa sahi hai?")
        chosen = st.radio(
            "Sahi Claim Amount chunein:",
            [f"₹{d_amt} (Letter wala)", f"₹{v_amt} (Aapne bola)"],
            horizontal=True,
        )
        analysis["claim_amount"] = d_amt if "Letter" in chosen else v_amt
        st.session_state.selected_amount = analysis["claim_amount"]
        st.session_state.analysis = analysis
    elif analysis.get("mismatch_flags"):
        st.warning("Ek chhota mismatch mila hai:")
        for flag in analysis["mismatch_flags"]:
            st.write(f"- {flag}")

    questions = (analysis.get("gap_finder_questions_hi") or [])[:3]
    if not questions:
        questions = [
            "Kya aapne company ke Grievance Officer (GRO) ko pehle email bheja hai?",
            "Rejection letter aaye kitne din ho gaye?",
            "Kya policy mein kabhi koi break aaya tha?",
        ]

    for i, q in enumerate(questions):
        q_col, audio_col = st.columns([4, 1])
        with q_col:
            st.markdown(f"**Sawaal {i+1}:** {q}")
        with audio_col:
            if st.button("🔊 Sunein", key=f"play_q_{i}"):
                try:
                    audio_q = generate_voice_summary_audio(q, st.session_state.language)
                    st.session_state.gap_audio_cache[i] = audio_q
                except Exception:
                    pass
        if i in st.session_state.gap_audio_cache:
            st.audio(st.session_state.gap_audio_cache[i], format="audio/mp3")

        ans_voice = st.audio_input(f"Jawaab bolein (Sawaal {i+1})", key=f"gap_mic_{i}")
        ans_text = st.text_input("Ya yahan likhein:", key=f"gap_txt_{i}")
        if ans_voice is not None and not ans_text:
            try:
                res = transcribe_audio(ans_voice.getvalue(), f"gap_{i}.wav")
                ans_text = res["text"]
                st.info(f"Samjha: {ans_text}")
            except Exception as e:
                st.caption(f"Voice decode nahi ho paya ({e}), kripya likh dein.")
        st.session_state.gap_answers[f"q{i+1}"] = ans_text

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back"):
            st.session_state.screen = 3
            st.rerun()
    with col2:
        if st.button("Appeal Letter Taiyar Karein →", type="primary", use_container_width=True):
            extra = " | ".join([f"{k}: {v}" for k, v in st.session_state.gap_answers.items() if v])
            if extra:
                st.session_state.transcript_text += f"\nFollow-up answers: {extra}"
                st.session_state.analysis = {}  # Force fresh analysis with follow-ups
            st.session_state.screen = 5
            st.rerun()


# -------------------------------------------------------------------
# SCREEN 5: PROCESSING (3 VISUAL STEPS)
# -------------------------------------------------------------------
elif st.session_state.screen == 5:
    st.subheader("Aapka Appeal Taiyar Ho Raha Hai...")

    s1 = st.empty()
    s2 = st.empty()
    s3 = st.empty()

    s1.info("⏳ Kahani samajh li...")
    time.sleep(0.5)
    s1.success("✅ Kahani samajh li")

    s2.info("⏳ IRDAI niyam check kiye...")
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
    s2.success("✅ IRDAI niyam check kiye")

    s3.info("⏳ Appeal letter taiyar ho raha hai...")
    analysis = st.session_state.analysis
    st.session_state.appeal_letter = generate_appeal_letter(analysis)
    st.session_state.ombudsman_letter = generate_ombudsman_letter(analysis)

    summary_txt = generate_voice_summary(analysis, st.session_state.language)
    st.session_state.voice_summary_text = summary_txt
    try:
        st.session_state.voice_summary_audio = generate_voice_summary_audio(
            summary_txt, st.session_state.language
        )
    except Exception:
        st.session_state.voice_summary_audio = None

    s3.success("✅ Appeal letter taiyar hai!")
    time.sleep(0.4)
    st.session_state.screen = 6
    st.rerun()


# -------------------------------------------------------------------
# SCREEN 6: OUTPUT (4 ACTIONABLE CARDS)
# -------------------------------------------------------------------
elif st.session_state.screen == 6:
    analysis = st.session_state.analysis
    lang = st.session_state.language

    # Check if Ombudsman 1-year window expired
    days = analysis.get("days_since_rejection")
    if isinstance(days, (int, float)) and days > 365:
        st.error(
            "Ombudsman mein complaint 1 saal ke andar karni hoti hai. Aap Consumer Forum (e-Jagriti portal) mein ja sakte hain — uski limit 2 saal hai."
        )

    # CARD 1: Insurer Ki Galti
    mistake_text = generate_insurer_mistake_explanation(analysis, lang)
    st.markdown(
        f"<div class='card-alert'><h3>⚖️ Card 1: Insurer Ki Galti</h3><p>{html.escape(mistake_text)}</p></div>",
        unsafe_allow_html=True,
    )

    # CARD 2: GRO Appeal Letter PDF
    st.markdown("<div class='card-box'><h3>📄 Card 2: GRO Appeal Letter (Ready to Send)</h3></div>", unsafe_allow_html=True)
    gro_email = st.text_input(
        "Pre-filled GRO Email (To):",
        value=analysis.get("gro_email") or "gro@insurer.com",
        key="gro_to_email",
    )

    with st.expander("Letter Preview / Edit karein", expanded=True):
        st.session_state.appeal_letter = st.text_area(
            "Appeal Letter",
            value=st.session_state.appeal_letter,
            height=260,
            label_visibility="collapsed",
        )

    # Generate PDF dynamically from latest edited text
    live_appeal_pdf = bytes(generate_appeal_pdf(st.session_state.appeal_letter, analysis, "GRO Appeal"))
    claim_ref_safe = (analysis.get("claim_reference") or "case").replace("/", "_")

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "📄 PDF Download karein",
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
        st.link_button("📧 Email bhejein (Sab theek hai, bhej do)", mailto_url, use_container_width=True)

    # CARD 3: Dedicated Ombudsman Escalation Draft
    st.markdown(
        f"<div class='card-muted'><h3>🏛️ Card 3: Ombudsman Escalation Draft</h3>"
        f"<p><i>Ye tab bhejein jab 15 din mein GRO jawab na de.</i> "
        f"Jurisdiction: <b>{html.escape(str(analysis.get('ombudsman_jurisdiction') or 'Local Ombudsman'))}</b></p></div>",
        unsafe_allow_html=True,
    )
    with st.expander("Ombudsman Escalation Draft dekhein", expanded=False):
        st.session_state.ombudsman_letter = st.text_area(
            "Ombudsman Letter",
            value=st.session_state.ombudsman_letter,
            height=200,
            label_visibility="collapsed",
        )
    live_omb_pdf = bytes(generate_ombudsman_pdf(st.session_state.ombudsman_letter, analysis))
    st.download_button(
        "📥 Ombudsman Escalation PDF Download",
        data=live_omb_pdf,
        file_name=f"ClaimVani_Ombudsman_Draft_{claim_ref_safe}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

    # CARD 4: Voice Summary
    st.markdown(
        f"<div class='card-box'><h3>🔊 Card 4: Voice Summary — Sunein Aur Confirm Karein</h3>"
        f"<p>{html.escape(st.session_state.voice_summary_text)}</p></div>",
        unsafe_allow_html=True,
    )
    if st.session_state.voice_summary_audio:
        st.audio(st.session_state.voice_summary_audio, format="audio/mp3")

    st.divider()
    if st.button("🔄 Naya Case Shuru Karein"):
        for k, v in DEFAULTS.items():
            st.session_state[k] = v
        st.rerun()
