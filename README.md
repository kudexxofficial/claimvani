# ClaimVani (क्लेम-वाणी)

**Voice-first AI web app that turns spoken Hinglish/regional insurance claim stories and rejection letter photos into formal IRDAI-grounded legal appeals — in under two minutes, with zero fees.**

Built for **Scaler × Wispr Flow: "India Runs on Voice"** (Theme: *Everyday access for all*).

---

## Why ClaimVani?

Every year in India, lakhs of families have valid health, motor, or life insurance claims rejected right when they need support most. Fighting back requires decoding dense English rejection letters (*"non-disclosure of pre-existing disease"*, *"proportionate deduction"*), finding the exact IRDAI regulation violated, and drafting a formal appeal to the **Grievance Redressal Officer (GRO)** or **Insurance Ombudsman**.

Most policyholders in Tier-2/3 cities and stressed families cannot write formal legal English—so they either pay out of pocket or lose 15–25% of their claim to middlemen.

**ClaimVani removes the English and paperwork barrier completely:** speak for 45 seconds in Hindi/Hinglish/regional language, snap a photo of the rejection letter, answer 1–3 quick checks, and get a ready-to-send appeal packet + 20-second voice summary in your own language.

---

## How It Works (6-Screen Flow)

1. **Landing:** Zero-login interface with a pulsing mic button, camera shortcut, language strip (`HI | EN | TA | TE | MR | GU | BN | KN`), and 3 one-click demo cases.
2. **Voice Recording:** Records mic audio or uploads `.wav`/`.mp3`/`.ogg`/`.m4a`. Transcribes code-switched Hinglish and regional speech via **Groq Whisper Large V3**, normalizes dialect variants (`aspataal` → `hospital`, `beema` → `insurance`), flags low-confidence noisy segments, and confirms the insurer against a closed list of 20 IRDAI-registered insurers.
3. **Photo Upload (Vision OCR):** Reads uploaded rejection letters (`JPG`, `PNG`, `PDF`, `WEBP`) using **Groq `qwen/qwen3.8-27b` Vision** (or Gemini Flash if configured, plus `pypdf` for text PDFs) and provides a crop guide if the image is blurry.
4. **Gap-Finder (Max 3 Questions):** Resolves voice-vs-document mismatches (e.g., claim amount difference) and asks only missing procedural facts (prior GRO email, days since rejection, policy continuity) with optional **🔊 voice playback**.
5. **Processing:** 3-step visual progress tracking IRDAI rule matching and document drafting.
6. **Actionable Output (4 Cards):**
   - **Insurer Ki Galti:** Plain-language explanation of the violated IRDAI rule.
   - **GRO Appeal Letter (PDF + Email):** Editable formal English appeal citing exact IRDAI regulations, pre-filled with the insurer's GRO email and one-tap `mailto:` send + `fpdf2` PDF download.
   - **Ombudsman Escalation Draft:** Separate draft addressed to the jurisdictional Insurance Ombudsman (with Consumer Forum `e-Jagriti` redirect if > 1 year has passed).
   - **Voice Summary:** ~20-second spoken audio confirmation in the user's language via `edge-tts`.

---

## Tech Stack (100% Free Tier)

| Layer | Technology |
|---|---|
| **Frontend** | Streamlit |
| **Speech-to-Text** | Groq API (`whisper-large-v3`) |
| **Vision OCR** | Groq (`qwen/qwen3.8-27b`) + `pypdf` *(optional Gemini Flash fallback)* |
| **Legal Reasoning** | Groq (`openai/gpt-oss-120b` / `qwen/qwen3.8-27b`) + deterministic rule-based fallback |
| **Text-to-Speech** | `edge-tts` (neural Indian voices: Hindi, Tamil, Telugu, Marathi, Gujarati, Bengali, Kannada, English-IN) |
| **PDF Generation** | `fpdf2` |

---

## IRDAI Knowledge Base & Insurer Directory

- **`data/irdai_rules.json`** — 5 structured regulatory playbooks:
  1. 5-Year Moratorium on Pre-Existing Disease Rejection (IRDAI Reg 8(3) / 2024 Master Circular)
  2. Mandatory 15-Day GRO Response Window (IRDAI Reg 25 / Ombudsman Rules 2017)
  3. Proportionate Deduction & Depreciation Limits
  4. Cashless Claim Denial at Network Hospitals (2024 Master Circular)
  5. Waiting Period Miscalculation on Ported/Renewed Policies
- **`data/insurer_gro.json`** — GRO emails, postal addresses, toll-free numbers, and Ombudsman jurisdictions for 20 major Indian insurers.
- **`data/insurance_vocab.json`** — Dialect mappings, Hindi number words, and priority insurance vocabulary.

---

## Run with Docker (One Command, No `.env` Required)

```bash
docker compose up --build
```
Then open **http://localhost:8501**. The app starts cleanly without API keys (all 3 built-in Demo Cases, IRDAI rule matching, appeal PDF generation, and regional voice playback work out of the box). For live voice transcription and photo OCR, optionally pass `GROQ_API_KEY` via `.env` or environment variables.

---

## Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/claimvani.git
cd claimvani

# 2. Create virtual environment & install dependencies
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# 3. Configure API key
cp .env.example .env
# Add your free GROQ_API_KEY (from https://console.groq.com/keys) in .env

# 4. Launch the app
streamlit run app.py
```

---

## Deploy Free on Streamlit Community Cloud

1. Push this repository to GitHub (`.env` is already excluded via `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → select your repository and `app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
4. Click **Deploy**.

---

## Project Structure

```text
├── app.py                     # 6-screen Streamlit web app
├── requirements.txt           # Python dependencies
├── .env.example               # Template for API keys
├── .streamlit/config.toml     # Theme & upload config
├── data/
│   ├── irdai_rules.json       # 5 IRDAI regulatory playbooks
│   ├── insurer_gro.json       # Top 20 Indian insurers' GRO contacts
│   └── insurance_vocab.json   # Dialect & insurance vocabulary
└── utils/
    ├── speech_to_text.py      # Groq Whisper V3 + language normalization
    ├── vision_ocr.py          # Groq Qwen3.8-27B Vision / Gemini / pypdf OCR
    ├── reasoning.py           # IRDAI rule matching, GRO/Ombudsman letters, summary
    ├── tts.py                 # edge-tts regional voice synthesis
    └── pdf_generator.py       # fpdf2 PDF builder
```
