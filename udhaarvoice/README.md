# UdhaarVoice

**Speak. Confirm. Trust your ledger.**

UdhaarVoice is a voice-first digital *udhaar* (credit) ledger built for kirana shop owners in Tier-2/3 Indian towns. Shopkeepers can speak naturally in English, Hindi, Tamil, Telugu, Kannada, Malayalam, or code-switched phrases (e.g., *"Suresh ku 240 rupees udhaar add pannunga"*), review a clear confirmation card, and commit validated entries to an append-only ledger.

---

## Key Features

- **Zero-Key Demo Mode**: Runs end-to-end out of the box with no API keys using `DemoSpeechProvider`, `RuleBasedParser` (multilingual keywords + spoken numbers + Indic digits), and browser Web Speech feedback.
- **Strict Confirmation & Safety**: Nothing is written to the database before explicit confirmation (button or spoken reply like *haan / yes / sari / avunu*). Supports inline corrections (*"nahi, 210 tha"*, *"change customer to Ravi"*, *"remove dal"*), high-amount double confirmation (`> ₹50,000`), overpayment confirmation, and duplicate protection via per-card `idempotency_key`.
- **Append-Only Accounting**: Balances are always computed from `CREDIT`, `PAYMENT`, and linked `REVERSAL` entries stored in integer **paise** (parsed with `Decimal`, formatted with Indian grouping such as `₹1,18,000`).
- **Multi-Shop & PIN Protected**: All records carry `shop_id`; shops are locked with salted PBKDF2-SHA256 PIN hashes.
- **Storage Backends + Backup/Restore**: Supports local SQLite (default dev/demo) and persistent PostgreSQL / Supabase via secrets, plus one-click CSV ZIP / SQLite backup & restore in **Settings**.
- **WhatsApp Click-to-Chat**: Previews itemized statements and polite reminders in 6 languages and generates `https://wa.me/<E.164>?text=...` links (**Open WhatsApp**). Official WhatsApp Business API integration is reserved as a future option.

---

## Project Structure

```text
udhaarvoice/
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
├── tests/
│   ├── conftest.py
│   ├── test_ledger.py
│   ├── test_parser.py
│   ├── test_resolver.py
│   └── test_whatsapp.py
├── app.py
├── database.py
├── ledger.py
├── utils.py
├── ai_parser.py
├── speech_service.py
├── tts_service.py
├── whatsapp_service.py
├── requirements.txt
└── README.md
```

---

## Local Setup & Run

1. **Create and activate a virtual environment** (from inside `udhaarvoice/`):
   ```bash
   cd udhaarvoice
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. **Install pinned dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app (Demo Mode — zero API keys needed)**:
   ```bash
   streamlit run app.py
   ```
   - On first launch in Demo Mode, **Lakshmi Kirana Store** is seeded with sample customers (including both `Suresh` and `Suresh Kumar` to demonstrate disambiguation).
   - Default demo shop PIN: `1234` (changeable in **Settings**).

4. **Run automated tests**:
   ```bash
   pytest tests -v
   ```

---

## Secrets Setup (Optional Real Providers)

Copy the example secrets file:
```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```
Edit `.streamlit/secrets.toml` (never commit this file):
- `[providers]`: Set `speech` (`"demo"`, `"sarvam"`, or `"openai"`), `llm` (`"rule_based"` or `"openai"`), and `tts` (`"browser"` or `"openai"`).
- `[api_keys]`: Provide `sarvam_api_key` and/or `openai_api_key` if using live cloud STT/LLM/TTS.
- `[limits]`: Adjust `sanity_limit_inr` (default `50000`) and `confidence_threshold` (default `0.7`).

If a live provider fails or lacks an API key, UdhaarVoice displays a safe non-secret message and falls back to `RuleBasedParser` / manual editing.

---

## Persistent Database Setup (Supabase / PostgreSQL)

Streamlit Community Cloud uses an ephemeral filesystem: local SQLite (`udhaarvoice.db`) will reset when the app sleeps or redeploys. For persistent cloud storage:

1. Create a free PostgreSQL database on [Supabase](https://supabase.com/) (or Neon / RDS).
2. Copy the PostgreSQL connection URI (use the Transaction/Session Pooler URI for IPv4 compatibility on Streamlit Cloud).
3. Add it to `.streamlit/secrets.toml` (or Streamlit Cloud Secrets):
   ```toml
   [database]
   url = "postgresql://postgres.<project>:<password>@aws-0-ap-south-1.pooler.supabase.com:6543/postgres"
   ```
4. Tables (`shops`, `customers`, `transactions`) are initialized automatically on startup.

---

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (ensure `.streamlit/secrets.toml` and `*.db` are gitignored).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repository, branch, and set **Main file path** to `udhaarvoice/app.py`.
4. Open **Advanced settings → Secrets** and paste the contents of `.streamlit/secrets.toml.example` with your `[database].url` and optional API keys.
5. Click **Deploy**.

---

## Privacy & DPDP-Act-Aware Design

- **Data Minimization**: Only shop name, customer name, optional phone number, and ledger entries are stored.
- **No Audio Storage**: Microphone audio from `st.audio_input` is processed strictly in memory (`BytesIO`), capped at ~15 seconds, and never saved to disk or database.
- **User-Initiated Messaging**: Customer reminders are never sent automatically; the shopkeeper previews every message and explicitly clicks **Open WhatsApp** to open Click-to-Chat.
- **Secret Hygiene**: API keys and database URLs are read only via `st.secrets` / environment variables and are never logged or rendered in the UI.

---

## Known Limitations

- **STT Accuracy in Noisy Shops & Regional Dialects**: Background street/shop noise and heavy regional accents can lower transcription confidence; UdhaarVoice gates transcripts below `0.7` confidence for manual review rather than auto-saving.
- **Demo-Mode Parser Coverage**: `RuleBasedParser` covers common English, Hindi, Tamil, Telugu, Kannada, Malayalam, and code-switched kirana patterns plus spoken numbers, but complex multi-sentence or unusual phrasing is best handled by enabling an `LLMProvider` (`openai`).
- **Browser TTS Availability**: Zero-key TTS uses the browser's `window.speechSynthesis` API; available Indian-language voices vary by OS/browser (Android Chrome typically has broad Indic voice support).
- **Ephemeral SQLite on Community Cloud**: Without a configured PostgreSQL `database.url`, Streamlit Cloud restarts clear local SQLite data—use **Settings → Download Backup** or connect Supabase/Postgres for production use.
