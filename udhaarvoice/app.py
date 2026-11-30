"""UdhaarVoice — Voice-first digital udhaar (credit) ledger for Indian kirana shops.

Tagline: "Speak. Confirm. Trust your ledger."
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import uuid
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from ai_parser import (
    LLMProvider,
    OpenAILLMProvider,
    ParsedIntent,
    RuleBasedParser,
    classify_confirmation_reply,
    parse_utterance_with_fallback,
)
from database import (
    Customer,
    LedgerRepository,
    Shop,
    Transaction,
    get_repository,
    hash_pin,
    now_ist_iso,
    seed_demo_data,
    verify_pin,
)
from ledger import (
    DEFAULT_SANITY_LIMIT_PAISE,
    DuplicateTransactionError,
    InvalidAmountError,
    LedgerError,
    LedgerService,
    OverpaymentConfirmationRequiredError,
    ReversalError,
    SanityLimitExceededError,
)
from speech_service import (
    DemoSpeechProvider,
    OpenAIWhisperProvider,
    SarvamSpeechProvider,
    SpeechProvider,
)
from tts_service import TTSService, build_spoken_confirmation
from utils import (
    SUPPORTED_LANGUAGES,
    format_inr,
    normalize_name,
    parse_rupees_to_paise,
    resolve_customer,
    t,
)
from whatsapp_service import (
    build_whatsapp_url,
    format_reminder_message,
    format_statement_message,
)

st.set_page_config(
    page_title="UdhaarVoice — Digital Kirana Ledger",
    page_icon="📒",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Secrets & Configuration Helpers (never log or display raw secrets)
# ---------------------------------------------------------------------------

def _get_secret(section: str, key: str, env_var: str | None = None, default: Any = "") -> Any:
    try:
        if section in st.secrets and key in st.secrets[section]:
            val = st.secrets[section][key]
            if val not in (None, ""):
                return val
    except Exception:
        pass
    if env_var:
        env_val = os.getenv(env_var)
        if env_val not in (None, ""):
            return env_val
    return default


def _inject_light_css() -> None:
    st.markdown(
        """
        <style>
        .uv-card {
            background: #FFFFFF;
            border: 1px solid #DCE5DC;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 3px rgba(27, 122, 67, 0.06);
        }
        .uv-confirm-card {
            background: #F4FBF6;
            border: 2px solid #1B7A43;
            border-radius: 16px;
            padding: 1.2rem;
            margin: 0.75rem 0;
        }
        .uv-chip {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            background: #E4F3EA;
            color: #155E34;
            margin-right: 0.4rem;
        }
        .uv-chip-warn {
            background: #FEF3C7;
            color: #92400E;
        }
        .uv-chip-rev {
            background: #FEE2E2;
            color: #991B1B;
        }
        .uv-big-balance {
            font-size: 1.85rem;
            font-weight: 700;
            color: #155E34;
        }
        .stButton > button {
            min-height: 46px;
            font-size: 1rem;
            border-radius: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def _init_repository() -> LedgerRepository:
    db_url = str(_get_secret("database", "url", "DATABASE_URL", "")).strip()
    sqlite_path = Path(os.getenv("UDHAARVOICE_DB_PATH", "udhaarvoice.db"))
    repo = get_repository(database_url=db_url or None, sqlite_path=sqlite_path)
    default_pin = str(_get_secret("auth", "default_pin", "SHOP_PIN", "1234")).strip() or "1234"
    # Seed demo data on first run when no external DB is configured
    if not db_url and not repo.list_shops():
        seed_demo_data(repo, normalize_fn=normalize_name, default_pin=default_pin)
    return repo


def _get_sanity_limit_paise() -> int:
    try:
        inr = int(_get_secret("limits", "sanity_limit_inr", "SANITY_LIMIT_INR", 50000))
        return max(100, inr * 100)
    except (TypeError, ValueError):
        return DEFAULT_SANITY_LIMIT_PAISE


def _get_confidence_threshold() -> float:
    try:
        val = float(_get_secret("limits", "confidence_threshold", "CONFIDENCE_THRESHOLD", 0.7))
        return min(0.95, max(0.1, val))
    except (TypeError, ValueError):
        return 0.7


def _build_speech_provider(choice: str) -> SpeechProvider:
    openai_key = str(_get_secret("api_keys", "openai_api_key", "OPENAI_API_KEY", "")).strip()
    sarvam_key = str(_get_secret("api_keys", "sarvam_api_key", "SARVAM_API_KEY", "")).strip()
    if choice == "sarvam" and sarvam_key:
        return SarvamSpeechProvider(api_key=sarvam_key)
    if choice == "openai" and openai_key:
        return OpenAIWhisperProvider(api_key=openai_key)
    return DemoSpeechProvider()


def _build_llm_provider(choice: str) -> LLMProvider:
    openai_key = str(_get_secret("api_keys", "openai_api_key", "OPENAI_API_KEY", "")).strip()
    if choice == "openai" and openai_key:
        return OpenAILLMProvider(api_key=openai_key)
    return RuleBasedParser()


def _build_tts_service(choice: str) -> TTSService:
    openai_key = str(_get_secret("api_keys", "openai_api_key", "OPENAI_API_KEY", "")).strip()
    if choice == "openai" and openai_key:
        return TTSService(provider="openai", openai_api_key=openai_key)
    return TTSService(provider="browser")


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "authenticated_shop_id": None,
        "page": "Voice Assistant",
        "voice_state": "IDLE",
        "pending_action": None,
        "committed_keys": set(),
        "last_audio_digest": None,
        "last_speech_result": None,
        "last_parse_outcome": None,
        "last_success": None,
        "last_error": None,
        "speech_provider_choice": str(_get_secret("providers", "speech", "SPEECH_PROVIDER", "demo")),
        "llm_provider_choice": str(_get_secret("providers", "llm", "LLM_PROVIDER", "rule_based")),
        "tts_provider_choice": str(_get_secret("providers", "tts", "TTS_PROVIDER", "browser")),
        "selected_customer_id": None,
        "manual_prefill_intent": None,
        "voice_transcript_draft": "",
        "confirm_audio_digest": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_voice_flow() -> None:
    st.session_state.voice_state = "IDLE"
    st.session_state.pending_action = None
    st.session_state.last_speech_result = None
    st.session_state.last_parse_outcome = None
    st.session_state.last_success = None
    st.session_state.last_error = None
    st.session_state.voice_transcript_draft = ""
    st.session_state.confirm_audio_digest = None
    st.session_state.pop("manual_utterance_box", None)


def _speak_feedback(tts_service: TTSService, text: str, lang: str) -> None:
    tts_res = tts_service.synthesize(text, language=lang)
    st.info(f"🔊 {tts_res.text}")
    if tts_res.audio_bytes:
        st.audio(tts_res.audio_bytes, format=tts_res.mime_type or "audio/mp3", autoplay=True)
    else:
        # Lightweight Web Speech API playback (zero external keys, zero stored files)
        safe_text = json.dumps(tts_res.text)
        safe_lang = json.dumps(tts_res.language)
        components.html(
            f"""
            <script>
            (function() {{
                if ('speechSynthesis' in window) {{
                    try {{
                        window.speechSynthesis.cancel();
                        const u = new SpeechSynthesisUtterance({safe_text});
                        u.lang = {safe_lang};
                        u.rate = 0.96;
                        window.speechSynthesis.speak(u);
                    }} catch (e) {{}}
                }}
            }})();
            </script>
            """,
            height=0,
        )


# ---------------------------------------------------------------------------
# Shop PIN Lock Screen (Multi-Shop Support)
# ---------------------------------------------------------------------------

def _render_auth_gate(repo: LedgerRepository) -> Shop | None:
    shops = repo.list_shops()
    st.title("📒 UdhaarVoice")
    st.caption("Speak. Confirm. Trust your ledger.")

    tab_unlock, tab_create = st.tabs(["🔐 Unlock Shop", "🏪 Create New Shop"])

    with tab_unlock:
        if not shops:
            st.info("No shops found yet. Create your first shop in the next tab.")
        else:
            shop_options = {s.id: f"{s.name} ({SUPPORTED_LANGUAGES.get(s.language, s.language)})" for s in shops}
            chosen_id = st.selectbox(
                "Select Shop",
                options=list(shop_options.keys()),
                format_func=lambda sid: shop_options[sid],
                key="login_shop_select",
            )
            pin_input = st.text_input("Enter Shop PIN", type="password", max_chars=12, key="login_pin_input")
            if chosen_id == "shop_demo":
                st.caption("Demo shop default PIN: `1234` (change anytime in Settings).")
            if st.button("🔓 Unlock Ledger", type="primary", use_container_width=True):
                shop = repo.get_shop(chosen_id)
                if shop and verify_pin(pin_input, shop.pin_hash):
                    st.session_state.authenticated_shop_id = shop.id
                    _reset_voice_flow()
                    st.rerun()
                else:
                    st.error("Incorrect PIN. Please try again.")

    with tab_create:
        with st.form("create_shop_form"):
            new_name = st.text_input("Shop Name", placeholder="e.g. Sri Murugan Stores")
            new_lang = st.selectbox(
                "Default Language",
                options=list(SUPPORTED_LANGUAGES.keys()),
                format_func=lambda code: SUPPORTED_LANGUAGES[code],
            )
            new_pin = st.text_input("Set 4-6 digit Shop PIN", type="password", max_chars=12)
            confirm_pin = st.text_input("Confirm PIN", type="password", max_chars=12)
            submitted = st.form_submit_button("🏪 Create & Open Shop", type="primary", use_container_width=True)
            if submitted:
                if not new_name.strip():
                    st.error("Please enter a shop name.")
                elif len(new_pin.strip()) < 4:
                    st.error("PIN must be at least 4 characters.")
                elif new_pin != confirm_pin:
                    st.error("PINs do not match.")
                else:
                    created = repo.create_shop(
                        name=new_name.strip(),
                        pin_hash=hash_pin(new_pin),
                        language=new_lang,
                    )
                    st.session_state.authenticated_shop_id = created.id
                    _reset_voice_flow()
                    st.rerun()
    return None


# ---------------------------------------------------------------------------
# Voice Assistant State Machine Helpers
# ---------------------------------------------------------------------------

def _build_pending_from_parsed(
    shop: Shop,
    ledger: LedgerService,
    parsed: ParsedIntent,
    raw_transcript: str,
    source: str = "VOICE",
) -> dict[str, Any]:
    customers = ledger.repo.list_customers(shop.id)
    resolution = (
        resolve_customer(parsed.customer_name, customers)
        if parsed.customer_name
        else None
    )

    selected_cust: Customer | None = resolution.selected if resolution else None
    res_status = resolution.status if resolution else "NONE"
    res_matches = [
        {"id": m.customer.id, "name": m.customer.name, "score": m.score, "phone": m.customer.phone}
        for m in (resolution.matches if resolution else [])
    ]

    amount_paise: int | None = None
    if parsed.amount is not None:
        try:
            amount_paise = parse_rupees_to_paise(parsed.amount)
        except ValueError:
            amount_paise = None

    items = list(parsed.items)
    desc = ", ".join(items) if items else ("Credit entry" if parsed.intent == "ADD_CREDIT" else "Payment received")

    return {
        "idempotency_key": f"uv_{uuid.uuid4().hex}",
        "intent": parsed.intent,
        "customer_name_query": parsed.customer_name or "",
        "customer_id": selected_cust.id if selected_cust else None,
        "customer_name": selected_cust.name if selected_cust else (parsed.customer_name or ""),
        "resolution_status": res_status,
        "resolution_matches": res_matches,
        "amount_paise": amount_paise,
        "amount_inr_str": f"{parsed.amount}" if parsed.amount is not None else "",
        "items": items,
        "description": desc,
        "language": parsed.language or shop.language,
        "confidence": parsed.confidence,
        "raw_transcript": raw_transcript,
        "source": source,
        "confirm_high_amount": False,
        "confirm_overpayment": False,
        "target_txn_id": None,
        "correction": parsed.correction.model_dump() if parsed.correction else None,
    }


def _apply_pending_correction(
    shop: Shop,
    ledger: LedgerService,
    pending: dict[str, Any],
    field: str,
    new_value: Any,
) -> tuple[dict[str, Any], str]:
    """Mutate the unconfirmed pending object in memory and issue a fresh idempotency_key."""
    updated = dict(pending)
    updated["idempotency_key"] = f"uv_{uuid.uuid4().hex}"
    updated["confirm_high_amount"] = False
    updated["confirm_overpayment"] = False
    msg = "Updated pending entry."

    if field == "amount" and new_value is not None:
        paise = parse_rupees_to_paise(new_value)
        updated["amount_paise"] = paise
        rupees_dec = Decimal(paise) / Decimal("100")
        updated["amount_inr_str"] = f"{rupees_dec.normalize()}"
        msg = f"Amount updated to {format_inr(paise)}."
    elif field == "customer_name" and new_value:
        customers = ledger.repo.list_customers(shop.id)
        res = resolve_customer(str(new_value), customers)
        updated["customer_name_query"] = str(new_value)
        updated["resolution_status"] = res.status
        updated["resolution_matches"] = [
            {"id": m.customer.id, "name": m.customer.name, "score": m.score, "phone": m.customer.phone}
            for m in res.matches
        ]
        if res.selected:
            updated["customer_id"] = res.selected.id
            updated["customer_name"] = res.selected.name
        else:
            updated["customer_id"] = None
            updated["customer_name"] = str(new_value)
        msg = f"Customer changed to {updated['customer_name']}."
    elif field == "remove_item" and new_value:
        rem = str(new_value).strip().lower()
        items = [it for it in updated.get("items", []) if it.lower() != rem]
        updated["items"] = items
        updated["description"] = ", ".join(items) if items else "Credit entry"
        msg = f"Removed '{new_value}' from items."
    elif field == "intent" and new_value in ("ADD_CREDIT", "RECORD_PAYMENT"):
        updated["intent"] = new_value
        msg = f"Entry type changed to {'Credit (Udhaar)' if new_value == 'ADD_CREDIT' else 'Payment'}."
    elif field == "description" and new_value is not None:
        updated["description"] = str(new_value).strip()
        msg = "Description updated."

    return updated, msg


def _execute_pending_action(
    shop: Shop,
    ledger: LedgerService,
    pending: dict[str, Any],
) -> dict[str, Any]:
    """Commit the confirmed pending action via LedgerService only."""
    key = pending["idempotency_key"]
    if key in st.session_state.committed_keys:
        raise DuplicateTransactionError(key)

    intent = pending["intent"]
    customer_id = pending.get("customer_id")

    if intent == "ADD_CREDIT":
        if not customer_id:
            raise LedgerError("Please select or add a customer first.")
        if not pending.get("amount_paise"):
            raise InvalidAmountError("Please enter a valid positive amount.")
        amt_dec = Decimal(pending["amount_paise"]) / Decimal("100")
        txn = ledger.add_credit(
            shop_id=shop.id,
            customer_id=customer_id,
            amount=amt_dec,
            description=pending.get("description") or "Credit",
            idempotency_key=key,
            source=pending.get("source", "VOICE"),
            raw_transcript=pending.get("raw_transcript"),
            confirm_high_amount=bool(pending.get("confirm_high_amount")),
        )
        st.session_state.committed_keys.add(key)
        new_bal = ledger.get_customer_balance_paise(shop.id, customer_id)
        spoken = build_spoken_confirmation(
            "CREDIT", pending["customer_name"], txn.amount_paise, new_bal, shop.language
        )
        return {"kind": "TXN", "txn": txn, "new_balance_paise": new_bal, "spoken": spoken, "customer_id": customer_id}

    if intent == "RECORD_PAYMENT":
        if not customer_id:
            raise LedgerError("Please select or add a customer first.")
        if not pending.get("amount_paise"):
            raise InvalidAmountError("Please enter a valid positive amount.")
        amt_dec = Decimal(pending["amount_paise"]) / Decimal("100")
        txn = ledger.record_payment(
            shop_id=shop.id,
            customer_id=customer_id,
            amount=amt_dec,
            description=pending.get("description") or "Payment received",
            idempotency_key=key,
            source=pending.get("source", "VOICE"),
            raw_transcript=pending.get("raw_transcript"),
            confirm_high_amount=bool(pending.get("confirm_high_amount")),
            confirm_overpayment=bool(pending.get("confirm_overpayment")),
        )
        st.session_state.committed_keys.add(key)
        new_bal = ledger.get_customer_balance_paise(shop.id, customer_id)
        spoken = build_spoken_confirmation(
            "PAYMENT", pending["customer_name"], txn.amount_paise, new_bal, shop.language
        )
        return {"kind": "TXN", "txn": txn, "new_balance_paise": new_bal, "spoken": spoken, "customer_id": customer_id}

    if intent == "CORRECT_TRANSACTION":
        target_txn_id = pending.get("target_txn_id")
        if not target_txn_id:
            raise ReversalError("Select a saved transaction to reverse & correct.")
        new_amt = (
            Decimal(pending["amount_paise"]) / Decimal("100")
            if pending.get("amount_paise")
            else None
        )
        rev_txn, new_txn = ledger.reverse_and_correct(
            shop_id=shop.id,
            original_txn_id=target_txn_id,
            idempotency_key=key,
            new_amount=new_amt,
            new_description=pending.get("description"),
            reason="Voice/Manual correction",
            source=pending.get("source", "VOICE"),
            raw_transcript=pending.get("raw_transcript"),
            confirm_high_amount=bool(pending.get("confirm_high_amount")),
            confirm_overpayment=bool(pending.get("confirm_overpayment")),
        )
        st.session_state.committed_keys.add(key)
        cid = (new_txn or rev_txn).customer_id
        new_bal = ledger.get_customer_balance_paise(shop.id, cid)
        spoken = build_spoken_confirmation("REVERSAL", pending["customer_name"], None, new_bal, shop.language)
        return {
            "kind": "REVERSAL",
            "txn": new_txn or rev_txn,
            "reversal_txn": rev_txn,
            "new_balance_paise": new_bal,
            "spoken": spoken,
            "customer_id": cid,
        }

    if intent == "SEND_REMINDER":
        if not customer_id:
            raise LedgerError("Please select a customer to prepare a WhatsApp reminder.")
        cust = ledger.repo.get_customer(shop.id, customer_id)
        if not cust:
            raise LedgerError("Customer not found.")
        bal = ledger.get_customer_balance_paise(shop.id, customer_id)
        msg = format_reminder_message(shop.name, cust.name, bal, language=pending.get("language", shop.language))
        wa_url = build_whatsapp_url(msg, phone=cust.phone)
        st.session_state.committed_keys.add(key)
        return {
            "kind": "WHATSAPP",
            "customer": cust,
            "balance_paise": bal,
            "message": msg,
            "wa_url": wa_url,
            "spoken": f"WhatsApp reminder ready for {cust.name}. Balance is {format_inr(bal)}.",
        }

    if intent == "CHECK_BALANCE":
        if not customer_id:
            raise LedgerError("Please select a customer.")
        bal = ledger.get_customer_balance_paise(shop.id, customer_id)
        spoken = build_spoken_confirmation("BALANCE", pending["customer_name"], None, bal, shop.language)
        return {"kind": "BALANCE", "customer_id": customer_id, "customer_name": pending["customer_name"], "balance_paise": bal, "spoken": spoken}

    if intent == "GET_HISTORY":
        if not customer_id:
            raise LedgerError("Please select a customer.")
        txns = ledger.repo.list_transactions(shop.id, customer_id=customer_id)
        rev_ids = ledger.repo.get_reversed_txn_ids(shop.id)
        bal = ledger.get_customer_balance_paise(shop.id, customer_id)
        return {"kind": "HISTORY", "customer_name": pending["customer_name"], "txns": list(reversed(txns[-8:])), "reversed_ids": rev_ids, "balance_paise": bal, "spoken": f"Showing recent entries for {pending['customer_name']}. Balance {format_inr(bal)}."}

    if intent == "LIST_CUSTOMERS":
        summary = ledger.get_dashboard_summary(shop.id)
        return {"kind": "LIST_CUSTOMERS", "top_outstanding": summary["top_outstanding"], "customer_count": summary["customer_count"], "spoken": f"You have {summary['customer_count']} customers. Total outstanding is {format_inr(summary['total_outstanding_paise'])}."}

    raise LedgerError("Could not understand intent. Please re-speak or edit the entry.")


def _process_transcript_to_confirmation(
    shop: Shop,
    ledger: LedgerService,
    transcript: str,
    speech_conf: float = 1.0,
    source: str = "VOICE",
) -> None:
    conf_threshold = _get_confidence_threshold()
    if speech_conf < conf_threshold:
        st.session_state.voice_transcript_draft = transcript
        st.session_state.last_error = (
            f"Low speech confidence ({speech_conf:.0%} < {conf_threshold:.0%}). "
            "Please re-speak clearly or edit the text below before continuing."
        )
        st.session_state.voice_state = "ERROR"
        return

    customers = ledger.repo.list_customers(shop.id)
    llm_provider = _build_llm_provider(st.session_state.llm_provider_choice)
    outcome = parse_utterance_with_fallback(
        transcript=transcript,
        primary_provider=llm_provider,
        context={"customer_names": [c.name for c in customers], "pending_active": False},
    )
    st.session_state.last_parse_outcome = outcome

    parsed = outcome.parsed
    effective_conf = min(speech_conf, parsed.confidence)
    if parsed.intent == "UNKNOWN" or parsed.needs_clarification or effective_conf < conf_threshold:
        st.session_state.voice_transcript_draft = transcript
        st.session_state.last_error = (
            f"I heard: \"{transcript}\" (confidence {effective_conf:.0%}). "
            "Please re-speak or edit the text so nothing is guessed."
        )
        st.session_state.voice_state = "ERROR"
        return

    pending = _build_pending_from_parsed(shop, ledger, parsed, transcript, source=source)

    # Read-only queries can show results immediately without writing anything
    if parsed.intent in ("CHECK_BALANCE", "GET_HISTORY", "LIST_CUSTOMERS"):
        if parsed.intent == "LIST_CUSTOMERS" or pending.get("customer_id"):
            res = _execute_pending_action(shop, ledger, pending)
            st.session_state.last_success = res
            st.session_state.voice_state = "SUCCESS"
            return

    st.session_state.pending_action = pending
    st.session_state.voice_state = "CONFIRMATION"


# ---------------------------------------------------------------------------
# Page Renderers
# ---------------------------------------------------------------------------

def _render_voice_assistant(shop: Shop, ledger: LedgerService) -> None:
    lang = shop.language
    tts_service = _build_tts_service(st.session_state.tts_provider_choice)
    speech_provider = _build_speech_provider(st.session_state.speech_provider_choice)
    llm_provider = _build_llm_provider(st.session_state.llm_provider_choice)

    st.header(f"🎙️ {t('nav_voice', lang)}")
    st.caption(f"{shop.name} • {t('app_tagline', lang)}")

    # Mode indicator pill
    is_demo_stt = isinstance(speech_provider, DemoSpeechProvider)
    is_demo_llm = isinstance(llm_provider, RuleBasedParser)
    mode_label = "Demo Mode" if (is_demo_stt and is_demo_llm) else "Hybrid / Live API"
    st.markdown(
        f'<span class="uv-chip">{mode_label}</span>'
        f'<span class="uv-chip">STT: {speech_provider.name}</span>'
        f'<span class="uv-chip">Parser: {llm_provider.name}</span>'
        f'<span class="uv-chip">State: {st.session_state.voice_state}</span>',
        unsafe_allow_html=True,
    )
    if st.session_state.speech_provider_choice != "demo" and is_demo_stt:
        st.info("Selected live STT provider has no API key in Secrets — using DemoSpeechProvider fallback.")
    if st.session_state.llm_provider_choice != "rule_based" and is_demo_llm:
        st.info("Selected LLM provider has no API key in Secrets — using RuleBasedParser fallback.")

    state = st.session_state.voice_state

    # ---- IDLE / LISTENING ----
    if state in ("IDLE", "LISTENING"):
        with st.container(border=True):
            st.subheader("🎤 Speak your entry")
            audio_val = st.audio_input(t("tap_to_speak", lang), sample_rate=16000, key="main_mic_input")
            if audio_val is not None:
                audio_bytes = audio_val.getvalue()
                digest = hashlib.sha256(audio_bytes).hexdigest()
                if digest != st.session_state.last_audio_digest:
                    st.session_state.last_audio_digest = digest
                    st.session_state.voice_state = "PROCESSING"
                    speech_res = speech_provider.transcribe(audio_bytes, language_hint=lang)
                    st.session_state.last_speech_result = speech_res
                    if speech_res.error or not speech_res.text:
                        st.session_state.last_error = speech_res.error or "No speech detected. Try again or type below."
                        st.session_state.voice_state = "ERROR"
                    else:
                        _process_transcript_to_confirmation(
                            shop, ledger, speech_res.text, speech_conf=speech_res.confidence, source="VOICE"
                        )
                    st.rerun()

        with st.container(border=True):
            st.subheader("💬 Quick Voice Simulator & Manual Transcript")
            st.caption("Tap a sample phrase (works in Demo Mode with zero API keys) or type/speak in any of the 6 languages.")
            samples = [
                "Suresh ku 240 rupees udhaar add pannunga",
                "Ravi Sharma ne 500 rupees jama kiya",
                "Suresh ka balance kitna hai",
                "Send reminder to Suresh",
            ]
            cols = st.columns(2)
            for idx, phrase in enumerate(samples):
                if cols[idx % 2].button(f"🗣️ \"{phrase}\"", key=f"sample_{idx}", use_container_width=True):
                    _process_transcript_to_confirmation(shop, ledger, phrase, speech_conf=0.95, source="VOICE")
                    st.rerun()

            draft = st.text_input(
                "Or type / edit spoken utterance:",
                value=st.session_state.voice_transcript_draft,
                placeholder="e.g. Suresh ko do sau chalis udhaar likho, rice aur dal",
                key="manual_utterance_box",
            )
            if st.button("➡️ Understand & Preview", type="primary", use_container_width=True):
                if not draft.strip():
                    st.warning("Please speak or enter a phrase first.")
                else:
                    st.session_state.voice_transcript_draft = draft.strip()
                    _process_transcript_to_confirmation(shop, ledger, draft.strip(), speech_conf=0.95, source="VOICE")
                    st.rerun()

    # ---- CONFIRMATION ----
    elif state == "CONFIRMATION" and st.session_state.pending_action:
        pending = st.session_state.pending_action
        key = pending["idempotency_key"]
        is_committed = key in st.session_state.committed_keys

        if st.session_state.last_parse_outcome and st.session_state.last_parse_outcome.fallback_used:
            st.warning(st.session_state.last_parse_outcome.error_message or "Used RuleBasedParser fallback.")

        st.markdown('<div class="uv-confirm-card">', unsafe_allow_html=True)
        st.subheader("📝 Confirm Before Saving")
        st.caption(f"Nothing is saved yet • Confirmation ID: `{key[:12]}`")

        intent_labels = {
            "ADD_CREDIT": "➕ Add Udhaar (Credit)",
            "RECORD_PAYMENT": "💵 Record Payment",
            "CORRECT_TRANSACTION": "🔄 Reverse & Correct Entry",
            "SEND_REMINDER": "📲 Prepare WhatsApp Reminder",
            "CHECK_BALANCE": "📊 Check Balance",
            "GET_HISTORY": "📜 View History",
        }
        st.markdown(f"**Action:** {intent_labels.get(pending['intent'], pending['intent'])}")
        if pending.get("raw_transcript"):
            st.caption(f"Heard: “{pending['raw_transcript']}” ({pending['language'].upper()}, conf {pending['confidence']:.0%})")

        # Step A: Customer disambiguation or inline Add Customer
        customers = ledger.repo.list_customers(shop.id)
        if not pending.get("customer_id"):
            st.warning(
                f"Customer \"{pending.get('customer_name_query') or 'Unknown'}\" needs confirmation."
            )
            matches = pending.get("resolution_matches") or []
            if matches:
                opts = {m["id"]: f"{m['name']} (match {m['score']:.0%})" for m in matches}
                chosen = st.radio(
                    "Multiple or fuzzy matches found — select customer:",
                    options=list(opts.keys()),
                    format_func=lambda cid: opts[cid],
                    key=f"pick_cust_{key}",
                )
                if st.button("✅ Select Customer", key=f"btn_pick_cust_{key}"):
                    c_obj = ledger.repo.get_customer(shop.id, chosen)
                    if c_obj:
                        pending["customer_id"] = c_obj.id
                        pending["customer_name"] = c_obj.name
                        pending["resolution_status"] = "EXACT"
                        st.session_state.pending_action = pending
                        st.rerun()

            with st.expander("➕ Add new customer right here", expanded=(len(matches) == 0)):
                new_cname = st.text_input(
                    "Customer Name",
                    value=pending.get("customer_name_query") or "",
                    key=f"new_cname_{key}",
                )
                new_cphone = st.text_input("Phone (optional)", placeholder="+91 9876543210", key=f"new_cphone_{key}")
                if st.button("Save New Customer & Attach", key=f"btn_add_cust_{key}"):
                    if not new_cname.strip():
                        st.error("Customer name cannot be empty.")
                    else:
                        created_c = ledger.add_customer(shop.id, new_cname.strip(), new_cphone.strip() or None)
                        pending["customer_id"] = created_c.id
                        pending["customer_name"] = created_c.name
                        pending["resolution_status"] = "EXACT"
                        st.session_state.pending_action = pending
                        st.rerun()
        else:
            cust_bal = ledger.get_customer_balance_paise(shop.id, pending["customer_id"])
            c1, c2 = st.columns([2, 1])
            c1.markdown(f"**Customer:** {pending['customer_name']}  \nCurrent Balance: **{format_inr(cust_bal)}**")
            if len(customers) > 1:
                with c2.popover("Change Customer"):
                    other_opts = {c.id: c.name for c in customers}
                    sel_other = st.selectbox(
                        "Switch to",
                        options=list(other_opts.keys()),
                        format_func=lambda cid: other_opts[cid],
                        key=f"switch_cust_{key}",
                    )
                    if st.button("Apply", key=f"apply_switch_{key}"):
                        c_obj = ledger.repo.get_customer(shop.id, sel_other)
                        if c_obj:
                            pending, _ = _apply_pending_correction(shop, ledger, pending, "customer_name", c_obj.name)
                            pending["customer_id"] = c_obj.id
                            pending["customer_name"] = c_obj.name
                            st.session_state.pending_action = pending
                            st.rerun()

        # If reversing a saved transaction, let shopkeeper pick which entry
        if pending["intent"] == "CORRECT_TRANSACTION" and pending.get("customer_id"):
            cust_txns = ledger.repo.list_transactions(shop.id, customer_id=pending["customer_id"])
            rev_ids = ledger.repo.get_reversed_txn_ids(shop.id)
            active_txns = [t_row for t_row in reversed(cust_txns) if t_row.type != "REVERSAL" and t_row.id not in rev_ids]
            if not active_txns:
                st.info("No active transactions found for this customer to reverse.")
            else:
                txn_map = {
                    tx.id: f"{tx.created_at[:10]} | {tx.type} | {format_inr(tx.amount_paise)} | {tx.description}"
                    for tx in active_txns[:10]
                }
                chosen_tid = st.selectbox(
                    "Transaction to Reverse & Replace",
                    options=list(txn_map.keys()),
                    format_func=lambda tid: txn_map[tid],
                    key=f"rev_pick_{key}",
                )
                pending["target_txn_id"] = chosen_tid

        # Step B: Amount & Description preview + inline quick edits
        if pending["intent"] in ("ADD_CREDIT", "RECORD_PAYMENT", "CORRECT_TRANSACTION"):
            col_a, col_b = st.columns(2)
            amt_paise = pending.get("amount_paise")
            col_a.metric("Amount", format_inr(amt_paise) if amt_paise else "Not set")
            if pending.get("customer_id") and amt_paise:
                cur_bal = ledger.get_customer_balance_paise(shop.id, pending["customer_id"])
                proj = cur_bal + amt_paise if pending["intent"] == "ADD_CREDIT" else cur_bal - amt_paise
                col_b.metric("Projected Balance", format_inr(proj))

            st.markdown(f"**Items / Note:** {pending.get('description') or '—'}")

            # Extra safety confirmations (Sanity limit & Overpayment)
            if amt_paise and amt_paise > ledger.sanity_limit_paise:
                st.warning(
                    f"⚠️ High amount alert: {format_inr(amt_paise)} exceeds limit {format_inr(ledger.sanity_limit_paise)}."
                )
                pending["confirm_high_amount"] = st.checkbox(
                    f"I explicitly confirm saving {format_inr(amt_paise)}",
                    value=bool(pending.get("confirm_high_amount")),
                    key=f"chk_high_{key}",
                )

            if pending["intent"] == "RECORD_PAYMENT" and pending.get("customer_id") and amt_paise:
                cur_bal = ledger.get_customer_balance_paise(shop.id, pending["customer_id"])
                if amt_paise > cur_bal:
                    st.warning(
                        f"⚠️ Overpayment: payment {format_inr(amt_paise)} is greater than outstanding {format_inr(cur_bal)}."
                    )
                    pending["confirm_overpayment"] = st.checkbox(
                        "I explicitly confirm recording this overpayment",
                        value=bool(pending.get("confirm_overpayment")),
                        key=f"chk_over_{key}",
                    )

        st.markdown("</div>", unsafe_allow_html=True)

        # Step C: Inline button edits
        with st.expander("✏️ Edit pending details directly"):
            e1, e2 = st.columns(2)
            edit_amt = e1.text_input("Edit Amount (₹)", value=pending.get("amount_inr_str", ""), key=f"edit_amt_{key}")
            edit_desc = e2.text_input("Edit Description", value=pending.get("description", ""), key=f"edit_desc_{key}")
            if st.button("Apply Edits to Card", key=f"apply_edits_{key}"):
                try:
                    updated = dict(pending)
                    if edit_amt.strip():
                        updated, _ = _apply_pending_correction(shop, ledger, updated, "amount", edit_amt.strip())
                    updated, _ = _apply_pending_correction(shop, ledger, updated, "description", edit_desc)
                    st.session_state.pending_action = updated
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        # Step D: Spoken or typed reply ("haan" / "sari" / "nahi, 210 tha" / "change customer to Ravi" / "remove dal")
        with st.container(border=True):
            st.markdown("**🗣️ Confirm or Correct by Voice / Text**")
            st.caption("Say or type: `haan` / `yes` / `sari` / `avunu` to confirm — OR `nahi, 210 tha`, `change customer to Ravi`, `remove dal`")
            reply_audio = st.audio_input("Speak reply (confirm or correct)", sample_rate=16000, key=f"reply_mic_{key}")
            reply_text_in = st.text_input("Or type confirmation / correction reply:", key=f"reply_txt_{key}")

            spoken_reply_to_process: str | None = None
            if reply_audio is not None:
                ab = reply_audio.getvalue()
                ad = hashlib.sha256(ab).hexdigest()
                if ad != st.session_state.confirm_audio_digest:
                    st.session_state.confirm_audio_digest = ad
                    sr = speech_provider.transcribe(ab, language_hint=lang)
                    if sr.text:
                        spoken_reply_to_process = sr.text
                    elif sr.error:
                        st.warning(sr.error)

            if st.button("💬 Submit Reply", key=f"btn_reply_{key}") and reply_text_in.strip():
                spoken_reply_to_process = reply_text_in.strip()

            if spoken_reply_to_process:
                action_kind, corr = classify_confirmation_reply(spoken_reply_to_process)
                if action_kind == "CONFIRM":
                    try:
                        res = _execute_pending_action(shop, ledger, pending)
                        st.session_state.last_success = res
                        st.session_state.pending_action = None
                        st.session_state.voice_state = "SUCCESS"
                        st.rerun()
                    except (SanityLimitExceededError, OverpaymentConfirmationRequiredError, LedgerError) as exc:
                        st.error(str(exc))
                elif action_kind == "CANCEL":
                    _reset_voice_flow()
                    st.rerun()
                elif action_kind == "CORRECTION" and corr is not None:
                    try:
                        updated, msg = _apply_pending_correction(
                            shop, ledger, pending, corr.field, corr.new_value
                        )
                        st.session_state.pending_action = updated
                        st.info(msg)
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))
                else:
                    st.warning(f"Didn't recognize reply \"{spoken_reply_to_process}\". Try 'haan' / 'yes' or 'nahi, 210 tha'.")

        # Step E: Primary Action Buttons (disabled once committed)
        b1, b2, b3 = st.columns([2, 1, 1])
        can_commit = bool(pending.get("customer_id")) and not is_committed
        if pending["intent"] in ("ADD_CREDIT", "RECORD_PAYMENT"):
            can_commit = can_commit and bool(pending.get("amount_paise"))
        if pending["intent"] == "CORRECT_TRANSACTION":
            can_commit = can_commit and bool(pending.get("target_txn_id"))

        if b1.button(
            f"✅ {t('confirm_save', lang)}",
            type="primary",
            disabled=not can_commit,
            use_container_width=True,
            key=f"commit_btn_{key}",
        ):
            try:
                res = _execute_pending_action(shop, ledger, pending)
                st.session_state.last_success = res
                st.session_state.pending_action = None
                st.session_state.voice_state = "SUCCESS"
                st.rerun()
            except (SanityLimitExceededError, OverpaymentConfirmationRequiredError, DuplicateTransactionError, LedgerError) as exc:
                st.error(str(exc))

        if b2.button(f"🔄 {t('retry', lang)}", use_container_width=True, key=f"retry_btn_{key}"):
            st.session_state.voice_transcript_draft = pending.get("raw_transcript", "")
            st.session_state.pending_action = None
            st.session_state.voice_state = "IDLE"
            st.rerun()

        if b3.button(f"❌ {t('cancel', lang)}", use_container_width=True, key=f"cancel_btn_{key}"):
            _reset_voice_flow()
            st.rerun()

    # ---- SUCCESS ----
    elif state == "SUCCESS" and st.session_state.last_success:
        res = st.session_state.last_success
        st.success("✅ Action completed!")
        if res.get("spoken"):
            _speak_feedback(tts_service, res["spoken"], shop.language)

        kind = res.get("kind")
        if kind in ("TXN", "REVERSAL"):
            txn: Transaction = res["txn"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Type", txn.type)
            c2.metric("Amount", format_inr(txn.amount_paise))
            c3.metric("Updated Balance", format_inr(res["new_balance_paise"]))
        elif kind == "BALANCE":
            st.metric(f"{res['customer_name']} Balance", format_inr(res["balance_paise"]))
        elif kind == "WHATSAPP":
            st.text_area("WhatsApp Reminder Preview", value=res["message"], height=120, disabled=True)
            st.link_button(f"📲 {t('open_whatsapp', lang)}", res["wa_url"], type="primary", use_container_width=True)
        elif kind == "HISTORY":
            st.metric(f"{res['customer_name']} Balance", format_inr(res["balance_paise"]))
            for row in res["txns"]:
                badge = " (REVERSED)" if row.id in res["reversed_ids"] else ""
                st.write(f"• **{row.created_at[:16]}** — `{row.type}` {format_inr(row.amount_paise)} — {row.description}{badge}")
        elif kind == "LIST_CUSTOMERS":
            for item in res["top_outstanding"]:
                st.write(f"• **{item['customer'].name}**: {format_inr(item['balance_paise'])}")

        if st.button("🎤 New Voice Entry", type="primary", use_container_width=True):
            _reset_voice_flow()
            st.rerun()

    # ---- ERROR ----
    elif state == "ERROR":
        st.error(st.session_state.last_error or "Could not process voice input.")
        edited = st.text_input(
            "Edit or type what you wanted to record:",
            value=st.session_state.voice_transcript_draft,
            key="error_edit_input",
        )
        c1, c2, c3 = st.columns(3)
        if c1.button("➡️ Try Edited Text", type="primary", use_container_width=True):
            if edited.strip():
                st.session_state.voice_transcript_draft = edited.strip()
                _process_transcript_to_confirmation(shop, ledger, edited.strip(), speech_conf=0.95, source="VOICE")
                st.rerun()
        if c2.button(f"🔄 {t('retry', lang)}", use_container_width=True):
            st.session_state.voice_state = "IDLE"
            st.session_state.last_error = None
            st.rerun()
        if c3.button(f"❌ {t('cancel', lang)}", use_container_width=True):
            _reset_voice_flow()
            st.rerun()


def _render_dashboard(shop: Shop, ledger: LedgerService) -> None:
    lang = shop.language
    st.header(f"📊 {t('nav_dashboard', lang)}")
    summary = ledger.get_dashboard_summary(shop.id)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(t("total_outstanding", lang), format_inr(summary["total_outstanding_paise"]))
    m2.metric(t("credit_today", lang), format_inr(summary["credit_today_paise"]))
    m3.metric(t("payments_today", lang), format_inr(summary["payments_today_paise"]))
    m4.metric(t("nav_customers", lang), summary["customer_count"])

    st.subheader("⚡ Quick Actions")
    qa_cols = st.columns(3)
    if qa_cols[0].button("➕ Add Udhaar", use_container_width=True):
        st.session_state.manual_prefill_intent = "ADD_CREDIT"
        st.session_state.page = "Voice Assistant"
        _reset_voice_flow()
        st.session_state.voice_transcript_draft = "Suresh ku 150 rupees udhaar add pannunga"
        st.rerun()
    if qa_cols[1].button("💵 Record Payment", use_container_width=True):
        st.session_state.manual_prefill_intent = "RECORD_PAYMENT"
        st.session_state.page = "Voice Assistant"
        _reset_voice_flow()
        st.session_state.voice_transcript_draft = "Suresh ne 200 rupees jama kiya"
        st.rerun()
    if qa_cols[2].button("🔍 Check Balance", use_container_width=True):
        st.session_state.page = "Voice Assistant"
        _reset_voice_flow()
        st.session_state.voice_transcript_draft = "Suresh ka balance kitna hai"
        st.rerun()

    qa_cols2 = st.columns(3)
    if qa_cols2[0].button("👥 Customers", use_container_width=True):
        st.session_state.page = "Customers"
        st.rerun()
    if qa_cols2[1].button("📜 History / Ledger", use_container_width=True):
        st.session_state.page = "Ledger"
        st.rerun()
    if qa_cols2[2].button("📲 Send Statement", use_container_width=True):
        st.session_state.page = "Statements"
        st.rerun()

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("🏆 Top Outstanding Customers")
        if not summary["top_outstanding"]:
            st.info("No pending customer dues.")
        else:
            for item in summary["top_outstanding"][:6]:
                c: Customer = item["customer"]
                c_btn, c_val = st.columns([2, 1])
                if c_btn.button(f"👤 {c.name}", key=f"dash_cust_{c.id}", use_container_width=True):
                    st.session_state.selected_customer_id = c.id
                    st.session_state.page = "Customers"
                    st.rerun()
                c_val.markdown(f"**{format_inr(item['balance_paise'])}**")

    with col_right:
        st.subheader("🕒 Recent Transactions")
        if not summary["recent_transactions"]:
            st.info("No transactions yet.")
        else:
            for entry in summary["recent_transactions"][:8]:
                txn: Transaction = entry["txn"]
                rev_tag = " `REVERSED`" if entry["is_reversed"] else ""
                icon = "➕" if txn.type == "CREDIT" else ("💵" if txn.type == "PAYMENT" else "🔄")
                st.write(
                    f"{icon} **{entry['customer_name']}** — {format_inr(txn.amount_paise)} "
                    f"({txn.type}{rev_tag}) • {txn.created_at[:10]}"
                )


def _render_customers(shop: Shop, ledger: LedgerService) -> None:
    lang = shop.language
    st.header(f"👥 {t('nav_customers', lang)}")

    with st.expander("➕ Add New Customer"):
        with st.form("add_cust_page_form"):
            cname = st.text_input("Customer Name*")
            cphone = st.text_input("Phone (optional)", placeholder="+91 9876543210")
            if st.form_submit_button("Save Customer", type="primary"):
                try:
                    c = ledger.add_customer(shop.id, cname, cphone or None)
                    st.success(f"Added {c.name}")
                    st.rerun()
                except LedgerError as exc:
                    st.error(str(exc))

    customers = ledger.repo.list_customers(shop.id)
    balances = ledger.get_all_customer_balances(shop.id)

    s1, s2 = st.columns([2, 1])
    search_q = s1.text_input("🔎 Search customer by name or phone", "").strip().lower()
    sort_by = s2.selectbox("Sort by", ["Highest Outstanding", "Name (A-Z)"])

    filtered = [
        c for c in customers
        if not search_q or search_q in c.name.lower() or search_q in c.name_normalized or (c.phone and search_q in c.phone)
    ]
    if sort_by == "Highest Outstanding":
        filtered.sort(key=lambda c: (-balances.get(c.id, 0), c.name.lower()))
    else:
        filtered.sort(key=lambda c: c.name.lower())

    if not filtered:
        st.info("No matching customers.")
        return

    for c in filtered:
        bal = balances.get(c.id, 0)
        with st.container(border=True):
            col1, col2, col3 = st.columns([2, 1, 1])
            col1.markdown(f"**{c.name}**  \n📞 {c.phone or 'No phone'}")
            col2.markdown(f"**{format_inr(bal)}**")
            if col3.button("Open Profile", key=f"open_prof_{c.id}", use_container_width=True):
                st.session_state.selected_customer_id = c.id

    if st.session_state.selected_customer_id:
        sel = ledger.repo.get_customer(shop.id, st.session_state.selected_customer_id)
        if sel:
            st.divider()
            st.subheader(f"👤 Profile: {sel.name}")
            bal = ledger.get_customer_balance_paise(shop.id, sel.id)
            st.metric("Current Balance", format_inr(bal))

            with st.expander("✏️ Edit Customer Details"):
                with st.form(f"edit_cust_{sel.id}"):
                    en = st.text_input("Name", value=sel.name)
                    ep = st.text_input("Phone", value=sel.phone or "")
                    if st.form_submit_button("Update"):
                        try:
                            ledger.update_customer(shop.id, sel.id, en, ep)
                            st.success("Customer updated.")
                            st.rerun()
                        except LedgerError as exc:
                            st.error(str(exc))

            # Quick manual entry with explicit confirmation step
            with st.expander("➕ Manual Entry (creates Confirmation Card)"):
                m_type = st.radio("Type", ["ADD_CREDIT", "RECORD_PAYMENT"], format_func=lambda x: "Credit (Udhaar)" if x == "ADD_CREDIT" else "Payment", horizontal=True)
                m_amt = st.text_input("Amount (₹)", key=f"man_amt_{sel.id}")
                m_desc = st.text_input("Description", key=f"man_desc_{sel.id}")
                if st.button("Preview & Confirm Entry", type="primary", key=f"man_go_{sel.id}"):
                    try:
                        paise = parse_rupees_to_paise(m_amt)
                        st.session_state.pending_action = {
                            "idempotency_key": f"uv_{uuid.uuid4().hex}",
                            "intent": m_type,
                            "customer_name_query": sel.name,
                            "customer_id": sel.id,
                            "customer_name": sel.name,
                            "resolution_status": "EXACT",
                            "resolution_matches": [],
                            "amount_paise": paise,
                            "amount_inr_str": m_amt,
                            "items": [],
                            "description": m_desc or ("Credit" if m_type == "ADD_CREDIT" else "Payment"),
                            "language": shop.language,
                            "confidence": 1.0,
                            "raw_transcript": None,
                            "source": "MANUAL",
                            "confirm_high_amount": False,
                            "confirm_overpayment": False,
                        }
                        st.session_state.voice_state = "CONFIRMATION"
                        st.session_state.page = "Voice Assistant"
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

            txns = ledger.repo.list_transactions(shop.id, customer_id=sel.id)
            rev_ids = ledger.repo.get_reversed_txn_ids(shop.id)
            st.markdown("**Transaction History**")
            for row in reversed(txns):
                rev_badge = " 🚫 **REVERSED**" if row.id in rev_ids else ""
                st.write(f"• `{row.created_at[:16]}` | **{row.type}** | {format_inr(row.amount_paise)} | {row.description}{rev_badge}")

            if st.button("📲 Open WhatsApp Statement for Customer"):
                st.session_state.page = "Statements"
                st.rerun()


def _render_ledger(shop: Shop, ledger: LedgerService) -> None:
    lang = shop.language
    st.header(f"📒 {t('nav_ledger', lang)}")
    customers = ledger.repo.list_customers(shop.id)
    cust_map = {c.id: c.name for c in customers}

    f1, f2, f3, f4 = st.columns(4)
    cust_opts = ["ALL"] + [c.id for c in customers]
    sel_cust = f1.selectbox("Customer", cust_opts, format_func=lambda cid: "All Customers" if cid == "ALL" else cust_map.get(cid, cid))
    sel_type = f2.selectbox("Type", ["ALL", "CREDIT", "PAYMENT", "REVERSAL"])
    d_from = f3.date_input("From Date", value=date.today() - timedelta(days=30))
    d_to = f4.date_input("To Date", value=date.today() + timedelta(days=1))

    txns = ledger.repo.list_transactions(
        shop.id,
        customer_id=None if sel_cust == "ALL" else sel_cust,
        txn_type=None if sel_type == "ALL" else sel_type,
        date_from=d_from.isoformat(),
        date_to=d_to.isoformat(),
    )
    rev_ids = ledger.repo.get_reversed_txn_ids(shop.id)

    # Export filtered CSV
    csv_buf = io.StringIO()
    cw = csv.writer(csv_buf)
    cw.writerow(["id", "created_at", "customer", "type", "amount_inr", "description", "source", "reversed", "reverses_txn_id"])
    for row in txns:
        cw.writerow([
            row.id,
            row.created_at,
            cust_map.get(row.customer_id, row.customer_id),
            row.type,
            f"{Decimal(row.amount_paise) / Decimal('100'):.2f}",
            row.description,
            row.source,
            "YES" if row.id in rev_ids else "NO",
            row.reverses_txn_id or "",
        ])
    st.download_button(
        "⬇️ Export Filtered Ledger (CSV)",
        data=csv_buf.getvalue().encode("utf-8"),
        file_name=f"udhaar_ledger_{shop.id}.csv",
        mime="text/csv",
    )

    if not txns:
        st.info("No transactions match these filters.")
        return

    for row in reversed(txns):
        is_rev = row.id in rev_ids
        cname = cust_map.get(row.customer_id, "Unknown")
        with st.container(border=True):
            c1, c2, c3 = st.columns([3, 1.2, 1.2])
            if is_rev:
                c1.markdown(
                    f"~~**{cname}** — {row.type} {format_inr(row.amount_paise)}~~ "
                    f"<span class='uv-chip uv-chip-rev'>REVERSED</span><br>"
                    f"<small>{row.created_at[:16]} • {row.description}</small>",
                    unsafe_allow_html=True,
                )
            else:
                badge_extra = f" (links `{row.reverses_txn_id}`)" if row.reverses_txn_id else ""
                c1.markdown(
                    f"**{cname}** — **{row.type}** {format_inr(row.amount_paise)}{badge_extra}<br>"
                    f"<small>{row.created_at[:16]} • {row.source} • {row.description}</small>",
                    unsafe_allow_html=True,
                )
            c2.markdown(f"**{format_inr(row.amount_paise)}**")
            if row.type != "REVERSAL" and not is_rev:
                if c3.button("🔄 Correct", key=f"corr_btn_{row.id}"):
                    st.session_state[f"correcting_{row.id}"] = True

            if st.session_state.get(f"correcting_{row.id}"):
                with st.form(f"corr_form_{row.id}"):
                    st.caption("Append-only correction: appends a REVERSAL entry plus an optional corrected entry.")
                    new_amt_str = st.text_input(
                        "New Amount (leave blank to void/reverse only)",
                        value=f"{Decimal(row.amount_paise) / Decimal('100'):.2f}",
                    )
                    new_desc = st.text_input("New Description", value=row.description)
                    reason = st.text_input("Reason", value="Amount correction")
                    confirm_corr = st.checkbox("Confirm append-only reversal & correction")
                    if st.form_submit_button("Apply Reversal & Correction", type="primary"):
                        if not confirm_corr:
                            st.error("Please tick confirmation first.")
                        else:
                            try:
                                ledger.reverse_and_correct(
                                    shop_id=shop.id,
                                    original_txn_id=row.id,
                                    new_amount=new_amt_str.strip() if new_amt_str.strip() else None,
                                    new_description=new_desc,
                                    reason=reason,
                                    source="MANUAL",
                                )
                                st.session_state[f"correcting_{row.id}"] = False
                                st.success("Reversal & correction saved.")
                                st.rerun()
                            except LedgerError as exc:
                                st.error(str(exc))


def _render_statements(shop: Shop, ledger: LedgerService) -> None:
    lang = shop.language
    st.header(f"📲 {t('nav_statements', lang)}")
    customers = ledger.repo.list_customers(shop.id)
    if not customers:
        st.info("Add a customer first.")
        return

    cust_ids = [c.id for c in customers]
    default_idx = 0
    if st.session_state.selected_customer_id in cust_ids:
        default_idx = cust_ids.index(st.session_state.selected_customer_id)
    cust_map = {c.id: c for c in customers}

    sel_cid = st.selectbox(
        "Select Customer",
        options=cust_ids,
        index=default_idx,
        format_func=lambda cid: cust_map[cid].name,
    )
    customer = cust_map[sel_cid]

    c1, c2, c3 = st.columns(3)
    msg_mode = c1.radio("Message Type", ["Full Statement", "Friendly Reminder"], horizontal=True)
    msg_lang = c2.selectbox(
        "Message Language",
        options=list(SUPPORTED_LANGUAGES.keys()),
        index=list(SUPPORTED_LANGUAGES.keys()).index(shop.language if shop.language in SUPPORTED_LANGUAGES else "en"),
        format_func=lambda k: SUPPORTED_LANGUAGES[k],
    )
    phone_override = c3.text_input("Customer Phone (optional, +91 default)", value=customer.phone or "")

    d1, d2 = st.columns(2)
    date_from = d1.date_input("Statement From", value=date.today() - timedelta(days=30))
    date_to = d2.date_input("Statement To", value=date.today())

    stmt = ledger.get_customer_statement(
        shop.id,
        customer.id,
        date_from=date_from.isoformat(),
        date_to=date_to.isoformat(),
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Opening", format_inr(stmt.opening_balance_paise))
    m2.metric("Credits", format_inr(stmt.credits_paise))
    m3.metric("Payments", format_inr(stmt.payments_paise))
    m4.metric("Closing Balance", format_inr(stmt.closing_balance_paise))

    if msg_mode == "Full Statement":
        preview_msg = format_statement_message(stmt, language=msg_lang)
    else:
        preview_msg = format_reminder_message(
            shop.name, customer.name, stmt.closing_balance_paise, language=msg_lang
        )

    edited_msg = st.text_area("Message Preview (review before opening WhatsApp)", value=preview_msg, height=220)
    confirmed_preview = st.checkbox("I have reviewed this message and want to open WhatsApp")

    wa_url = build_whatsapp_url(edited_msg, phone=phone_override.strip() or None)
    if confirmed_preview:
        st.link_button(f"📲 {t('open_whatsapp', lang)}", wa_url, type="primary", use_container_width=True)
        st.caption("Opens WhatsApp Click-to-Chat in your browser/app. Nothing is sent automatically.")
    else:
        st.button(f"📲 {t('open_whatsapp', lang)}", disabled=True, use_container_width=True)


def _render_settings(shop: Shop, repo: LedgerRepository, ledger: LedgerService) -> None:
    lang = shop.language
    st.header(f"⚙️ {t('nav_settings', lang)}")

    # Ephemeral storage warning & status
    if repo.is_ephemeral:
        st.warning(
            "⚠️ **Ephemeral Storage Active (Local SQLite)**: On Streamlit Community Cloud, local SQLite files reset "
            "when the container restarts or sleeps. Download backups regularly below, or configure `database.url` "
            "(Supabase/PostgreSQL) in Streamlit Secrets for permanent cloud persistence."
        )
    else:
        st.success(f"🟢 Persistent Storage Active ({repo.backend_name.upper()})")

    # Demo vs Real mode indicator
    speech_p = _build_speech_provider(st.session_state.speech_provider_choice)
    llm_p = _build_llm_provider(st.session_state.llm_provider_choice)
    st.info(
        f"**Active Providers** — STT: `{speech_p.name}` | Parser: `{llm_p.name}` | "
        f"Mode: `{'Demo (Zero Keys)' if isinstance(speech_p, DemoSpeechProvider) and isinstance(llm_p, RuleBasedParser) else 'Real API + Fallback'}`"
    )

    with st.form("shop_settings_form"):
        st.subheader("🏪 Shop & Language Settings")
        s_name = st.text_input("Shop Name", value=shop.name)
        s_lang = st.selectbox(
            "Default Language",
            options=list(SUPPORTED_LANGUAGES.keys()),
            index=list(SUPPORTED_LANGUAGES.keys()).index(shop.language if shop.language in SUPPORTED_LANGUAGES else "en"),
            format_func=lambda k: SUPPORTED_LANGUAGES[k],
        )
        new_pin = st.text_input("Change Shop PIN (leave blank to keep current)", type="password")
        if st.form_submit_button("💾 Save Shop Settings", type="primary"):
            try:
                pin_hash = hash_pin(new_pin) if new_pin.strip() else None
                repo.update_shop_settings(shop.id, name=s_name, pin_hash=pin_hash, language=s_lang)
                st.success("Shop settings saved.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    with st.container(border=True):
        st.subheader("🤖 Provider Selection (Session)")
        st.caption("Real providers automatically use keys from Streamlit Secrets / environment variables (never displayed here).")
        p1, p2, p3 = st.columns(3)
        st.session_state.speech_provider_choice = p1.selectbox(
            "Speech-to-Text (STT)",
            ["demo", "sarvam", "openai"],
            index=["demo", "sarvam", "openai"].index(
                st.session_state.speech_provider_choice
                if st.session_state.speech_provider_choice in ["demo", "sarvam", "openai"]
                else "demo"
            ),
        )
        st.session_state.llm_provider_choice = p2.selectbox(
            "Intent Parser (LLM)",
            ["rule_based", "openai"],
            index=["rule_based", "openai"].index(
                st.session_state.llm_provider_choice
                if st.session_state.llm_provider_choice in ["rule_based", "openai"]
                else "rule_based"
            ),
        )
        st.session_state.tts_provider_choice = p3.selectbox(
            "Voice Feedback (TTS)",
            ["browser", "openai"],
            index=["browser", "openai"].index(
                st.session_state.tts_provider_choice
                if st.session_state.tts_provider_choice in ["browser", "openai"]
                else "browser"
            ),
        )

    with st.container(border=True):
        st.subheader("💾 Backup & Restore")
        b1, b2 = st.columns(2)
        b1.download_button(
            "⬇️ Download Backup (CSV ZIP)",
            data=repo.export_csv_zip(shop.id),
            file_name=f"udhaarvoice_backup_{shop.id}.zip",
            mime="application/zip",
            use_container_width=True,
        )
        b2.download_button(
            "⬇️ Download Backup (SQLite .db)",
            data=repo.export_sqlite_bytes(shop.id),
            file_name=f"udhaarvoice_{shop.id}.db",
            mime="application/x-sqlite3",
            use_container_width=True,
        )

        uploaded = st.file_uploader("Restore from Backup (.zip or .db)", type=["zip", "db"])
        if uploaded is not None and st.button("♻️ Restore Backup Now", type="primary"):
            try:
                raw_bytes = uploaded.getvalue()
                if uploaded.name.lower().endswith(".db"):
                    counts = repo.restore_from_sqlite_bytes(raw_bytes)
                else:
                    counts = repo.restore_from_backup_zip(raw_bytes)
                st.success(
                    f"Restored {counts['shops']} shops, {counts['customers']} customers, "
                    f"{counts['transactions']} transactions."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Restore failed: {exc}")

    with st.expander("🔒 Privacy & Data Minimization (DPDP-Aware)"):
        st.write(
            "- Raw microphone audio is processed strictly in memory and never stored.\n"
            "- Customer phone numbers are optional and used only when the shopkeeper clicks **Open WhatsApp**.\n"
            "- Ledger entries are append-only; corrections create linked reversal entries for full auditability."
        )


# ---------------------------------------------------------------------------
# Main App Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    _inject_light_css()
    _init_session_state()
    repo = _init_repository()

    shop_id = st.session_state.authenticated_shop_id
    shop = repo.get_shop(shop_id) if shop_id else None
    if shop is None:
        _render_auth_gate(repo)
        return

    ledger = LedgerService(repo, sanity_limit_paise=_get_sanity_limit_paise())
    lang = shop.language

    with st.sidebar:
        st.title("📒 UdhaarVoice")
        st.caption(f"🏪 **{shop.name}**")
        pages = [
            ("Voice Assistant", f"🎙️ {t('nav_voice', lang)}"),
            ("Dashboard", f"📊 {t('nav_dashboard', lang)}"),
            ("Customers", f"👥 {t('nav_customers', lang)}"),
            ("Ledger", f"📒 {t('nav_ledger', lang)}"),
            ("Statements", f"📲 {t('nav_statements', lang)}"),
            ("Settings", f"⚙️ {t('nav_settings', lang)}"),
        ]
        page_keys = [p[0] for p in pages]
        page_labels = {p[0]: p[1] for p in pages}
        selected_page = st.radio(
            "Navigation",
            options=page_keys,
            index=page_keys.index(st.session_state.page) if st.session_state.page in page_keys else 0,
            format_func=lambda k: page_labels[k],
            label_visibility="collapsed",
        )
        if selected_page != st.session_state.page:
            st.session_state.page = selected_page
            st.rerun()

        st.divider()
        if repo.is_ephemeral:
            st.caption("⚠️ Local SQLite (ephemeral)")
        else:
            st.caption("🟢 Cloud Postgres connected")

        if st.button("🔒 Lock / Switch Shop", use_container_width=True):
            st.session_state.authenticated_shop_id = None
            _reset_voice_flow()
            st.rerun()

    if st.session_state.page == "Voice Assistant":
        _render_voice_assistant(shop, ledger)
    elif st.session_state.page == "Dashboard":
        _render_dashboard(shop, ledger)
    elif st.session_state.page == "Customers":
        _render_customers(shop, ledger)
    elif st.session_state.page == "Ledger":
        _render_ledger(shop, ledger)
    elif st.session_state.page == "Statements":
        _render_statements(shop, ledger)
    elif st.session_state.page == "Settings":
        _render_settings(shop, repo, ledger)


if __name__ == "__main__":
    main()
