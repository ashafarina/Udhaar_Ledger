"""WhatsApp Click-to-Chat statement & reminder builder for UdhaarVoice.

Generates previewable messages in the customer's language and builds
https://wa.me/<E.164>?text=<urlencoded> links. Never sends messages automatically.
"""

from __future__ import annotations

import re
from urllib.parse import quote

from ledger import StatementData
from utils import format_inr


def normalize_phone_e164(phone: str | None, default_country_code: str = "+91") -> str | None:
    """Normalize an Indian or international phone number to E.164 digits (without '+') for wa.me.

    Examples:
        '+91 98765-43210' -> '919876543210'
        '09876543210'     -> '919876543210'
        '9876543210'      -> '919876543210'
        None / invalid    -> None
    """
    if not phone:
        return None
    raw = phone.strip()
    if not raw:
        return None

    has_plus = raw.startswith("+")
    digits = re.sub(r"\D", "", raw)
    if not digits:
        return None

    cc = re.sub(r"\D", "", default_country_code) or "91"

    if has_plus:
        if 8 <= len(digits) <= 15:
            return digits
        return None

    # Strip leading trunk zeroes like 09876543210
    digits = digits.lstrip("0")
    if len(digits) == 10:
        return f"{cc}{digits}"
    if digits.startswith(cc) and len(digits) == len(cc) + 10:
        return digits
    if 8 <= len(digits) <= 15:
        return digits
    return None


def format_reminder_message(
    shop_name: str,
    customer_name: str,
    balance_paise: int,
    language: str = "en",
) -> str:
    """Create a polite payment reminder in the selected language."""
    bal = format_inr(balance_paise)
    templates = {
        "en": (
            f"Namaste {customer_name},\n"
            f"Friendly reminder from {shop_name}: your current udhaar balance is {bal}. "
            f"Please settle at your convenience. Thank you!"
        ),
        "hi": (
            f"नमस्ते {customer_name} जी,\n"
            f"{shop_name} से विनम्र निवेदन है कि आपका कुल उधार बकाया {bal} है। "
            f"कृपया सुविधा अनुसार भुगतान करें। धन्यवाद!"
        ),
        "ta": (
            f"வணக்கம் {customer_name},\n"
            f"{shop_name}-இல் உங்கள் தற்போதைய உதாா் பாக்கி {bal} ஆகும். "
            f"வசதியான நேரத்தில் செலுத்துமாறு கேட்டுக்கொள்கிறோம். நன்றி!"
        ),
        "te": (
            f"నమస్తే {customer_name} గారు,\n"
            f"{shop_name} నుండి చిన్న గుర్తు: మీ ప్రస్తుత బాకీ {bal}. "
            f"దయచేసి మీ వీలును బట్టి చెల్లించండి. ధన్యవాదాలు!"
        ),
        "kn": (
            f"ನಮಸ್ಕಾರ {customer_name},\n"
            f"{shop_name} ನಿಂದ ವಿನಮ್ರ ನೆನಪು: ನಿಮ್ಮ ಪ್ರಸ್ತುತ ಬಾಕಿ {bal} ಆಗಿದೆ. "
            f"ದಯವಿಟ್ಟು ಅನುಕೂಲವಾದಾಗ ಪಾವತಿಸಿ. ಧನ್ಯವಾದಗಳು!"
        ),
        "ml": (
            f"നമസ്കാരം {customer_name},\n"
            f"{shop_name}-ൽ നിന്നുള്ള അറിയിപ്പ്: നിങ്ങളുടെ നിലവിലെ ബാക്കി {bal} ആണ്. "
            f"സൗകര്യപ്രദമായ സമയത്ത് അടയ്ക്കുക. നന്ദി!"
        ),
    }
    return templates.get(language, templates["en"])


def format_statement_message(
    statement: StatementData,
    language: str = "en",
    max_entries: int = 10,
) -> str:
    """Format an itemized customer ledger statement for WhatsApp preview & sharing."""
    period_label = (
        f"{statement.date_from} to {statement.date_to}"
        if statement.date_from and statement.date_to
        else (f"From {statement.date_from}" if statement.date_from else "All dates")
    )

    lines = [
        f"*{statement.shop_name} — Udhaar Statement*",
        f"Customer: {statement.customer.name}",
        f"Period: {period_label}",
        f"Opening Balance: {format_inr(statement.opening_balance_paise)}",
        f"Total Credits: {format_inr(statement.credits_paise)}",
        f"Total Payments: {format_inr(statement.payments_paise)}",
    ]
    if statement.reversals_net_paise != 0:
        lines.append(f"Adjustments/Reversals: {format_inr(statement.reversals_net_paise, show_sign=True)}")
    lines.append(f"*Closing Balance: {format_inr(statement.closing_balance_paise)}*")

    active_txns = [
        t for t in statement.transactions if t.id not in statement.reversed_ids and t.type != "REVERSAL"
    ]
    if active_txns:
        lines.append("")
        lines.append("Recent entries:")
        for t in active_txns[-max_entries:]:
            tag = "+" if t.type == "CREDIT" else "-"
            desc = f" ({t.description})" if t.description else ""
            lines.append(f"• {t.created_at[:10]}: {tag}{format_inr(t.amount_paise)}{desc}")

    lines.append("")
    if statement.closing_balance_paise > 0:
        lines.append(
            format_reminder_message(
                statement.shop_name,
                statement.customer.name,
                statement.closing_balance_paise,
                language=language,
            ).splitlines()[-1]
        )
    else:
        lines.append("Thank you for your business!")
    return "\n".join(lines)


def build_whatsapp_url(
    message: str,
    phone: str | None = None,
    default_country_code: str = "+91",
) -> str:
    """Build a WhatsApp Click-to-Chat URL with URL-encoded message text."""
    encoded = quote(message or "", safe="")
    e164 = normalize_phone_e164(phone, default_country_code=default_country_code)
    if e164:
        return f"https://wa.me/{e164}?text={encoded}"
    return f"https://wa.me/?text={encoded}"
