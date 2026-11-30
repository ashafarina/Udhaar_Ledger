"""Tests for multilingual RuleBasedParser, spoken numbers, confirmations, and LLM fallback."""

from __future__ import annotations

from decimal import Decimal
import pytest

from ai_parser import (
    LLMProvider,
    ParsedIntent,
    RuleBasedParser,
    classify_confirmation_reply,
    parse_spoken_number,
    parse_utterance_with_fallback,
)


# >= 30 golden utterances across English, Hindi, Tamil, Telugu, Kannada, Malayalam & code-mixed
GOLDEN_UTTERANCES = [
    # English (5)
    ("Add 240 rupees credit for Suresh for rice and dal", "ADD_CREDIT", "Suresh", Decimal("240")),
    ("Record payment of 500 rupees from Ravi", "RECORD_PAYMENT", "Ravi", Decimal("500")),
    ("Check balance for Suresh", "CHECK_BALANCE", "Suresh", None),
    ("Send WhatsApp reminder to Meena", "SEND_REMINDER", "Meena", None),
    ("Show transaction history for Karthik", "GET_HISTORY", "Karthik", None),
    ("List all customers", "LIST_CUSTOMERS", None, None),
    # Hindi & Hinglish (7)
    ("Suresh ko do sau chalis rupaye udhaar likho", "ADD_CREDIT", "Suresh", Decimal("240")),
    ("सुरेश को २४० रुपये उधार लिखो", "ADD_CREDIT", "सुरेश", Decimal("240")),
    ("Ravi ne paanch sau rupaye jama kiya", "RECORD_PAYMENT", "Ravi", Decimal("500")),
    ("मीना देवी ने 300 दिया", "RECORD_PAYMENT", "मीना देवी", Decimal("300")),
    ("Suresh ka balance kitna baki hai", "CHECK_BALANCE", "Suresh", None),
    ("Karthik ko WhatsApp reminder bhejo", "SEND_REMINDER", "Karthik", None),
    ("Sabhi grahak dikhao", "LIST_CUSTOMERS", None, None),
    # Tamil & Tanglish (6)
    ("Suresh ku 240 rupees udhaar add pannunga", "ADD_CREDIT", "Suresh", Decimal("240")),
    ("சுரேஷ் க்கு இருநூறு நாற்பது ரூபாய் கடன்", "ADD_CREDIT", "சுரேஷ்", Decimal("240")),
    ("Ravi irunooru nalupathu koduthaar", "RECORD_PAYMENT", "Ravi", Decimal("240")),
    ("Suresh ku evlo baaki", "CHECK_BALANCE", "Suresh", None),
    ("Meena ku reminder anuppunga", "SEND_REMINDER", "Meena", None),
    ("Karthik kanakku history sollunga", "GET_HISTORY", "Karthik", None),
    # Telugu & Tenglish (5)
    ("Suresh ki rendu vandala nalabhai appu cheyandi", "ADD_CREDIT", "Suresh", Decimal("240")),
    ("రవి 500 రూపాయలు ఇచ్చారు", "RECORD_PAYMENT", "రవి", Decimal("500")),
    ("Suresh ki balance entha", "CHECK_BALANCE", "Suresh", None),
    ("Meena ki reminder pampandi", "SEND_REMINDER", "Meena", None),
    ("Karthik history chupinchandi", "GET_HISTORY", "Karthik", None),
    # Kannada & Kanglish (5)
    ("Suresh ge innooru nalavattu saala maadi", "ADD_CREDIT", "Suresh", Decimal("240")),
    ("ರವಿ 400 ರೂಪಾಯಿ ಕೊಟ್ಟರು", "RECORD_PAYMENT", "ರವಿ", Decimal("400")),
    ("Suresh baaki eshtu", "CHECK_BALANCE", "Suresh", None),
    ("Meena ge reminder kalisi", "SEND_REMINDER", "Meena", None),
    ("Karthik account history torisi", "GET_HISTORY", "Karthik", None),
    # Malayalam & Manglish (5)
    ("Suresh nnu irunooru nalpathu kadam cheyyu", "ADD_CREDIT", "Suresh", Decimal("240")),
    ("രവി 600 രൂപ തന്നു", "RECORD_PAYMENT", "രവി", Decimal("600")),
    ("Suresh balance ethra", "CHECK_BALANCE", "Suresh", None),
    ("Meena kku reminder ayakku", "SEND_REMINDER", "Meena", None),
    ("Karthik history kanikku", "GET_HISTORY", "Karthik", None),
]


def test_golden_utterances_count_and_parsing() -> None:
    assert len(GOLDEN_UTTERANCES) >= 30
    parser = RuleBasedParser()
    context = {"customer_names": ["Suresh", "Suresh Kumar", "Ravi", "Meena", "Karthik"]}
    for text, exp_intent, exp_cust, exp_amount in GOLDEN_UTTERANCES:
        res = parser.extract(text, context=context)
        assert res.intent == exp_intent, f"Failed intent for {text!r}: got {res.intent}"
        if exp_cust is not None:
            assert res.customer_name is not None, f"Missing customer for {text!r}"
            if exp_cust.isascii():
                assert exp_cust.lower() in res.customer_name.lower(), f"Got {res.customer_name!r} for {text!r}"
        if exp_amount is not None:
            assert res.amount == exp_amount, f"Failed amount for {text!r}: got {res.amount}"


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("do sau chalis", Decimal("240")),
        ("दो सौ चालीस", Decimal("240")),
        ("irunooru nalupathu", Decimal("240")),
        ("rendu vandala nalabhai", Decimal("240")),
        ("innooru nalavattu", Decimal("240")),
        ("irunooru nalpathu", Decimal("240")),
        ("two hundred forty", Decimal("240")),
        ("dedh sau", Decimal("150")),
        ("ek hazaar do sau", Decimal("1200")),
        ("२४०", Decimal("240")),
        ("௨௪௦", Decimal("240")),
    ],
)
def test_spoken_numbers_multilingual(phrase: str, expected: Decimal) -> None:
    assert parse_spoken_number(phrase) == expected


@pytest.mark.parametrize(
    ("phrase", "expected_field", "expected_val"),
    [
        ("nahi, 210 tha", "amount", 210.0),
        ("no make it 350", "amount", 350.0),
        ("change customer to Ravi", "customer_name", "Ravi"),
        ("remove dal", "remove_item", "dal"),
    ],
)
def test_correction_phrases(phrase: str, expected_field: str, expected_val) -> None:
    parser = RuleBasedParser()
    res = parser.extract(phrase, context={"pending_active": True})
    assert res.intent == "CORRECT_TRANSACTION"
    assert res.correction is not None
    assert res.correction.field == expected_field
    assert res.correction.new_value == expected_val


@pytest.mark.parametrize(
    ("reply", "expected_kind"),
    [
        ("haan", "CONFIRM"),
        ("yes", "CONFIRM"),
        ("correct", "CONFIRM"),
        ("okay", "CONFIRM"),
        ("sari", "CONFIRM"),
        ("aam", "CONFIRM"),
        ("avunu", "CONFIRM"),
        ("ho", "CONFIRM"),
        ("ಸರಿ", "CONFIRM"),
        ("ശരി", "CONFIRM"),
        ("nahi", "CANCEL"),
        ("vendam", "CANCEL"),
        ("nahi, 210 tha", "CORRECTION"),
        ("change customer to Ravi", "CORRECTION"),
        ("remove dal", "CORRECTION"),
    ],
)
def test_confirmation_and_correction_replies(reply: str, expected_kind: str) -> None:
    kind, _ = classify_confirmation_reply(reply)
    assert kind == expected_kind


def test_unknown_utterance_marks_clarification() -> None:
    parser = RuleBasedParser()
    res = parser.extract("weather is nice today")
    assert res.intent == "UNKNOWN"
    assert res.needs_clarification is True
    assert res.confidence < 0.7


class _BrokenLLMProvider(LLMProvider):
    @property
    def name(self) -> str:
        return "BrokenMockLLM"

    def extract(self, transcript: str, context=None) -> ParsedIntent:
        raise ValueError("Simulated invalid JSON after retry")


def test_llm_failure_falls_back_to_rule_based_parser() -> None:
    outcome = parse_utterance_with_fallback(
        "Suresh ku 240 rupees udhaar add pannunga",
        primary_provider=_BrokenLLMProvider(),
    )
    assert outcome.fallback_used is True
    assert outcome.provider_used == "RuleBasedParser"
    assert outcome.parsed.intent == "ADD_CREDIT"
    assert outcome.parsed.amount == Decimal("240")
    assert outcome.error_message is not None


def test_speech_duration_cap_and_tts_in_memory() -> None:
    import io
    import wave
    from speech_service import DemoSpeechProvider
    from tts_service import TTSService, build_spoken_confirmation

    # Build an in-memory 17-second silent WAV header to verify the ~15s cap
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(1000)
        wf.writeframes(b"\x00\x00" * 17000)

    provider = DemoSpeechProvider()
    res = provider.transcribe(buf.getvalue(), language_hint="hi")
    assert res.error is not None
    assert "15" in res.error

    spoken = build_spoken_confirmation("CREDIT", "Suresh", 24000, 74000, "en")
    assert "₹240" in spoken and "₹740" in spoken
    tts = TTSService(provider="browser").synthesize(spoken, "en")
    assert tts.audio_bytes is None
    assert tts.language == "en-IN"
