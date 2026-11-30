"""Text-to-Speech feedback helper for UdhaarVoice.

Generates concise spoken confirmations in the shopkeeper's language.
Uses in-memory audio bytes when an optional TTS API key is configured, and falls
back gracefully to browser Web Speech synthesis with zero disk storage.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from utils import format_inr


@dataclass(frozen=True)
class TTSResult:
    text: str
    language: str
    audio_bytes: bytes | None = None
    mime_type: str | None = None
    engine: str = "browser_speech"


_BCP47_MAP = {
    "en": "en-IN",
    "hi": "hi-IN",
    "ta": "ta-IN",
    "te": "te-IN",
    "kn": "kn-IN",
    "ml": "ml-IN",
}


def build_spoken_confirmation(
    action: str,
    customer_name: str,
    amount_paise: int | None = None,
    new_balance_paise: int | None = None,
    language: str = "en",
) -> str:
    """Format a short, clear spoken confirmation string in the selected language."""
    amt = format_inr(amount_paise) if amount_paise is not None else ""
    bal = format_inr(new_balance_paise) if new_balance_paise is not None else ""

    if action == "CREDIT":
        templates = {
            "en": f"Added {amt} udhaar for {customer_name}. New balance is {bal}.",
            "hi": f"{customer_name} ke khate mein {amt} udhaar joda gaya. Naya baki {bal} hai.",
            "ta": f"{customer_name} kanakkil {amt} kadan serkkappattathu. Puthiya baaki {bal}.",
            "te": f"{customer_name} khaatalo {amt} appu cherchabadindi. Kotha baaki {bal}.",
            "kn": f"{customer_name} khaatege {amt} udari serisalagide. Hosa baaki {bal}.",
            "ml": f"{customer_name} kanakkil {amt} kadam cherkkapettu. Puthiya baaki {bal}.",
        }
        return templates.get(language, templates["en"])

    if action == "PAYMENT":
        templates = {
            "en": f"Recorded {amt} payment from {customer_name}. Remaining balance is {bal}.",
            "hi": f"{customer_name} se {amt} jama darj kiya gaya. Baki {bal} hai.",
            "ta": f"{customer_name} {amt} varavu pathivu seiyappattathu. Meedhi {bal}.",
            "te": f"{customer_name} nundi {amt} vasoolu namodu cheyabadindi. Baaki {bal}.",
            "kn": f"{customer_name} avara {amt} paavati daakhaliside. Baaki {bal}.",
            "ml": f"{customer_name} {amt} varavu rekhappeduthi. Baaki {bal}.",
        }
        return templates.get(language, templates["en"])

    if action == "BALANCE":
        templates = {
            "en": f"{customer_name} balance is {bal}.",
            "hi": f"{customer_name} ka baki {bal} hai.",
            "ta": f"{customer_name} baaki {bal}.",
            "te": f"{customer_name} baaki {bal}.",
            "kn": f"{customer_name} baaki {bal}.",
            "ml": f"{customer_name} baaki {bal}.",
        }
        return templates.get(language, templates["en"])

    if action == "REVERSAL":
        templates = {
            "en": f"Transaction reversed and corrected for {customer_name}. Updated balance is {bal}.",
            "hi": f"{customer_name} ka hisab sudhara gaya. Naya baki {bal} hai.",
        }
        return templates.get(language, templates["en"])

    return f"Completed for {customer_name}."


class TTSService:
    """In-memory TTS service with optional OpenAI/Sarvam synthesis and browser fallback."""

    def __init__(
        self,
        provider: str = "browser",
        openai_api_key: str | None = None,
        sarvam_api_key: str | None = None,
    ) -> None:
        self.provider = provider
        self._openai_key = openai_api_key
        self._sarvam_key = sarvam_api_key

    def synthesize(self, text: str, language: str = "en") -> TTSResult:
        lang = language if language in _BCP47_MAP else "en"
        if self.provider == "openai" and self._openai_key:
            try:
                resp = httpx.post(
                    "https://api.openai.com/v1/audio/speech",
                    headers={
                        "Authorization": f"Bearer {self._openai_key}",
                        "Content-Type": "application/json",
                    },
                    json={"model": "tts-1", "voice": "alloy", "input": text},
                    timeout=12.0,
                )
                resp.raise_for_status()
                return TTSResult(
                    text=text,
                    language=lang,
                    audio_bytes=resp.content,
                    mime_type="audio/mp3",
                    engine="openai_tts",
                )
            except Exception:
                pass

        return TTSResult(
            text=text,
            language=_BCP47_MAP[lang],
            audio_bytes=None,
            mime_type=None,
            engine="browser_speech",
        )
