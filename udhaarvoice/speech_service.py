"""Speech-to-Text provider interface and implementations for UdhaarVoice.

Raw audio is processed strictly in memory and never written to disk or persisted.
Audio recordings are capped at ~15 seconds.
"""

from __future__ import annotations

import io
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

MAX_AUDIO_SECONDS = 15.5  # 15s cap with small browser timing tolerance


@dataclass(frozen=True)
class SpeechResult:
    text: str
    detected_language: str
    confidence: float
    provider_name: str
    duration_seconds: float | None = None
    error: str | None = None


def measure_wav_duration_seconds(audio_bytes: bytes) -> float | None:
    """Measure WAV audio duration strictly in memory; returns None if not a WAV header."""
    if not audio_bytes:
        return 0.0
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate <= 0:
                return None
            return round(frames / float(rate), 2)
    except (wave.Error, EOFError):
        return None


class SpeechProvider(ABC):
    """Abstract Speech-to-Text provider."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider display name."""

    @abstractmethod
    def transcribe(
        self,
        audio_bytes: bytes,
        language_hint: str = "auto",
        filename: str = "audio.wav",
    ) -> SpeechResult:
        """Transcribe in-memory audio bytes into text, language, and confidence."""


class DemoSpeechProvider(SpeechProvider):
    """Zero-key demo STT provider for local dev and testing without API keys."""

    @property
    def name(self) -> str:
        return "DemoSpeechProvider"

    def transcribe(
        self,
        audio_bytes: bytes,
        language_hint: str = "auto",
        filename: str = "audio.wav",
    ) -> SpeechResult:
        duration = measure_wav_duration_seconds(audio_bytes)
        if duration is not None and duration > MAX_AUDIO_SECONDS:
            return SpeechResult(
                text="",
                detected_language=language_hint if language_hint != "auto" else "en",
                confidence=0.0,
                provider_name=self.name,
                duration_seconds=duration,
                error=f"Recording was {duration:.1f}s. Please keep voice clips under 15 seconds.",
            )
        return SpeechResult(
            text="",
            detected_language=language_hint if language_hint != "auto" else "en",
            confidence=0.0,
            provider_name=self.name,
            duration_seconds=duration,
            error=(
                "Demo mode has no live STT API key configured. "
                "Tap a sample voice phrase below or type/edit what you spoke."
            ),
        )


class OpenAIWhisperProvider(SpeechProvider):
    """OpenAI Whisper STT provider supporting Indian languages and code-mixing."""

    def __init__(self, api_key: str, model: str = "whisper-1", timeout: float = 20.0) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    @property
    def name(self) -> str:
        return f"OpenAI ({self._model})"

    def transcribe(
        self,
        audio_bytes: bytes,
        language_hint: str = "auto",
        filename: str = "audio.wav",
    ) -> SpeechResult:
        duration = measure_wav_duration_seconds(audio_bytes)
        if duration is not None and duration > MAX_AUDIO_SECONDS:
            return SpeechResult(
                text="",
                detected_language="en",
                confidence=0.0,
                provider_name=self.name,
                duration_seconds=duration,
                error=f"Recording was {duration:.1f}s (limit is 15s). Please speak briefly and retry.",
            )

        data: dict[str, str] = {
            "model": self._model,
            "response_format": "verbose_json",
            "prompt": "Kirana shop udhaar ledger in India. Names like Suresh, Ravi, Meena, Karthik; words like udhaar, rupaye, jama, pannunga, cheyandi.",
        }
        if language_hint and language_hint != "auto":
            data["language"] = language_hint[:2]

        try:
            resp = httpx.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                data=data,
                files={"file": (filename, audio_bytes, "audio/wav")},
                timeout=self._timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            text = (payload.get("text") or "").strip()
            lang = (payload.get("language") or language_hint or "en")[:2].lower()
            segments = payload.get("segments") or []
            conf = 0.85
            if segments:
                avg_no_speech = sum(float(s.get("no_speech_prob", 0.1)) for s in segments) / len(segments)
                conf = max(0.2, min(0.98, round(1.0 - avg_no_speech, 2)))
            if not text:
                conf = 0.0
            return SpeechResult(
                text=text,
                detected_language=lang,
                confidence=conf,
                provider_name=self.name,
                duration_seconds=duration,
            )
        except Exception as exc:
            return SpeechResult(
                text="",
                detected_language=language_hint if language_hint != "auto" else "en",
                confidence=0.0,
                provider_name=self.name,
                duration_seconds=duration,
                error=f"Speech transcription failed ({type(exc).__name__}). You can type or edit the entry manually.",
            )


class SarvamSpeechProvider(SpeechProvider):
    """Sarvam AI STT provider tuned for Indian languages and code-switching."""

    def __init__(self, api_key: str, model: str = "saarika:v2", timeout: float = 20.0) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    @property
    def name(self) -> str:
        return f"Sarvam AI ({self._model})"

    @staticmethod
    def _to_bcp47(lang: str) -> str:
        mapping = {
            "en": "en-IN",
            "hi": "hi-IN",
            "ta": "ta-IN",
            "te": "te-IN",
            "kn": "kn-IN",
            "ml": "ml-IN",
        }
        return mapping.get(lang, "unknown")

    def transcribe(
        self,
        audio_bytes: bytes,
        language_hint: str = "auto",
        filename: str = "audio.wav",
    ) -> SpeechResult:
        duration = measure_wav_duration_seconds(audio_bytes)
        if duration is not None and duration > MAX_AUDIO_SECONDS:
            return SpeechResult(
                text="",
                detected_language="en",
                confidence=0.0,
                provider_name=self.name,
                duration_seconds=duration,
                error=f"Recording was {duration:.1f}s (limit is 15s). Please speak briefly and retry.",
            )

        form_data = {"model": self._model}
        if language_hint and language_hint != "auto":
            form_data["language_code"] = self._to_bcp47(language_hint)

        try:
            resp = httpx.post(
                "https://api.sarvam.ai/speech-to-text",
                headers={"api-subscription-key": self._api_key},
                data=form_data,
                files={"file": (filename, audio_bytes, "audio/wav")},
                timeout=self._timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            text = (payload.get("transcript") or "").strip()
            lang_raw = (payload.get("language_code") or language_hint or "en").lower()
            lang = lang_raw.split("-")[0] if "-" in lang_raw else lang_raw[:2]
            conf = 0.88 if text else 0.0
            return SpeechResult(
                text=text,
                detected_language=lang,
                confidence=conf,
                provider_name=self.name,
                duration_seconds=duration,
            )
        except Exception as exc:
            return SpeechResult(
                text="",
                detected_language=language_hint if language_hint != "auto" else "en",
                confidence=0.0,
                provider_name=self.name,
                duration_seconds=duration,
                error=f"Sarvam STT failed ({type(exc).__name__}). You can type or edit the entry manually.",
            )
