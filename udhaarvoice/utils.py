"""Shared utilities for UdhaarVoice: INR formatting, Decimal parsing, Indic transliteration,
customer fuzzy resolution, and multilingual UI strings.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from difflib import SequenceMatcher
from typing import Literal

from database import Customer

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "hi": "हिन्दी (Hindi)",
    "ta": "தமிழ் (Tamil)",
    "te": "తెలుగు (Telugu)",
    "kn": "ಕನ್ನಡ (Kannada)",
    "ml": "മലയാളം (Malayalam)",
}

# Mapping of Indic script digits to ASCII 0-9
_INDIC_DIGIT_TABLE = str.maketrans(
    "०१२३४५६७८९"
    "௦௧௨௩௪௫௬௭௮௯"
    "౦౧౨౩౪౫౬౭౮౯"
    "೦೧೨೩೪೫೬೭೮೯"
    "൦൧൨൩൪൫൬൭൮൯",
    "0123456789" * 5,
)


def normalize_indic_digits(text: str) -> str:
    """Convert Devanagari, Tamil, Telugu, Kannada, and Malayalam digits to ASCII."""
    return text.translate(_INDIC_DIGIT_TABLE)


def parse_rupees_to_paise(value: str | int | float | Decimal) -> int:
    """Parse a rupee amount using Decimal and return positive integer paise.

    Rejects booleans, non-numeric strings, NaN/Inf, and amounts <= 0.
    """
    if isinstance(value, bool) or value is None:
        raise ValueError("Amount must be a valid positive number.")
    raw = str(value).strip()
    raw = normalize_indic_digits(raw)
    raw = re.sub(r"[₹,]", "", raw)
    raw = re.sub(r"^(?:rs\.?|inr)\s*", "", raw, flags=re.IGNORECASE).strip()
    if not raw:
        raise ValueError("Amount cannot be empty.")
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", raw):
        raise ValueError(f"Non-numeric amount: {value!r}")
    try:
        dec = Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid decimal amount: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError("Amount must be finite.")
    paise = int((dec * Decimal("100")).to_integral_value(rounding=ROUND_HALF_UP))
    if paise <= 0:
        raise ValueError("Amount must be greater than zero.")
    return paise


def format_indian_integer(n: int) -> str:
    """Format a non-negative integer using Indian digit grouping (e.g. 1,18,000)."""
    s = str(abs(n))
    if len(s) <= 3:
        return s
    last_three = s[-3:]
    rest = s[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    groups.reverse()
    return ",".join(groups) + "," + last_three


def format_inr(paise: int, show_sign: bool = False) -> str:
    """Format integer paise as ₹ with Indian grouping (e.g. ₹1,18,000 or ₹240.50)."""
    sign = ""
    if paise < 0:
        sign = "-"
    elif show_sign and paise > 0:
        sign = "+"
    abs_paise = abs(paise)
    rupees = abs_paise // 100
    rem_paise = abs_paise % 100
    rupee_str = format_indian_integer(rupees)
    if rem_paise == 0:
        return f"{sign}₹{rupee_str}"
    return f"{sign}₹{rupee_str}.{rem_paise:02d}"


# ---------------------------------------------------------------------------
# Indic -> Latin transliteration & normalization (Devanagari, Tamil, Telugu, Kannada, Malayalam)
# ---------------------------------------------------------------------------

_INDEPENDENT_VOWELS: dict[str, str] = {
    # Devanagari
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    # Tamil
    "அ": "a", "ஆ": "aa", "இ": "i", "ஈ": "ee", "உ": "u", "ஊ": "oo",
    "எ": "e", "ஏ": "e", "ஐ": "ai", "ஒ": "o", "ஓ": "o", "ஔ": "au",
    # Telugu
    "అ": "a", "ఆ": "aa", "ఇ": "i", "ఈ": "ee", "ఉ": "u", "ఊ": "oo",
    "ఋ": "ri", "ఎ": "e", "ఏ": "e", "ఐ": "ai", "ఒ": "o", "ఓ": "o", "ఔ": "au",
    # Kannada
    "ಅ": "a", "ಆ": "aa", "ಇ": "i", "ಈ": "ee", "ಉ": "u", "ಊ": "oo",
    "ಋ": "ri", "ಎ": "e", "ಏ": "e", "ಐ": "ai", "ಒ": "o", "ಓ": "o", "ಔ": "au",
    # Malayalam
    "അ": "a", "ആ": "aa", "ഇ": "i", "ഈ": "ee", "ഉ": "u", "ഊ": "oo",
    "ഋ": "ri", "എ": "e", "ഏ": "e", "ഐ": "ai", "ഒ": "o", "ഓ": "o", "ഔ": "au",
}

_CONSONANTS: dict[str, str] = {
    # Devanagari
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f",
    # Tamil
    "க": "k", "ங": "ng", "ச": "ch", "ஜ": "j", "ஞ": "ny",
    "ட": "t", "ண": "n", "த": "th", "ந": "n", "ன": "n",
    "ப": "p", "ம": "m", "ய": "y", "ர": "r", "ற": "r",
    "ல": "l", "ள": "l", "ழ": "zh", "வ": "v", "ஶ": "sh",
    "ஷ": "sh", "ஸ": "s", "ஹ": "h",
    # Telugu
    "క": "k", "ఖ": "kh", "గ": "g", "ఘ": "gh", "ఙ": "ng",
    "చ": "ch", "ఛ": "chh", "జ": "j", "ఝ": "jh", "ఞ": "ny",
    "ట": "t", "ఠ": "th", "డ": "d", "ఢ": "dh", "ణ": "n",
    "త": "t", "థ": "th", "ద": "d", "ధ": "dh", "న": "n",
    "ప": "p", "ఫ": "ph", "బ": "b", "భ": "bh", "మ": "m",
    "య": "y", "ర": "r", "ఱ": "r", "ల": "l", "ళ": "l", "వ": "v",
    "శ": "sh", "ష": "sh", "స": "s", "హ": "h",
    # Kannada
    "ಕ": "k", "ಖ": "kh", "ಗ": "g", "ಘ": "gh", "ಙ": "ng",
    "ಚ": "ch", "ಛ": "chh", "ಜ": "j", "ಝ": "jh", "ಞ": "ny",
    "ಟ": "t", "ಠ": "th", "ಡ": "d", "ಢ": "dh", "ಣ": "n",
    "ತ": "t", "ಥ": "th", "ದ": "d", "ಧ": "dh", "ನ": "n",
    "ಪ": "p", "ಫ": "ph", "ಬ": "b", "ಭ": "bh", "ಮ": "m",
    "ಯ": "y", "ರ": "r", "ಱ": "r", "ಲ": "l", "ಳ": "l", "ವ": "v",
    "ಶ": "sh", "ಷ": "sh", "ಸ": "s", "ಹ": "h",
    # Malayalam
    "ക": "k", "ഖ": "kh", "ഗ": "g", "ഘ": "gh", "ങ": "ng",
    "ച": "ch", "ഛ": "chh", "ജ": "j", "ഝ": "jh", "ഞ": "ny",
    "ട": "t", "ഠ": "th", "ഡ": "d", "ഢ": "dh", "ണ": "n",
    "ത": "t", "ഥ": "th", "ദ": "d", "ധ": "dh", "ന": "n", "ഩ": "n",
    "പ": "p", "ഫ": "ph", "ബ": "b", "ഭ": "bh", "മ": "m",
    "യ": "y", "ര": "r", "റ": "r", "ല": "l", "ള": "l", "ഴ": "zh", "വ": "v",
    "ശ": "sh", "ഷ": "sh", "സ": "s", "ഹ": "h",
}

_MATRAS: dict[str, str] = {
    # Devanagari
    "ा": "a", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    # Tamil
    "ா": "a", "ி": "i", "ீ": "ee", "ு": "u", "ூ": "oo",
    "ெ": "e", "ே": "e", "ை": "ai", "ொ": "o", "ோ": "o", "ௌ": "au",
    # Telugu
    "ా": "a", "ి": "i", "ీ": "ee", "ు": "u", "ూ": "oo", "ృ": "ri",
    "ె": "e", "ే": "e", "ై": "ai", "ొ": "o", "ో": "o", "ౌ": "au",
    # Kannada
    "ಾ": "a", "ಿ": "i", "ೀ": "ee", "ು": "u", "ೂ": "oo", "ೃ": "ri",
    "ೆ": "e", "ೇ": "e", "ೈ": "ai", "ೊ": "o", "ೋ": "o", "ೌ": "au",
    # Malayalam
    "ാ": "a", "ി": "i", "ീ": "ee", "ു": "u", "ൂ": "oo", "ൃ": "ri",
    "െ": "e", "േ": "e", "ൈ": "ai", "ൊ": "o", "ോ": "o", "ൗ": "au", "ൌ": "au",
}

_VIRAMAS = {"्", "்", "్", "್", "്"}
_ANUSVARAS = {"ं": "n", "ँ": "n", "ஂ": "m", "ం": "m", "ಂ": "m", "ം": "m"}
_VISARGAS = {"ः", "ஃ", "ః", "ಃ", "ഃ"}
_NUKTA = "\u093c"


def transliterate_to_latin(text: str) -> str:
    """Transliterate Hindi, Tamil, Telugu, Kannada, and Malayalam text into Latin."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", normalize_indic_digits(text))
    # Special Malayalam chillu letters
    chillu_map = {"ൺ": "n", "ൻ": "n", "ർ": "r", "ൽ": "l", "ൾ": "l", "ൿ": "k"}
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in chillu_map:
            out.append(chillu_map[ch])
            i += 1
            continue
        if i + 1 < n and text[i + 1] == _NUKTA and (ch + _NUKTA) in _CONSONANTS:
            cons = _CONSONANTS[ch + _NUKTA]
            i += 2
        elif ch in _CONSONANTS:
            cons = _CONSONANTS[ch]
            i += 1
        elif ch in _INDEPENDENT_VOWELS:
            out.append(_INDEPENDENT_VOWELS[ch])
            i += 1
            continue
        elif ch in _MATRAS:
            out.append(_MATRAS[ch])
            i += 1
            continue
        elif ch in _VIRAMAS or ch in _VISARGAS:
            i += 1
            continue
        elif ch in _ANUSVARAS:
            out.append(_ANUSVARAS[ch])
            i += 1
            continue
        else:
            out.append(ch)
            i += 1
            continue

        # We just consumed a consonant (`cons`); check following matra/virama
        if i < n and text[i] in _VIRAMAS:
            out.append(cons)
            i += 1
        elif i < n and text[i] in _MATRAS:
            out.append(cons + _MATRAS[text[i]])
            i += 1
        else:
            # Schwa deletion at word end for Devanagari/Indic names (e.g. सुरेश -> suresh)
            next_is_word_end = i >= n or text[i].isspace() or not (
                text[i] in _CONSONANTS or text[i] in _ANUSVARAS or text[i] in _MATRAS
            )
            if next_is_word_end:
                out.append(cons)
            else:
                out.append(cons + "a")

    result = "".join(out)
    return result


def _tamil_soft_variants(norm_name: str) -> str:
    """Map Dravidian intervocalic/initial 'ch' to 's' for loanword matching (e.g. சுரேஷ் -> suresh)."""
    return re.sub(r"\bch", "s", norm_name)


def normalize_name(name: str) -> str:
    """Normalize and transliterate a customer name for matching and storage."""
    latin = transliterate_to_latin(name or "")
    latin = latin.lower()
    latin = re.sub(r"[^a-z0-9\s]", " ", latin)
    latin = re.sub(r"\s+", " ", latin).strip()
    return latin


def _phonetic_simplify(norm_name: str) -> str:
    """Reduce common Indian transliteration spelling variations (ee->i, oo->u, aa->a, th->t)."""
    s = norm_name
    s = s.replace("aa", "a").replace("ee", "i").replace("oo", "u")
    s = s.replace("sh", "s").replace("th", "t").replace("dh", "d")
    s = s.replace("bh", "b").replace("ph", "f").replace("kh", "k")
    s = s.replace("w", "v").replace("z", "j")
    s = re.sub(r"(.)\1+", r"\1", s)
    return s


# ---------------------------------------------------------------------------
# Customer Resolution
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CustomerMatch:
    customer: Customer
    score: float
    match_type: Literal["EXACT", "PREFIX", "FUZZY"]


@dataclass(frozen=True)
class ResolutionResult:
    status: Literal["EXACT", "AMBIGUOUS", "SUGGESTED", "NONE"]
    query: str
    normalized_query: str
    matches: list[CustomerMatch]
    selected: Customer | None = None


def _score_customer(norm_query: str, cust: Customer) -> tuple[float, Literal["EXACT", "PREFIX", "FUZZY"]]:
    cand = cust.name_normalized or normalize_name(cust.name)
    if not norm_query or not cand:
        return 0.0, "FUZZY"

    if norm_query == cand:
        return 1.0, "EXACT"

    q_phon = _phonetic_simplify(norm_query)
    q_soft = _phonetic_simplify(_tamil_soft_variants(norm_query))
    c_phon = _phonetic_simplify(cand)
    c_soft = _phonetic_simplify(_tamil_soft_variants(cand))
    if q_phon == c_phon or q_soft == c_soft or q_soft == c_phon or q_phon == c_soft:
        return 0.97, "EXACT"

    q_tokens = norm_query.split()
    c_tokens = cand.split()

    # Single-token query matching first token of multi-token customer ("Suresh" -> "Suresh Kumar")
    if len(q_tokens) == 1 and c_tokens:
        qt_soft = _phonetic_simplify(_tamil_soft_variants(q_tokens[0]))
        ct_phon = _phonetic_simplify(c_tokens[0])
        if (
            q_tokens[0] == c_tokens[0]
            or _phonetic_simplify(q_tokens[0]) == ct_phon
            or qt_soft == ct_phon
        ):
            return 0.88, "PREFIX"
        if c_tokens[0].startswith(q_tokens[0]) and len(q_tokens[0]) >= 3:
            return 0.82, "PREFIX"

    if cand.startswith(norm_query + " "):
        return 0.88, "PREFIX"

    seq_raw = SequenceMatcher(None, norm_query, cand).ratio()
    seq_phon = max(
        SequenceMatcher(None, q_phon, c_phon).ratio(),
        SequenceMatcher(None, q_soft, c_phon).ratio(),
    )

    # Also compare first token similarity for multi-word names like "Ravi" vs "Ravi Sharma"
    token_best = 0.0
    for ct in c_tokens:
        token_best = max(token_best, SequenceMatcher(None, q_phon, _phonetic_simplify(ct)).ratio())
    if len(q_tokens) == 1 and token_best >= 0.85:
        seq_phon = max(seq_phon, token_best * 0.92)

    score = round(max(seq_raw, seq_phon), 4)
    return score, "FUZZY"


def resolve_customer(
    query_name: str,
    customers: list[Customer],
    threshold: float = 0.62,
) -> ResolutionResult:
    """Resolve a spoken/typed customer name against the shop's customer list.

    - Returns EXACT when there is a single clear exact/unique match.
    - Returns AMBIGUOUS when multiple strong candidates compete (e.g. Suresh vs Suresh Kumar).
    - Returns SUGGESTED when there is a fuzzy match below exact confidence.
    - Returns NONE when no customer meets `threshold`.
    """
    norm_query = normalize_name(query_name)
    if not norm_query:
        return ResolutionResult(
            status="NONE",
            query=query_name,
            normalized_query="",
            matches=[],
            selected=None,
        )

    scored: list[CustomerMatch] = []
    for cust in customers:
        score, mtype = _score_customer(norm_query, cust)
        if score >= threshold:
            scored.append(CustomerMatch(customer=cust, score=score, match_type=mtype))

    scored.sort(key=lambda m: (-m.score, m.customer.name.lower()))
    if not scored:
        return ResolutionResult(
            status="NONE",
            query=query_name,
            normalized_query=norm_query,
            matches=[],
            selected=None,
        )

    top = scored[0]
    # Check for ambiguity: multiple candidates >= 0.80 (e.g. Suresh exact + Suresh Kumar prefix)
    # or multiple non-exact candidates within 0.12 of the top score
    strong_candidates = [m for m in scored if m.score >= 0.80]
    if len(strong_candidates) > 1:
        return ResolutionResult(
            status="AMBIGUOUS",
            query=query_name,
            normalized_query=norm_query,
            matches=scored[:5],
            selected=None,
        )

    if top.match_type == "EXACT" or top.score >= 0.90:
        # Even if top is 0.92, check if second is very close
        if len(scored) > 1 and (top.score - scored[1].score) <= 0.08:
            return ResolutionResult(
                status="AMBIGUOUS",
                query=query_name,
                normalized_query=norm_query,
                matches=scored[:5],
                selected=None,
            )
        return ResolutionResult(
            status="EXACT",
            query=query_name,
            normalized_query=norm_query,
            matches=scored[:5],
            selected=top.customer,
        )

    close_candidates = [m for m in scored if (top.score - m.score) <= 0.10]
    if len(close_candidates) > 1:
        return ResolutionResult(
            status="AMBIGUOUS",
            query=query_name,
            normalized_query=norm_query,
            matches=scored[:5],
            selected=None,
        )

    return ResolutionResult(
        status="SUGGESTED",
        query=query_name,
        normalized_query=norm_query,
        matches=scored[:5],
        selected=top.customer,
    )


# ---------------------------------------------------------------------------
# Multilingual UI Labels (6 languages with English fallback)
# ---------------------------------------------------------------------------

_UI_STRINGS: dict[str, dict[str, str]] = {
    "app_tagline": {
        "en": "Speak. Confirm. Trust your ledger.",
        "hi": "बोलें। पक्का करें। अपने खाते पर भरोसा करें।",
        "ta": "பேசுங்கள். உறுதிப்படுத்துங்கள். கணக்கை நம்புங்கள்.",
        "te": "మాట్లాడండి. నిర్ధారించండి. మీ ఖాతాను నమ్మండి.",
        "kn": "ಮಾತನಾಡಿ. ದೃಢೀಕರಿಸಿ. ನಿಮ್ಮ ಖಾತೆಯನ್ನು ನಂಬಿ.",
        "ml": "സംസാരിക്കൂ. ഉറപ്പാക്കൂ. കണക്കിൽ വിശ്വസിക്കൂ.",
    },
    "nav_voice": {
        "en": "Voice Assistant",
        "hi": "वॉइस असिस्टेंट",
        "ta": "குரல் உதவியாளர்",
        "te": "వాయిస్ అసిస్టెంట్",
        "kn": "ಧ್ವನಿ ಸಹಾಯಕ",
        "ml": "വോയ്സ് അസിസ്റ്റന്റ്",
    },
    "nav_dashboard": {
        "en": "Dashboard",
        "hi": "डैशबोर्ड",
        "ta": "முகப்பு",
        "te": "డ్యాష్‌బోర్డ్",
        "kn": "ಡ್ಯಾಶ್‌ಬೋರ್ಡ್",
        "ml": "ഡാഷ്‌ബോർഡ്",
    },
    "nav_customers": {
        "en": "Customers",
        "hi": "ग्राहक",
        "ta": "வாடிக்கையாளர்கள்",
        "te": "కస్టమర్లు",
        "kn": "ಗ್ರಾಹಕರು",
        "ml": "ഉപഭോക്താക്കൾ",
    },
    "nav_ledger": {
        "en": "Ledger",
        "hi": "खाता बही",
        "ta": "கணக்குப் புத்தகம்",
        "te": "ఖాతా పుస్తకం",
        "kn": "ಲೆಡ್ಜರ್",
        "ml": "ലഡ്ജർ",
    },
    "nav_statements": {
        "en": "Statements",
        "hi": "स्टेटमेंट / रिमाइंडर",
        "ta": "அறிக்கை / நினைவூட்டல்",
        "te": "స్టేట్‌మెంట్ / రిమైండర్",
        "kn": "ಸ್ಟೇಟ್‌ಮೆಂಟ್ / ಜ್ಞಾಪನೆ",
        "ml": "സ്റ്റേറ്റ്മെന്റ് / റിമൈൻഡർ",
    },
    "nav_settings": {
        "en": "Settings",
        "hi": "सेटिंग्स",
        "ta": "அமைப்புகள்",
        "te": "సెట్టింగులు",
        "kn": "ಸೆಟ್ಟಿಂಗ್‌ಗಳು",
        "ml": "സെറ്റിംഗുകൾ",
    },
    "tap_to_speak": {
        "en": "Tap mic & speak (up to 15 seconds)",
        "hi": "माइक दबाएं और बोलें (15 सेकंड तक)",
        "ta": "மைக்கை அழுத்தி பேசுங்கள் (15 வினாடிகள்)",
        "te": "మైక్ నొక్కి మాట్లాడండి (15 సెకన్ల వరకు)",
        "kn": "ಮೈಕ್ ಒತ್ತಿ ಮಾತನಾಡಿ (15 ಸೆಕೆಂಡುಗಳು)",
        "ml": "മൈക്ക് അമർത്തി സംസാരിക്കൂ (15 സെക്കൻഡ്)",
    },
    "confirm_save": {
        "en": "Confirm & Save",
        "hi": "पक्का करें और सेव करें",
        "ta": "உறுதி செய்து சேமிக்கவும்",
        "te": "నిర్ధారించి సేవ్ చేయండి",
        "kn": "ದೃಢೀಕರಿಸಿ ಮತ್ತು ಉಳಿಸಿ",
        "ml": "ഉറപ്പാക്കി സേവ് ചെയ്യുക",
    },
    "cancel": {
        "en": "Cancel",
        "hi": "रद्द करें",
        "ta": "ரத்து செய்",
        "te": "రద్దు చేయండి",
        "kn": "ರದ್ದುಮಾಡಿ",
        "ml": "റദ്ദാക്കുക",
    },
    "retry": {
        "en": "Retry",
        "hi": "फिर से कोशिश करें",
        "ta": "மீண்டும் முயற்சி",
        "te": "మళ్ళీ ప్రయత్నించండి",
        "kn": "ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ",
        "ml": "വീണ്ടും ശ്രമിക്കുക",
    },
    "total_outstanding": {
        "en": "Total Outstanding",
        "hi": "कुल बकाया",
        "ta": "மொத்த பாக்கி",
        "te": "మొత్తం బాకీ",
        "kn": "ಒಟ್ಟು ಬಾಕಿ",
        "ml": "ആകെ ബാക്കി",
    },
    "credit_today": {
        "en": "Credit Today",
        "hi": "आज का उधार",
        "ta": "இன்றைய கடன்",
        "te": "నేటి అప్పు",
        "kn": "ಇಂದಿನ ಉದರಿ",
        "ml": "ഇന്നത്തെ കടം",
    },
    "payments_today": {
        "en": "Payments Today",
        "hi": "आज की वसूली",
        "ta": "இன்றைய வரவு",
        "te": "నేటి వసూలు",
        "kn": "ಇಂದಿನ ಪಾವತಿ",
        "ml": "ഇന്നത്തെ വരവ്",
    },
    "open_whatsapp": {
        "en": "Open WhatsApp",
        "hi": "WhatsApp खोलें",
        "ta": "WhatsApp திறக்கவும்",
        "te": "WhatsApp తెరవండి",
        "kn": "WhatsApp ತೆರೆಯಿರಿ",
        "ml": "WhatsApp തുറക്കുക",
    },
}


def t(key: str, lang: str = "en") -> str:
    """Return a localized UI string with English fallback."""
    entry = _UI_STRINGS.get(key)
    if not entry:
        return key
    return entry.get(lang) or entry["en"]
