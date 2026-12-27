"""Text cleaning for ReviewPulse.

One cleaning function is shared by the baselines, the transformer and the
prediction script, so there is no copy-pasted preprocessing anywhere in the
project.  Every step is here for a reason that is written next to it, and the
raw text is never overwritten: `clean_text` returns a new string and the
callers write it to a separate column.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------- regexes ----
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# Deliberately broad: a review that carries a real phone number is worth
# over-redacting, and the mask only ever replaces digits and separators.
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)")
HTML_RE = re.compile(r"<[^>]+>")
MULTISPACE_RE = re.compile(r"\s+")

# Arabic diacritics (harakat), the Quranic annotation marks and tatweel.
ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL_RE = re.compile(r"\u0640+")
# Alef variants (أ إ آ ٱ) -> bare alef, alef maqsura (ى) -> yaa, taa marbuta (ة) -> haa.
ALEF_RE = re.compile(r"[\u0622\u0623\u0625\u0671]")
ALEF_MAQSURA_RE = re.compile(r"\u0649")
TAA_MARBUTA_RE = re.compile(r"\u0629")

# Repeated characters: "sooooo" / "حلوووو" -> three, which keeps the emphasis
# but stops the vectorizer treating every spelling as a new token.
REPEAT_RE = re.compile(r"([^\d\W])\1{2,}")   # letters only: "1000" must not become "100"

# Negation cues are kept in the text (a stop-word list that drops them would
# turn "not good" into "good"), and can optionally be marked so that the
# token after the cue is visibly in its scope.
EN_NEGATION_CUES = {"not", "no", "never", "without", "hardly", "barely", "isn't", "wasn't",
                    "don't", "doesn't", "didn't", "can't", "couldn't", "won't", "wouldn't",
                    "ain't", "nothing", "none", "neither", "nor"}
AR_NEGATION_CUES = {"لا", "لم", "لن", "ليس", "ليست", "مش", "ما", "مفيش", "بدون", "غير", "ماعدا"}

PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06FF]")


def redact_pii(text: str) -> str:
    """Replace e-mail addresses and phone numbers with placeholders.

    Reviews sometimes carry a real person's contact details; the project is
    not allowed to share them, so they are masked before any text leaves the
    raw data file (and before any text is written into a committed artefact).
    """
    text = EMAIL_RE.sub("<EMAIL>", text)
    text = PHONE_RE.sub("<PHONE>", text)
    return text


def normalize_arabic(text: str) -> str:
    """Normalise Arabic orthography without touching English characters.

    Diacritics and tatweel are decoration that changes the token string but
    not the meaning; the alef/yaa/taa-marbuta variants are spelling
    differences of the same word.  Normalising them lets the word-level
    vectorizer see one form instead of five.
    """
    text = ARABIC_DIACRITICS_RE.sub("", text)
    text = TATWEEL_RE.sub("", text)
    text = ALEF_RE.sub("\u0627", text)
    text = ALEF_MAQSURA_RE.sub("\u064A", text)
    text = TAA_MARBUTA_RE.sub("\u0647", text)
    return text


def _mark_negation_scope(tokens: list[str]) -> list[str]:
    """Prefix the token that follows a negation cue with NOT_.

    "not good" becomes "not NOT_good" for the bag-of-words models, which
    otherwise see "good" and vote positive.  The cue itself stays in the text.
    """
    out: list[str] = []
    in_scope = 0
    for tok in tokens:
        lowered = tok.lower()
        if in_scope:
            out.append("NOT_" + tok)
            in_scope -= 1
            continue
        out.append(tok)
        if lowered in EN_NEGATION_CUES or tok in AR_NEGATION_CUES:
            in_scope = 2
    return out


def clean_text(text: str, mark_negation: bool = False) -> str:
    """Return the cleaned version of a review; the raw text is left alone.

    Steps and reasons
    -----------------
    1. HTML tags removed        - markup is not language and carries no sentiment.
    2. URLs replaced by a token - a link is a signal but its spelling is noise.
    3. Lowercase                - "Good" and "good" are the same word.
    4. Arabic normalisation     - spelling variants of the same word merge.
    5. Repeated letters capped  - "sooooo" -> "soo", keeps emphasis, fewer tokens.
    6. Punctuation removed      - "!!!" carries intensity the bag-of-words models
                                  cannot weight; the transformer sees raw text anyway.
    7. Numbers kept             - "1000 EGP" and "2 days" are evidence, not noise.
    8. Whitespace collapsed     - the models split on whitespace.
    """
    if text is None:
        return ""
    text = str(text)
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" urltoken ", text)
    text = text.lower()
    text = normalize_arabic(text)
    text = REPEAT_RE.sub(r"\1\1", text)
    text = PUNCT_RE.sub(" ", text)
    text = MULTISPACE_RE.sub(" ", text).strip()
    if mark_negation:
        text = " ".join(_mark_negation_scope(text.split()))
    return text


def is_usable(text: str) -> bool:
    """Reject rows with no letters left (emoji-only, numbers-only, empty)."""
    cleaned = clean_text(text)
    return len(cleaned) >= 2 and any(ch.isalpha() for ch in cleaned)
