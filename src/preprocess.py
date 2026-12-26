"""Documented Arabic + English text normalisation, one switch per step. Every step is a separate function so `src/train.py` can measure whether it helps rather than assume it does. The Arabic steps matter because Arabic review text is written with optional diacritics and with letter variants that mean the same thing (alef with hamza vs bare alef), so an unnormalised vocabulary is larger than the signal needs."""
import re
import unicodedata

                                                                                   
ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
ARABIC_LETTER_VARIANTS = {
    "\u0623": "\u0627",                                 
    "\u0625": "\u0627",                                 
    "\u0622": "\u0627",                                
    "\u0649": "\u064a",                              
    "\u0629": "\u0647",                              
}
URLS = re.compile(r"https?://\S+|www\.\S+")
NON_WORD = re.compile(r"[^\w\s\u0600-\u06ff]", flags=re.UNICODE)
WHITESPACE = re.compile(r"\s+")


def strip_diacritics(text):
    """Remove Arabic diacritics and tatweel. No effect on English text."""
    return ARABIC_DIACRITICS.sub("", text)


def unify_arabic_letters(text):
    """Map alef/yeh/teh-marbuta variants to one form each."""
    return "".join(ARABIC_LETTER_VARIANTS.get(ch, ch) for ch in text)


def clean(text):
    """Lowercase, drop URLs, punctuation and digits, collapse whitespace. Applied to both languages. Letters outside Latin and Arabic are kept, so the function does not silently delete a script it was not written for."""
    text = unicodedata.normalize("NFKC", text)
    text = URLS.sub(" ", text)
    text = text.lower()
    text = NON_WORD.sub(" ", text)
    text = WHITESPACE.sub(" ", text).strip()
    return text


def build(steps):
    """Return a function applying the named steps in order. Steps: clean, arabic_norm. The order is fixed (clean, then Arabic letter and diacritic normalisation) so the ablation differs only by the step added."""
    unknown = set(steps) - {"clean", "arabic_norm"}
    if unknown:
        raise ValueError(f"unknown preprocessing steps: {sorted(unknown)}")

    def apply(text):
        out = str(text)
        if "clean" in steps:
            out = clean(out)
        if "arabic_norm" in steps:
            out = unify_arabic_letters(strip_diacritics(out))
        return out

    return apply


class TextNormalizer:
    """sklearn-compatible wrapper: applies the chosen steps element by element."""

    def __init__(self, steps):
        self.steps = steps

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        fn = build(self.steps)                                                         
        return [fn(doc) for doc in X]

    def get_params(self, deep=True):
        return {"steps": self.steps}

    def set_params(self, **params):
        if "steps" in params:
            self.steps = params["steps"]
        return self
