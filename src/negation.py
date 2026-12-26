import re

from sklearn.base import BaseEstimator, TransformerMixin

from src.preprocess import build


NEGATORS = {"not", "no", "never", "without", "لا", "لم", "مش", "ليس", "مفيش", "غير"}
STOPS = {"but", "however", "لكن", "بس", "ولكن"}


class NegationNormalizer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        normalize = build(["clean", "arabic_norm"])
        result = []
        for text in X:
            text = re.sub(r"\b(can|won|don|doesn|didn|isn|aren|wasn|weren|couldn|wouldn|shouldn)['’]t\b",
                          "not", str(text), flags=re.IGNORECASE)
            words = normalize(text).split()
            output = []
            remaining = 0
            for word in words:
                if word in STOPS:
                    remaining = 0
                if word in NEGATORS:
                    output.append(word)
                    remaining = 2
                elif remaining:
                    output.append("neg_" + word)
                    remaining -= 1
                else:
                    output.append(word)
            result.append(" ".join(output))
        return result
