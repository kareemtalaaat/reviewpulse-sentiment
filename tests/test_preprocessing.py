"""Tests for the shared preprocessing function.

Run with:  python tests/test_preprocessing.py     (or: pytest tests)

The brief asks for at least five assert-based tests, including one that proves
numbers and negations survive.  Each test names the behaviour it protects.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from preprocessing import clean_text, is_usable, normalize_arabic, redact_pii  # noqa: E402


def test_numbers_and_negations_survive() -> None:
    """A messy English review keeps its number and its negation."""
    raw = "GREAT!!! but NOT worth 1000 EGP!!!!"
    cleaned = clean_text(raw)
    assert "1000" in cleaned, cleaned
    assert "not" in cleaned.split(), cleaned
    assert "!!!" not in cleaned


def test_repeated_letters_and_caps() -> None:
    assert clean_text("Sooooo GOOOOD") == "soo good"


def test_arabic_normalisation() -> None:
    """Diacritics, tatweel and alef variants collapse to one form."""
    assert normalize_arabic("الخِدْمَةُ") == "الخدمه"
    assert normalize_arabic("جـــودة") == "جوده"
    assert normalize_arabic("أحمد إبراهيم آدم") == "احمد ابراهيم ادم"


def test_english_is_untouched_by_arabic_normalisation() -> None:
    assert normalize_arabic("Great service, 5 stars") == "Great service, 5 stars"


def test_links_and_contact_details_are_removed() -> None:
    cleaned = clean_text("Great! see https://shop.example/reviews/123 for details")
    assert "http" not in cleaned and "urltoken" in cleaned
    redacted = redact_pii("write to sam@example.com or call +20 100 123 4567")
    assert "sam@example.com" not in redacted
    assert "<EMAIL>" in redacted and "<PHONE>" in redacted


def test_negation_marking_is_optional_and_local() -> None:
    plain = clean_text("the service was not good at all")
    marked = clean_text("the service was not good at all", mark_negation=True)
    assert "not_good" not in plain
    assert "NOT_good" in marked.split()


def test_unusable_rows_are_rejected() -> None:
    assert not is_usable("")
    assert not is_usable("!!!!")
    assert not is_usable("12345")
    assert is_usable("مش حلو")


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print(f"PASS {name}")
    print("all preprocessing tests passed")
