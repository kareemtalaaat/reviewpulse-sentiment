from src.negation import NegationNormalizer


def test_english_negation_stops_at_contrast():
    result = NegationNormalizer().transform(["not good but very useful"])
    assert result == ["not neg_good but very useful"]


def test_arabic_negation():
    result = NegationNormalizer().transform(["مش سهل لكن مفيد"])
    assert result == ["مش neg_سهل لكن مفيد"]


def test_contraction():
    result = NegationNormalizer().transform(["It doesn't work"])
    assert result == ["it not neg_work"]
