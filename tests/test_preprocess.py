from src import preprocess


def test_diacritics_and_tatweel_removed():
    assert preprocess.strip_diacritics("مُمْتَاز") == "ممتاز"
    assert preprocess.strip_diacritics("جميييييل") == "جميييييل"
    assert preprocess.strip_diacritics("جميـــل") == "جميل"


def test_alef_and_yeh_variants_unified():
    assert preprocess.unify_arabic_letters("أحمد") == "احمد"
    assert preprocess.unify_arabic_letters("إلى") == "الي"
    assert preprocess.unify_arabic_letters("مدرسة") == "مدرسه"


def test_clean_lowercases_and_drops_urls_punctuation():
    assert preprocess.clean("FAST!!! http://x.co/a Great") == "fast great"


def test_clean_keeps_arabic_letters():
    out = preprocess.clean("التوصيل ممتاز!")
    assert "التوصيل" in out and "ممتاز" in out


def test_build_applies_steps_in_order():
    fn = preprocess.build(["clean", "arabic_norm"])
    assert fn("مُمْتَاز جداً!") == "ممتاز جدا"
    assert preprocess.build([])("Keep THIS!") == "Keep THIS!"


def test_unknown_step_rejected():
    try:
        preprocess.build(["clean", "stemming"])
    except ValueError as exc:
        assert "stemming" in str(exc)
    else:
        raise AssertionError("unknown step should raise")


def test_normalizer_is_a_transformer():
    norm = preprocess.TextNormalizer(["clean"])
    norm.fit(["a"])
    assert norm.transform(["Hello WORLD"]) == ["hello world"]
