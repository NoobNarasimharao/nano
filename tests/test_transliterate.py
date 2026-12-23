from data.transliterate import TeluguTransliterator


def test_enti():

    engine = TeluguTransliterator()

    assert engine.transliterate(
        "ఏంటి"
    ) == "enti"


def test_eppudu():

    engine = TeluguTransliterator()

    assert engine.transliterate(
        "ఎప్పుడు"
    ) == "eppudu"


def test_ippudu():

    engine = TeluguTransliterator()

    assert engine.transliterate(
        "ఇప్పుడు"
    ) == "ippudu"


def test_sentence():

    engine = TeluguTransliterator()

    assert engine.transliterate(
        "నువ్వు ఇప్పుడు ఎక్కడ ఉన్నావు?"
    ) == "nuvvu ippudu ekkada unnavu?"


def test_english_preserved():

    engine = TeluguTransliterator()

    assert engine.transliterate(
        "Python Java C++"
    ) == "Python Java C++"


def test_mixed_language():

    engine = TeluguTransliterator()

    assert engine.transliterate(
        "Python అంటే ఏంటి?"
    ) == "Python ante enti?"


def test_numbers():

    engine = TeluguTransliterator()

    assert engine.transliterate(
        "12345"
    ) == "12345"


def test_telugu_digits():

    engine = TeluguTransliterator()

    assert engine.transliterate(
        "౧౨౩"
    ) == "123"


def test_empty():

    engine = TeluguTransliterator()

    assert engine.transliterate("") == ""


def test_whitespace():

    engine = TeluguTransliterator()

    assert engine.transliterate(
        "నేను  \n\t నువ్వు"
    ) == "nenu  \n\t nuvvu"


def test_virama():

    engine = TeluguTransliterator()

    assert engine.rule_based(
        "క్"
    ) == "k"


def test_vowel_sign():

    engine = TeluguTransliterator()

    assert engine.rule_based(
        "కా"
    ) == "kaa"


def test_informal_variation():

    engine = TeluguTransliterator(seed=42)

    result = engine.transliterate(
        "ఎప్పుడు",
        informal=True,
        variation_probability=1.0
    )

    assert result == "epudu"


def test_deterministic():

    first = TeluguTransliterator(seed=42)

    second = TeluguTransliterator(seed=42)

    text = "నువ్వు ఇప్పుడు ఎక్కడ ఉన్నావు?"

    assert first.transliterate(
        text,
        informal=True
    ) == second.transliterate(
        text,
        informal=True
    )