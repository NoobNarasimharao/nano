import json
import random
import unicodedata

from pathlib import Path
from collections import defaultdict, Counter

import regex


VOWELS = {
    "అ": "a",
    "ఆ": "aa",
    "ఇ": "i",
    "ఈ": "ee",
    "ఉ": "u",
    "ఊ": "oo",
    "ఋ": "ru",
    "ౠ": "roo",
    "ఌ": "lu",
    "ౡ": "loo",
    "ఎ": "e",
    "ఏ": "e",
    "ఐ": "ai",
    "ఒ": "o",
    "ఓ": "oo",
    "ఔ": "au"
}


CONSONANTS = {
    "క": "k",
    "ఖ": "kh",
    "గ": "g",
    "ఘ": "gh",
    "ఙ": "ng",

    "చ": "ch",
    "ఛ": "chh",
    "జ": "j",
    "ఝ": "jh",
    "ఞ": "ny",

    "ట": "t",
    "ఠ": "th",
    "డ": "d",
    "ఢ": "dh",
    "ణ": "n",

    "త": "t",
    "థ": "th",
    "ద": "d",
    "ధ": "dh",
    "న": "n",

    "ప": "p",
    "ఫ": "ph",
    "బ": "b",
    "భ": "bh",
    "మ": "m",

    "య": "y",
    "ర": "r",
    "ల": "l",
    "వ": "v",

    "శ": "sh",
    "ష": "sh",
    "స": "s",
    "హ": "h",

    "ళ": "l",
    "ఱ": "r",
    "ఴ": "l"
}


VOWEL_SIGNS = {
    "ా": "aa",
    "ి": "i",
    "ీ": "ee",
    "ు": "u",
    "ూ": "oo",
    "ృ": "ru",
    "ౄ": "roo",
    "ె": "e",
    "ే": "e",
    "ై": "ai",
    "ొ": "o",
    "ో": "oo",
    "ౌ": "au",
    "ౢ": "lu",
    "ౣ": "loo"
}


SPECIAL = {
    "ం": "m",
    "ఁ": "n",
    "ః": "h",
    "ఀ": "n"
}


DIGITS = {
    chr(0x0C66 + i): str(i)
    for i in range(10)
}


VIRAMA = "్"


WORD_PATTERN = regex.compile(
    r"[\p{Script=Telugu}\u200c\u200d]+"
)


# Curated common conversational spellings.
# These are preferred spellings, not translations.

COMMON_WORDS = {
    "ఏంటి": "enti",
    "ఏమిటి": "emiti",
    "ఏమి": "emi",
    "ఏం": "em",

    "ఎప్పుడు": "eppudu",
    "ఇప్పుడు": "ippudu",
    "ఎక్కడ": "ekkada",
    "ఇక్కడ": "ikkada",
    "అక్కడ": "akkada",

    "ఎందుకు": "enduku",
    "ఎలా": "ela",

    "నేను": "nenu",
    "నువ్వు": "nuvvu",
    "మీరు": "meeru",
    "నాకు": "naaku",
    "నీకు": "neeku",

    "అవును": "avunu",
    "కాదు": "kaadu",
    "లేదు": "ledu",
    "ఉంది": "undi",

    "ఉన్నావు": "unnavu",
    "ఉన్నారు": "unnaru",
    "ఉన్నాను": "unnanu",

    "చెప్పు": "cheppu",
    "చెప్పండి": "cheppandi",
    "చేయి": "cheyi",

    "చేస్తున్నావు": "chestunnavu",
    "చేస్తున్నాను": "chestunnanu",
    "చేస్తున్నారు": "chestunnaru",

    "తెలుగు": "telugu",
    "నమస్కారం": "namaskaram",
    "బాగున్నాను": "bagunnanu",

    "రేపు": "repu",
    "నిన్న": "ninna",
    "ఈరోజు": "eroju",

    "కొంచెం": "konchem",
    "అర్థం": "ardham",
    "కాలేదు": "kaaledu",
    "అంటే": "ante",

    "పేరు": "peru",
    "చాలా": "chaala",
    "మంచి": "manchi",
    "సరే": "sare"
}


VARIATIONS = {
    "enti": [
        "yenti",
        "entii"
    ],

    "ippudu": [
        "ipudu",
        "ippuduu"
    ],

    "eppudu": [
        "epudu"
    ],

    "nuvvu": [
        "nuvu",
        "nuv"
    ],

    "meeru": [
        "miru"
    ],

    "naaku": [
        "naku"
    ],

    "neeku": [
        "niku"
    ],

    "avunu": [
        "aunu",
        "avnu"
    ],

    "ledu": [
        "ledhu"
    ],

    "kaadu": [
        "kadu"
    ],

    "cheppu": [
        "chepu"
    ],

    "unnavu": [
        "unnav",
        "unav"
    ],

    "chestunnavu": [
        "chestunnav",
        "chesthunav",
        "chestunav"
    ],

    "chaala": [
        "chala"
    ],

    "kaaledu": [
        "kaledu",
        "kaledhu"
    ],

    "konchem": [
        "koncham"
    ]
}


class TeluguTransliterator:

    def __init__(
        self,
        lexicon_path=None,
        seed=42
    ):

        self.lexicon = {}

        self.random = random.Random(seed)

        if lexicon_path is not None:

            self.load_lexicon(lexicon_path)

    def load_lexicon(self, path):

        path = Path(path)

        if not path.exists():

            raise FileNotFoundError(path)

        frequencies = defaultdict(Counter)

        print("Loading transliteration lexicon...")

        with path.open(
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                record = json.loads(line)

                native = record["native"]
                roman = record["roman"]

                frequencies[native][roman] += 1

        for native, variants in frequencies.items():

            ordered = sorted(
                variants,
                key=lambda word: (
                    -variants[word],
                    len(word),
                    word
                )
            )

            self.lexicon[native] = tuple(
                ordered[:5]
            )

        print(
            "Lexicon words:",
            len(self.lexicon)
        )

    @staticmethod
    def normalize(text):

        text = unicodedata.normalize(
            "NFC",
            text
        )

        return text.replace(
            "\u200c", ""
        ).replace(
            "\u200d", ""
        )

    def rule_based(self, word):

        word = self.normalize(word)

        result = []
        i = 0

        while i < len(word):

            char = word[i]

            if char in CONSONANTS:

                base = CONSONANTS[char]

                next_char = (
                    word[i + 1]
                    if i + 1 < len(word)
                    else ""
                )

                if next_char == VIRAMA:

                    result.append(base)
                    i += 2
                    continue

                if next_char in VOWEL_SIGNS:

                    result.append(
                        base + VOWEL_SIGNS[next_char]
                    )

                    i += 2
                    continue

                result.append(base + "a")

            elif char in VOWELS:

                result.append(VOWELS[char])

            elif char in SPECIAL:

                result.append(SPECIAL[char])

            elif char in DIGITS:

                result.append(DIGITS[char])

            elif char in VOWEL_SIGNS:

                result.append(VOWEL_SIGNS[char])

            elif char == VIRAMA:

                pass

            else:

                result.append(char)

            i += 1

        return "".join(result)

    def transliterate_word(
        self,
        word,
        informal=False,
        variation_probability=0.25
    ):

        word = self.normalize(word)

        if word in COMMON_WORDS:

            roman = COMMON_WORDS[word]

        elif word in self.lexicon:

            roman = self.lexicon[word][0]

        else:

            roman = self.rule_based(word)

        if informal:

            if (
                roman in VARIATIONS
                and self.random.random()
                < variation_probability
            ):

                roman = self.random.choice(
                    VARIATIONS[roman]
                )

        return roman

    def transliterate(
        self,
        text,
        informal=False,
        variation_probability=0.25
    ):

        if not 0 <= variation_probability <= 1:

            raise ValueError(
                "Probability must be between 0 and 1"
            )

        text = unicodedata.normalize(
            "NFC",
            text
        )

        def replace(match):

            return self.transliterate_word(
                match.group(),
                informal=informal,
                variation_probability=(
                    variation_probability
                )
            )

        return WORD_PATTERN.sub(
            replace,
            text
        )


if __name__ == "__main__":

    transliterator = TeluguTransliterator()

    print("NANO TELUGU TRANSLITERATOR")
    print("Type exit to stop.")

    while True:

        text = input("\nTelugu: ")

        if text.lower() == "exit":
            break

        print(
            "Romanized:",
            transliterator.transliterate(text)
        )

        print(
            "Informal:",
            transliterator.transliterate(
                text,
                informal=True,
                variation_probability=0.7
            )
        )