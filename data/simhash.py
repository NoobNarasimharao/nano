import hashlib
import unicodedata

from collections import Counter
from dataclasses import dataclass

import regex


HASH_BITS = 64
MAX_HASH = (1 << HASH_BITS) - 1

WORD_PATTERN = regex.compile(
    r"[\p{L}\p{N}][\p{L}\p{M}\p{N}]*"
)


@dataclass(frozen=True)
class SimHashResult:

    fingerprint: int | None
    word_count: int
    shingle_count: int
    unique_shingle_count: int
    eligible: bool


def normalize_text(text):

    if not isinstance(text, str):
        raise TypeError("Text must be a string")

    text = unicodedata.normalize("NFC", text)

    text = text.replace("\ufeff", "")
    text = text.replace("\x00", "")

    text = text.casefold()

    return unicodedata.normalize("NFC", text)


def extract_words(text):

    return WORD_PATTERN.findall(
        normalize_text(text)
    )


def build_shingles(words, shingle_size=3):

    if shingle_size < 1:
        raise ValueError(
            "Shingle size must be positive"
        )

    if len(words) < shingle_size:
        return Counter()

    return Counter(
        tuple(words[i:i + shingle_size])
        for i in range(
            len(words) - shingle_size + 1
        )
    )


def hash_shingle(shingle):

    encoded = "\x1f".join(shingle).encode("utf-8")

    digest = hashlib.blake2b(
        encoded,
        digest_size=8,
        person=b"NanoSimHashV1"
    ).digest()

    return int.from_bytes(
        digest,
        byteorder="little",
        signed=False
    )


def fingerprint_shingles(shingles):

    if not shingles:
        raise ValueError("No shingles provided")

    votes = [0] * HASH_BITS

    for shingle, weight in shingles.items():

        if weight <= 0:
            raise ValueError(
                "Shingle weights must be positive"
            )

        hashed = hash_shingle(shingle)

        for bit in range(HASH_BITS):

            if hashed & (1 << bit):
                votes[bit] += weight
            else:
                votes[bit] -= weight

    fingerprint = 0

    for bit, vote in enumerate(votes):

        if vote > 0:
            fingerprint |= 1 << bit

    return fingerprint


def simhash(
    text,
    shingle_size=3,
    minimum_words=20
):

    if shingle_size < 1:
        raise ValueError(
            "Shingle size must be positive"
        )

    if minimum_words < 1:
        raise ValueError(
            "Minimum words must be positive"
        )

    words = extract_words(text)

    if len(words) < max(
        minimum_words,
        shingle_size
    ):

        return SimHashResult(
            fingerprint=None,
            word_count=len(words),
            shingle_count=0,
            unique_shingle_count=0,
            eligible=False
        )

    shingles = build_shingles(
        words,
        shingle_size
    )

    fingerprint = fingerprint_shingles(
        shingles
    )

    return SimHashResult(
        fingerprint=fingerprint,
        word_count=len(words),
        shingle_count=sum(shingles.values()),
        unique_shingle_count=len(shingles),
        eligible=True
    )


def validate_fingerprint(value):

    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
        or value > MAX_HASH
    ):

        raise ValueError(
            "Fingerprint must be an unsigned 64-bit integer"
        )


def hamming_distance(first, second):

    validate_fingerprint(first)
    validate_fingerprint(second)

    return (first ^ second).bit_count()


def jaccard_similarity(first, second):

    first = set(first)
    second = set(second)

    union = first | second

    if not union:
        return 0.0

    return len(first & second) / len(union)


def document_jaccard(
    first_text,
    second_text,
    shingle_size=3
):

    first = build_shingles(
        extract_words(first_text),
        shingle_size
    )

    second = build_shingles(
        extract_words(second_text),
        shingle_size
    )

    return jaccard_similarity(
        first.keys(),
        second.keys()
    )


def compare_documents(
    first_text,
    second_text,
    shingle_size=3,
    minimum_words=20,
    maximum_hamming_distance=3,
    minimum_jaccard_similarity=0.85
):

    if not 0 <= maximum_hamming_distance <= 64:
        raise ValueError(
            "Invalid Hamming threshold"
        )

    if not 0 <= minimum_jaccard_similarity <= 1:
        raise ValueError(
            "Invalid Jaccard threshold"
        )

    first = simhash(
        first_text,
        shingle_size,
        minimum_words
    )

    second = simhash(
        second_text,
        shingle_size,
        minimum_words
    )

    if not first.eligible or not second.eligible:

        return {
            "eligible": False,
            "hamming_distance": None,
            "jaccard_similarity": None,
            "near_duplicate": False
        }

    distance = hamming_distance(
        first.fingerprint,
        second.fingerprint
    )

    similarity = document_jaccard(
        first_text,
        second_text,
        shingle_size
    )

    return {
        "eligible": True,
        "hamming_distance": distance,
        "jaccard_similarity": similarity,
        "near_duplicate": (
            distance <= maximum_hamming_distance
            and similarity >= minimum_jaccard_similarity
        )
    }


def fingerprint_to_hex(fingerprint):

    validate_fingerprint(fingerprint)

    return f"{fingerprint:016x}"


def fingerprint_from_hex(value):

    if not isinstance(value, str):
        raise ValueError("Expected hexadecimal string")

    if not regex.fullmatch(r"[0-9a-fA-F]{16}", value):
        raise ValueError("Invalid fingerprint format")

    fingerprint = int(value, 16)

    validate_fingerprint(fingerprint)

    return fingerprint