import hashlib

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from data.simhash import (
    extract_words,
    build_shingles,
    hash_shingle
)


SIGNATURE_SIZE = 128
DEFAULT_SEED = 42
DEFAULT_BANDS = 32

# Prime below 2**32.
PRIME = 4294967291


@dataclass(frozen=True)
class MinHashResult:

    signature: np.ndarray | None
    word_count: int
    unique_shingle_count: int
    eligible: bool


@lru_cache(maxsize=16)
def generate_coefficients(
    signature_size=SIGNATURE_SIZE,
    seed=DEFAULT_SEED
):

    if signature_size < 1:
        raise ValueError(
            "Signature size must be positive"
        )

    rng = np.random.default_rng(seed)

    a = rng.integers(
        1,
        PRIME,
        size=signature_size,
        dtype=np.uint64
    )

    b = rng.integers(
        0,
        PRIME,
        size=signature_size,
        dtype=np.uint64
    )

    a.setflags(write=False)
    b.setflags(write=False)

    return a, b


def hash_shingles(shingles):

    values = [
        hash_shingle(shingle) % PRIME
        for shingle in shingles
    ]

    return np.unique(
        np.asarray(
            values,
            dtype=np.uint64
        )
    )


def signature_from_hashes(
    hashes,
    signature_size=SIGNATURE_SIZE,
    seed=DEFAULT_SEED,
    chunk_size=1024
):

    if chunk_size < 1:
        raise ValueError(
            "Chunk size must be positive"
        )

    hashes = np.asarray(
        hashes,
        dtype=np.uint64
    )

    if hashes.ndim != 1:
        raise ValueError(
            "Hashes must be one-dimensional"
        )

    if hashes.size == 0:
        raise ValueError(
            "No shingle hashes supplied"
        )

    if np.any(hashes >= PRIME):
        raise ValueError(
            "Hash outside supported range"
        )

    a, b = generate_coefficients(
        signature_size,
        seed
    )

    signature = np.full(
        signature_size,
        PRIME,
        dtype=np.uint64
    )

    for start in range(
        0,
        hashes.size,
        chunk_size
    ):

        chunk = hashes[
            start:start + chunk_size
        ]

        # Shape:
        # signature_size x chunk_size

        values = (
            a[:, None] * chunk[None, :]
            + b[:, None]
        ) % np.uint64(PRIME)

        minima = values.min(axis=1)

        signature = np.minimum(
            signature,
            minima
        )

    signature.setflags(write=False)

    return signature


def minhash(
    text,
    shingle_size=3,
    minimum_words=20,
    signature_size=SIGNATURE_SIZE,
    seed=DEFAULT_SEED
):

    if shingle_size < 1:
        raise ValueError(
            "Invalid shingle size"
        )

    if minimum_words < 1:
        raise ValueError(
            "Invalid minimum word count"
        )

    if signature_size < 1:
        raise ValueError(
            "Invalid signature size"
        )

    words = extract_words(text)

    if len(words) < max(
        minimum_words,
        shingle_size
    ):

        return MinHashResult(
            signature=None,
            word_count=len(words),
            unique_shingle_count=0,
            eligible=False
        )

    shingles = build_shingles(
        words,
        shingle_size
    )

    hashes = hash_shingles(
        shingles.keys()
    )

    signature = signature_from_hashes(
        hashes,
        signature_size=signature_size,
        seed=seed
    )

    return MinHashResult(
        signature=signature,
        word_count=len(words),
        unique_shingle_count=len(shingles),
        eligible=True
    )


def validate_signature(signature):

    signature = np.asarray(signature)

    if signature.ndim != 1:
        raise ValueError(
            "Signature must be one-dimensional"
        )

    if signature.size == 0:
        raise ValueError(
            "Signature cannot be empty"
        )

    if signature.dtype.kind not in "iu":
        raise ValueError(
            "Signature must contain integers"
        )

    if np.any(signature < 0):
        raise ValueError(
            "Negative signature value"
        )

    if np.any(signature >= PRIME):
        raise ValueError(
            "Signature value outside supported range"
        )

    return signature.astype(
        np.uint64,
        copy=False
    )


def estimate_jaccard(first, second):

    first = validate_signature(first)
    second = validate_signature(second)

    if first.shape != second.shape:
        raise ValueError(
            "Signature sizes differ"
        )

    return float(
        np.mean(first == second)
    )


def band_keys(
    signature,
    bands=DEFAULT_BANDS
):

    signature = validate_signature(
        signature
    )

    if bands < 1:
        raise ValueError(
            "Bands must be positive"
        )

    if signature.size % bands != 0:
        raise ValueError(
            "Signature size must divide evenly "
            "into bands"
        )

    rows = signature.size // bands

    keys = []

    for band in range(bands):

        start = band * rows

        values = signature[
            start:start + rows
        ]

        payload = values.astype(
            "<u8",
            copy=False
        ).tobytes()

        digest = hashlib.blake2b(
            payload,
            digest_size=8,
            person=b"NanoMinHashV1"
        ).hexdigest()

        keys.append(
            (band, digest)
        )

    return tuple(keys)


def shares_band(
    first,
    second,
    bands=DEFAULT_BANDS
):

    first = validate_signature(first)
    second = validate_signature(second)

    if first.shape != second.shape:
        raise ValueError(
            "Signature sizes differ"
        )

    first_keys = band_keys(
        first,
        bands
    )

    second_keys = band_keys(
        second,
        bands
    )

    return any(
        a == b
        for a, b in zip(
            first_keys,
            second_keys
        )
    )


def candidate_probability(
    similarity,
    bands=DEFAULT_BANDS,
    signature_size=SIGNATURE_SIZE
):

    if not 0 <= similarity <= 1:
        raise ValueError(
            "Similarity must be between 0 and 1"
        )

    if bands < 1:
        raise ValueError(
            "Bands must be positive"
        )

    if (
        signature_size < 1
        or signature_size % bands != 0
    ):

        raise ValueError(
            "Invalid signature configuration"
        )

    rows = signature_size // bands

    return 1 - (
        1 - similarity ** rows
    ) ** bands


def signature_to_bytes(signature):

    signature = validate_signature(
        signature
    )

    return signature.astype(
        "<u8",
        copy=False
    ).tobytes()


def signature_from_bytes(
    payload,
    signature_size=SIGNATURE_SIZE
):

    if signature_size < 1:
        raise ValueError(
            "Invalid signature size"
        )

    if len(payload) != signature_size * 8:
        raise ValueError(
            "Invalid serialized signature length"
        )

    signature = np.frombuffer(
        payload,
        dtype="<u8"
    ).copy()

    signature = validate_signature(
        signature
    )

    signature.setflags(write=False)

    return signature