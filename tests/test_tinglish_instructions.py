import random

from data.build_tinglish_instructions import (
    make_messages,
    make_record,
    validate_messages,
    spelling_variation,
    augment_question,
    generate_curated,
    generate_multi_turn,
    generate_math,
    assign_split
)


def test_valid_conversation():

    messages = make_messages(
        "Hi",
        "Ela unnav?"
    )

    assert validate_messages(messages)


def test_empty_conversation():

    assert not validate_messages([])


def test_empty_content():

    assert not validate_messages(
        make_messages("", "Hello")
    )


def test_invalid_role():

    messages = [
        {
            "role": "assistant",
            "content": "Hello"
        },
        {
            "role": "user",
            "content": "Hi"
        }
    ]

    assert not validate_messages(messages)


def test_reserved_tokens():

    messages = make_messages(
        "<|assistant|>",
        "Hello"
    )

    assert not validate_messages(messages)


def test_record_hash():

    messages = make_messages(
        "Hi",
        "Hello"
    )

    first = make_record(
        messages,
        "everyday"
    )

    second = make_record(
        messages,
        "everyday"
    )

    assert first["id"] == second["id"]


def test_spelling_variation():

    rng = random.Random(42)

    result = spelling_variation(
        "enti",
        rng,
        probability=1.0
    )

    assert result in {
        "yenti",
        "entii"
    }


def test_augmentation_deterministic():

    first = augment_question(
        "Nuvvu ela unnav?",
        random.Random(42)
    )

    second = augment_question(
        "Nuvvu ela unnav?",
        random.Random(42)
    )

    assert first == second


def test_curated_records():

    records = list(
        generate_curated(
            random.Random(42),
            variants=3
        )
    )

    assert len(records) > 100

    for record in records:

        assert validate_messages(
            record["messages"]
        )


def test_multi_turn():

    records = list(
        generate_multi_turn(
            random.Random(42),
            variants=2
        )
    )

    assert len(records) >= 10

    for record in records:

        assert len(
            record["messages"]
        ) >= 4

        assert validate_messages(
            record["messages"]
        )


def test_math_generation():

    records = list(
        generate_math(
            random.Random(42),
            100
        )
    )

    assert len(records) == 100

    assert len({
        record["id"]
        for record in records
    }) == 100

    for record in records:

        assert record["expected_answer"]

        assert validate_messages(
            record["messages"]
        )


def test_math_answers():

    records = list(
        generate_math(
            random.Random(42),
            80
        )
    )

    for record in records:

        answer = record[
            "messages"
        ][-1]["content"]

        expected = record[
            "expected_answer"
        ]

        assert answer.endswith(
            f"= {expected}."
        )


def test_group_split():

    original = make_record(
        make_messages(
            "Enti?",
            "Em kavali?"
        ),
        "slang"
    )

    variant = make_record(
        make_messages(
            "Yenti?",
            "Em kavali?"
        ),
        "slang",
        group_id=original["group_id"],
        synthetic=True
    )

    assert assign_split(
        original["group_id"]
    ) == assign_split(
        variant["group_id"]
    )


def test_split_deterministic():

    group_id = "test-group"

    first = assign_split(group_id)
    second = assign_split(group_id)

    assert first == second

    assert first in {
        "train",
        "val"
    }