
from datetime import datetime

from chat_parser import ChatMessage
from word_frequency import (
    tokenize,
    clean_text,
    extract_ngrams,
    word_frequency,
    participant_word_frequency,
    ngram_frequency,
    characteristic_words,
    emoji_frequency,
)


def sample_messages():
    return [
        ChatMessage(
            datetime(2024, 5, 1, 9, 0),
            "Alice",
            "Ciao Marco, oggi sono molto felice! 😊"
        ),
        ChatMessage(
            datetime(2024, 5, 1, 9, 1),
            "Marco",
            "Ciao Alice, sono felice anche io! ❤️"
        ),
        ChatMessage(
            datetime(2024, 5, 1, 9, 2),
            "Alice",
            "Adoro il mare e il sole!"
        ),
        ChatMessage(
            datetime(2024, 5, 1, 9, 3),
            "Marco",
            "Adoro il calcio e il mare!"
        ),
        ChatMessage(
            datetime(2024, 5, 1, 9, 4),
            None,
            "Alice ha aggiunto un partecipante",
            is_system=True
        ),
    ]


def test_tokenize_removes_stopwords():
    assert tokenize("Io sono molto felice") == ["felice"]


def test_clean_text_removes_urls():
    result = clean_text("Visita https://example.com")
    assert "https://" not in result


def test_extract_ngrams():
    words = ["ciao", "come", "stai"]
    assert extract_ngrams(words, 2) == [
        ("ciao", "come"),
        ("come", "stai"),
    ]


def test_word_frequency():
    result = word_frequency(
        top_n=5,
        messages=sample_messages()
    )

    assert ("felice", 2) in result


def test_participant_word_frequency():
    result = participant_word_frequency(
        messages=sample_messages()
    )

    assert "Alice" in result
    assert "Marco" in result
    assert "partecipante" not in [
        word for words in result.values()
        for word, count in words
    ]


def test_ngram_frequency():
    result = ngram_frequency(
        n=2,
        messages=sample_messages()
    )

    assert isinstance(result, list)


def test_characteristic_words():
    result = characteristic_words(
        messages=sample_messages()
    )

    assert "Alice" in result
    assert "Marco" in result
    assert len(result["Alice"]) > 0


def test_emoji_frequency():
    result = emoji_frequency(
        messages=sample_messages()
    )

    emojis = [emoji for emoji, count in result]

    assert "😊" in emojis
    assert "❤️" in emojis


def test_empty_messages():
    assert word_frequency(messages=[]) == []
    assert participant_word_frequency(messages=[]) == {}
    assert characteristic_words(messages=[]) == {}


def test_invalid_ngram_size():
    import pytest

    with pytest.raises(ValueError):
        extract_ngrams(["ciao"], 1)
