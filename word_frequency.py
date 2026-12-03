
import re
from collections import Counter

from chat_parser import parse_chat


ITALIAN_STOPWORDS = {
    "il", "lo", "la", "i", "gli", "le",
    "un", "una", "di", "a", "da", "in",
    "con", "su", "per", "tra", "fra",
    "e", "o", "ma", "che", "non",
    "è", "sono", "ho", "hai", "ha",
    "mi", "ti", "si", "ci", "vi",
}


def word_frequency(file_path, top_n=20):
    messages = parse_chat(file_path)

    words = []

    for message in messages:
        if message.is_system:
            continue

        tokens = re.findall(
            r"\b[\wÀ-ÿ]+\b",
            message.text.lower(),
            flags=re.UNICODE
        )

        words.extend(
            word for word in tokens
            if word not in ITALIAN_STOPWORDS
        )

    return Counter(words).most_common(top_n)
