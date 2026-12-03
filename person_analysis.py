
from textblob import TextBlob

from chat_parser import parse_chat


def sentiment_breakdown(file_path, person_name):
    messages = parse_chat(file_path)

    positive = 0
    negative = 0
    neutral = 0

    for message in messages:
        if message.is_system:
            continue

        if message.sender != person_name:
            continue

        polarity = TextBlob(message.text).sentiment.polarity

        if polarity > 0.1:
            positive += 1
        elif polarity < -0.1:
            negative += 1
        else:
            neutral += 1

    return {
        "positive": positive,
        "negative": negative,
        "neutral": neutral,
    }
