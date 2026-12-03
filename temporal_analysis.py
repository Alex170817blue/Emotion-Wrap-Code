
from collections import Counter
from chat_parser import parse_chat


def temporal_analysis(file_path):
    messages = parse_chat(file_path)

    messages_by_day = Counter()
    messages_by_month = Counter()
    messages_by_hour = Counter()

    for message in messages:
        if message.is_system:
            continue

        timestamp = message.timestamp

        messages_by_day[timestamp.strftime("%A")] += 1
        messages_by_month[timestamp.strftime("%Y-%m")] += 1
        messages_by_hour[timestamp.hour] += 1

    return {
        "by_day": messages_by_day,
        "by_month": messages_by_month,
        "by_hour": messages_by_hour,
    }
