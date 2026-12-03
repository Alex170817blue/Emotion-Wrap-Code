
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class ChatMessage:
    timestamp: datetime
    sender: Optional[str]
    text: str
    is_system: bool = False

MESSAGE_PATTERNS = [
    re.compile(
        r"^\[(\d{1,2}/\d{1,2}/\d{2,4}), "
        r"(\d{1,2}:\d{2})(?::\d{2})?\] "
        r"([^:]+): (.*)$"
    ),
    re.compile(
        r"^(\d{1,2}/\d{1,2}/\d{2,4}), "
        r"(\d{1,2}:\d{2})(?::\d{2})? - "
        r"([^:]+): (.*)$"
    ),
]


def parse_timestamp(date: str, time: str) -> datetime:
    for fmt in (
        "%d/%m/%y %H:%M",
        "%d/%m/%Y %H:%M",
    ):
        try:
            return datetime.strptime(f"{date} {time}", fmt)
        except ValueError:
            continue

    raise ValueError(f"Data non riconosciuta: {date} {time}")


def parse_chat(file_path: str) -> list[ChatMessage]:
    messages = []
    current_message = None

    with open(file_path, "r", encoding="utf-8-sig") as file:
        for line in file:
            line = line.rstrip("\n\r")

            match = None

            for pattern in MESSAGE_PATTERNS:
                match = pattern.match(line)
                if match:
                    break

            if match:
                if current_message:
                    messages.append(current_message)

                date, time, sender, text = match.groups()

                current_message = ChatMessage(
                    timestamp=parse_timestamp(date, time),
                    sender=sender.strip(),
                    text=text,
                )

            elif current_message:
                # Le righe successive appartengono
                # al messaggio precedente.
                current_message.text += "\n" + line

    if current_message:
        messages.append(current_message)

    return messages
