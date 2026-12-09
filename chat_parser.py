
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional
from pathlib import Path


@dataclass
class ChatMessage:
    timestamp: datetime
    sender: Optional[str]
    text: str
    is_system: bool = False
    attachment_type: Optional[str] = None
    attachment_filename: Optional[str] = None


DATE_PATTERN = r"\d{1,2}/\d{1,2}/\d{2,4}"
TIME_PATTERN = r"\d{1,2}:\d{2}(?::\d{2})?"

MESSAGE_PATTERNS = [
    re.compile(
        rf"^\[({DATE_PATTERN}), ({TIME_PATTERN})\] (.*)$"
    ),
    re.compile(
        rf"^({DATE_PATTERN}), ({TIME_PATTERN}) - (.*)$"
    ),
]

SENDER_PATTERN = re.compile(r"^([^:\n]+):\s(.*)$")


ATTACHMENT_MARKERS = {
    "image": (
        "<media omitted>",
        "<allegato omesso>",
        "immagine omessa",
        "foto omessa",
    ),
    "video": (
        "video omitted",
        "video omesso",
        "video omessa",
    ),
    "audio": (
        "audio omitted",
        "audio omesso",
        "audio omessa",
        "file audio omesso",
    ),
    "sticker": (
        "sticker omitted",
        "sticker omesso",
        "adesivo omesso",
    ),
    "gif": (
        "gif omitted",
        "gif omessa",
        "gif omesso",
    ),
    "document": (
        "document omitted",
        "documento omesso",
        "documento omessa",
    ),
    "contact": (
        "contact card omitted",
        "contatto omesso",
    ),
    "location": (
        "location omitted",
        "posizione omessa",
    ),
}

ATTACHMENT_EXTENSIONS = {
    "image": (".jpg", ".jpeg", ".png", ".webp", ".heic"),
    "video": (".mp4", ".mov", ".avi", ".3gp"),
    "audio": (".mp3", ".m4a", ".wav", ".ogg", ".opus"),
    "document": (".pdf", ".doc", ".docx", ".xls", ".xlsx", ".txt"),
}

# Aggiungere dopo ATTACHMENT_EXTENSIONS

WHATSAPP_FILENAME_PATTERN = re.compile(
    r"""
    (?<![\w.-])
    (
        (?:IMG|STK|PTT|VID)-\d{8}-WA\d+\.(?:jpg|jpeg|png|webp|opus|ogg|m4a|mp3|mp4|mov)
        |
        \d+-(?:PHOTO|AUDIO|STICKER|VIDEO|DOCUMENT)-[^\s<>"]+\.
        (?:jpg|jpeg|png|webp|opus|ogg|m4a|mp3|mp4|mov|pdf|docx?|xlsx?|pptx?|csv)
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def extract_attachment_filename(text: str) -> Optional[str]:
    match = WHATSAPP_FILENAME_PATTERN.search(text)
    return match.group(1) if match else None


def attachment_type_from_filename(
    filename: Optional[str],
) -> Optional[str]:

    if not filename:
        return None

    name = filename.upper()
    extension = Path(filename).suffix.lower()

    if "-STICKER-" in name or name.startswith("STK-"):
        return "sticker"

    if "-PHOTO-" in name or name.startswith("IMG-"):
        return "image"

    if "-AUDIO-" in name or name.startswith("PTT-"):
        return "audio"

    if "-VIDEO-" in name or name.startswith("VID-"):
        return "video"

    if "-DOCUMENT-" in name:
        return "document"

    if extension in (".jpg", ".jpeg", ".png"):
        return "image"
    if extension == ".webp":
        return "sticker"
    if extension in (".opus", ".ogg", ".m4a", ".mp3"):
        return "audio"
    if extension in (".mp4", ".mov"):
        return "video"
    if extension in (
        ".pdf", ".doc", ".docx", ".xls",
        ".xlsx", ".ppt", ".pptx", ".csv"
    ):
        return "document"

    return None

def parse_timestamp(date: str, time: str) -> datetime:
    formats = (
        "%d/%m/%y %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%y %H:%M",
        "%d/%m/%Y %H:%M",
    )

    for fmt in formats:
        try:
            return datetime.strptime(f"{date} {time}", fmt)
        except ValueError:
            continue

    raise ValueError(f"Data non riconosciuta: {date} {time}")


def detect_attachment(text: str) -> Optional[str]:
    normalized = text.casefold().strip()

    for attachment_type, markers in ATTACHMENT_MARKERS.items():
        if any(marker in normalized for marker in markers):
            return attachment_type

    # Riconosce estensioni soltanto quando il testo
    # indica esplicitamente la presenza di un file.
    if "file allegato" in normalized or "attached file" in normalized:
        for attachment_type, extensions in ATTACHMENT_EXTENSIONS.items():
            if any(ext in normalized for ext in extensions):
                return attachment_type

        return "file"

    return None


def parse_message_content(content: str):
    match = SENDER_PATTERN.match(content)

    if match:
        sender = match.group(1).strip()
        text = match.group(2)

        return sender, text, False

    return None, content, True


def parse_chat(file_path: str) -> list[ChatMessage]:
    messages = []
    current_message = None

    with open(file_path, "r", encoding="utf-8-sig") as file:
        for raw_line in file:
            line = raw_line.rstrip("\r\n")

            match = None

            for pattern in MESSAGE_PATTERNS:
                match = pattern.match(line)
                if match:
                    break

            if match:
                if current_message is not None:
                    messages.append(current_message)

                date, time, content = match.groups()

                sender, text, is_system = parse_message_content(content)

                attachment_filename = extract_attachment_filename(text)

                current_message = ChatMessage(
                    timestamp=parse_timestamp(date, time),
                    sender=sender,
                    text=text,
                    is_system=is_system,
                    attachment_type=(
                        attachment_type_from_filename(attachment_filename)
                        or detect_attachment(text)
                    ),
                    attachment_filename=attachment_filename,
                )

            elif current_message is not None:
                current_message.text += "\n" + line

                current_message.attachment_filename = extract_attachment_filename(
                    current_message.text
                )

                current_message.attachment_type = (
                    attachment_type_from_filename(
                        current_message.attachment_filename
                    )
                    if current_message.attachment_filename
                    else detect_attachment(current_message.text)
                )

    if current_message is not None:
        messages.append(current_message)

    return messages
