from dataclasses import dataclass, field
from pathlib import PurePosixPath
from collections import defaultdict


FOLDER_TO_ATTACHMENT_TYPE = {
    "images": "image",
    "stickers": "sticker",
    "audio": "audio",
    "videos": "video",
    "documents": "document",
}


@dataclass
class MediaLink:
    message_index: int
    original_name: str
    saved_path: str
    media_type: str
    sha256: str


@dataclass
class MediaLinkReport:
    linked: list = field(default_factory=list)
    missing_files: list = field(default_factory=list)
    ambiguous: list = field(default_factory=list)
    unreferenced_media: list = field(default_factory=list)
    type_mismatches: list = field(default_factory=list)

    @property
    def linked_count(self):
        return len(self.linked)


def link_media(messages, extraction_report):
    """
    Collega i messaggi ai media usando esclusivamente
    il nome esatto del file.

    Non usa timestamp o somiglianze temporali.
    """

    report = MediaLinkReport()

    # Indice dei file estratti per nome originale.
    files_by_name = defaultdict(list)

    for media in extraction_report.extracted:
        basename = PurePosixPath(
            media.original_name
        ).name.casefold()

        files_by_name[basename].append(media)

    referenced_names = set()

    for index, message in enumerate(messages):

        filename = getattr(
            message,
            "attachment_filename",
            None,
        )

        # Messaggio con allegato, ma senza nome identificabile.
        if not filename:
            if message.attachment_type:
                report.missing_files.append({
                    "message_index": index,
                    "reason": "Nome del file non presente nel messaggio",
                    "attachment_type": message.attachment_type,
                })
            continue

        basename = PurePosixPath(filename).name.casefold()
        matches = files_by_name.get(basename, [])

        if not matches:
            report.missing_files.append({
                "message_index": index,
                "filename": filename,
                "reason": "File non trovato tra quelli estratti",
            })
            continue

        # Non scegliere arbitrariamente in caso di collisione.
        if len(matches) > 1:
            report.ambiguous.append({
                "message_index": index,
                "filename": filename,
                "matches": [
                    item.saved_path for item in matches
                ],
            })
            continue

        media = matches[0]

        expected_type = message.attachment_type
        actual_type = FOLDER_TO_ATTACHMENT_TYPE.get(
            media.media_type
        )

        if (
            expected_type
            and actual_type
            and expected_type != actual_type
        ):
            report.type_mismatches.append({
                "message_index": index,
                "filename": filename,
                "expected": expected_type,
                "actual": actual_type,
            })
            continue

        report.linked.append(
            MediaLink(
                message_index=index,
                original_name=media.original_name,
                saved_path=media.saved_path,
                media_type=media.media_type,
                sha256=media.sha256,
            )
        )

        referenced_names.add(basename)

    # Media estratti che non risultano citati nei messaggi.
    for basename, media_list in files_by_name.items():
        if basename not in referenced_names:
            for media in media_list:
                report.unreferenced_media.append({
                    "filename": media.original_name,
                    "saved_path": media.saved_path,
                    "reason": "Nessun riferimento trovato nella chat",
                })

    return report