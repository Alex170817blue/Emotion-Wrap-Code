
from __future__ import annotations

import os
import zipfile

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import List, Optional


@dataclass
class MediaFile:
    filename: str
    media_type: str
    size: int


@dataclass
class ZipInspection:
    zip_path: str
    valid: bool = False
    chat_files: List[str] = field(default_factory=list)
    media_files: List[MediaFile] = field(default_factory=list)
    unknown_files: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def total_media(self) -> int:
        return len(self.media_files)


class ZipInspector:
    """
    Ispeziona un export ZIP di WhatsApp senza estrarre i file.
    """

    MEDIA_PATTERNS = {
        "image": (".jpg", ".jpeg", ".png"),
        "sticker": (".webp",),
        "audio": (".opus", ".ogg", ".m4a", ".mp3"),
        "video": (".mp4", ".mov"),
    }

    def __init__(
        self,
        max_files: int = 10000,
        max_total_size: int = 2 * 1024**3,
        max_file_size: int = 500 * 1024**2,
    ):
        self.max_files = max_files
        self.max_total_size = max_total_size
        self.max_file_size = max_file_size

    def inspect(self, zip_path: str) -> ZipInspection:
        result = ZipInspection(zip_path=zip_path)

        if not os.path.isfile(zip_path):
            result.errors.append("File ZIP non trovato.")
            return result

        if not zipfile.is_zipfile(zip_path):
            result.errors.append("Il file non è un archivio ZIP valido.")
            return result

        try:
            with zipfile.ZipFile(zip_path, "r") as archive:

                entries = archive.infolist()

                if len(entries) > self.max_files:
                    result.errors.append(
                        "Numero di file superiore al limite consentito."
                    )
                    return result

                total_size = sum(
                    item.file_size for item in entries
                    if not item.is_dir()
                )

                if total_size > self.max_total_size:
                    result.errors.append(
                        "Dimensione totale dell'archivio eccessiva."
                    )
                    return result

                for item in entries:

                    if item.is_dir():
                        continue

                    filename = item.filename
                    path = PurePosixPath(filename)

                    # Protezione da Zip Slip e percorsi non validi.
                    if (
                        path.is_absolute()
                        or ".." in path.parts
                        or "\\" in filename
                        or "\x00" in filename
                        or (path.parts and ":" in path.parts[0])
                    ):
                        result.errors.append(
                            "Percorso potenzialmente pericoloso: "
                            + filename
                        )
                        continue

                    if item.file_size > self.max_file_size:
                        result.errors.append(
                            "File troppo grande: " + filename
                        )
                        continue

                    if item.flag_bits & 0x1:
                        result.warnings.append(
                            "File protetto da password: " + filename
                        )
                        continue

                    if item.file_size > 0 and item.compress_size == 0:
                        result.errors.append(
                            "Dimensione compressa non valida: " + filename
                        )
                        continue

                    if item.compress_size > 0:
                        ratio = item.file_size / item.compress_size

                        if ratio > 200:
                            result.errors.append(
                                "Rapporto di compressione sospetto: "
                                + filename
                            )
                            continue

                    self._classify_file(item, result)

                if not result.chat_files:
                    result.errors.append(
                        "Nessun file TXT di conversazione trovato."
                    )

                elif len(result.chat_files) > 1:
                    result.warnings.append(
                        "Trovati più file TXT: sarà necessario "
                        "selezionare quello corretto."
                    )

                result.valid = len(result.errors) == 0

        except zipfile.BadZipFile:
            result.errors.append("Archivio ZIP danneggiato.")

        except OSError as exc:
            result.errors.append(
                "Errore durante la lettura: " + str(exc)
            )

        return result

    def _classify_file(
        self,
        item: zipfile.ZipInfo,
        result: ZipInspection,
    ) -> None:

        filename = item.filename
        basename = PurePosixPath(filename).name
        lower_name = basename.lower()
        extension = PurePosixPath(basename).suffix.lower()

        if extension == ".txt":
            result.chat_files.append(filename)
            return

        for media_type, extensions in self.MEDIA_PATTERNS.items():

            if extension in extensions:
                result.media_files.append(
                    MediaFile(
                        filename=filename,
                        media_type=media_type,
                        size=item.file_size,
                    )
                )
                return

        result.unknown_files.append(filename)


if __name__ == "__main__":
    inspector = ZipInspector()

    zip_path = input("Percorso dello ZIP WhatsApp: ").strip()

    report = inspector.inspect(zip_path)

    print("\n--- RISULTATO ISPEZIONE ---")
    print("Archivio valido:", report.valid)
    print("Chat TXT:", report.chat_files)
    print("Media:", report.total_media)

    for media in report.media_files:
        print(
            f"  [{media.media_type}] "
            f"{media.filename} ({media.size} byte)"
        )

    for warning in report.warnings:
        print("ATTENZIONE:", warning)

    for error in report.errors:
        print("ERRORE:", error)

    for filename in report.unknown_files:
        print("FILE NON RICONOSCIUTO:", filename)
