
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
import hashlib
import os
import re
import stat
import tempfile
from zipfile import ZipFile, BadZipFile


# Formati Android e riconoscimento tramite estensione.
MEDIA_TYPES = {
    ".jpg": "images",
    ".jpeg": "images",
    ".png": "images",
    ".webp": "stickers",
    ".opus": "audio",
    ".ogg": "audio",
    ".m4a": "audio",
    ".mp3": "audio",
    ".mp4": "videos",
    ".mov": "videos",
    ".pdf": "documents",
    ".doc": "documents",
    ".docx": "documents",
    ".xls": "documents",
    ".xlsx": "documents",
    ".ppt": "documents",
    ".pptx": "documents",
    ".csv": "documents",
}


# Formati iPhone: il prefisso determina la categoria.
IPHONE_MEDIA_TYPES = {
    "PHOTO": "images",
    "AUDIO": "audio",
    "STICKER": "stickers",
    "VIDEO": "videos",
    "DOCUMENT": "documents",
}


IPHONE_EXTENSIONS = {
    "images": {".jpg", ".jpeg", ".png"},
    "audio": {".opus", ".ogg", ".m4a", ".mp3"},
    "stickers": {".webp"},
    "videos": {".mp4", ".mov"},
    "documents": {
        ".pdf",
        ".doc",
        ".docx",
        ".xls",
        ".xlsx",
        ".ppt",
        ".pptx",
        ".csv",
    },
}


CHUNK_SIZE = 1024 * 1024


def detect_media_type(filename):
    """
    Identifica la categoria di un file WhatsApp.

    Supporta:
    - Formato Android: IMG-..., STK-..., PTT-..., VID-...
    - Formato iPhone: 00000022-PHOTO-..., ecc.
    - Documenti riconosciuti tramite estensione.
    """

    path = Path(filename)
    extension = path.suffix.lower()
    stem = path.stem.upper()

    match = re.match(
        r"^\d+-(PHOTO|AUDIO|STICKER|VIDEO|DOCUMENT)-",
        stem,
    )

    if match:
        category = IPHONE_MEDIA_TYPES[match.group(1)]

        if extension in IPHONE_EXTENSIONS[category]:
            return category

        return None

    return MEDIA_TYPES.get(extension)


@dataclass
class ExtractedFile:
    original_name: str
    saved_path: str
    media_type: str
    size: int
    sha256: str


@dataclass
class ExtractionReport:
    extracted: list = field(default_factory=list)
    duplicates: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    errors: list = field(default_factory=list)

    @property
    def success_count(self):
        return len(self.extracted)

    @property
    def duplicate_count(self):
        return len(self.duplicates)


class MediaExtractor:

    def __init__(
        self,
        max_file_size=500 * 1024 * 1024,
        max_total_size=2 * 1024 * 1024 * 1024,
        max_files=10000,
    ):
        self.max_file_size = max_file_size
        self.max_total_size = max_total_size
        self.max_files = max_files

    @staticmethod
    def _is_safe_path(filename):
        if not filename or "\x00" in filename:
            return False

        if "\\" in filename or ":" in filename:
            return False

        path = PurePosixPath(filename)

        if path.is_absolute():
            return False

        if ".." in path.parts:
            return False

        return True

    @staticmethod
    def _is_symlink(info):
        mode = info.external_attr >> 16
        return stat.S_ISLNK(mode)

    @staticmethod
    def _safe_name(filename):
        name = PurePosixPath(filename).name

        name = re.sub(
            r"[^a-zA-Z0-9._-]",
            "_",
            name,
        )

        return name or "unnamed_file"

    @staticmethod
    def _unique_target(directory, filename):
        """
        Restituisce un percorso non ancora utilizzato.
        Non sovrascrive file esistenti.
        """

        target = directory / filename

        if not target.exists():
            return target

        stem = Path(filename).stem
        suffix = Path(filename).suffix
        counter = 1

        while True:
            candidate = directory / (
                f"{stem}_{counter}{suffix}"
            )

            if not candidate.exists():
                return candidate

            counter += 1

    def extract(self, zip_path, destination):
        report = ExtractionReport()

        zip_path = Path(zip_path)
        destination = Path(destination).resolve()

        if not zip_path.is_file():
            report.errors.append("ZIP file non trovato.")
            return report

        try:
            archive = ZipFile(zip_path, "r")
        except (BadZipFile, OSError) as exc:
            report.errors.append(
                f"ZIP non valido: {exc}"
            )
            return report

        hashes = set()
        total_processed = 0

        try:
            with archive:

                infos = archive.infolist()

                if len(infos) > self.max_files:
                    report.errors.append(
                        "Numero massimo di file ZIP superato."
                    )
                    return report

                destination.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                for info in infos:

                    filename = info.filename

                    if info.is_dir():
                        continue

                    if not self._is_safe_path(filename):
                        report.skipped.append({
                            "file": filename,
                            "reason": "Percorso non sicuro",
                        })
                        continue

                    if self._is_symlink(info):
                        report.skipped.append({
                            "file": filename,
                            "reason": "Collegamento simbolico non consentito",
                        })
                        continue

                    if info.flag_bits & 0x1:
                        report.skipped.append({
                            "file": filename,
                            "reason": "File ZIP protetto da password",
                        })
                        continue

                    folder = detect_media_type(filename)

                    if folder is None:
                        report.skipped.append({
                            "file": filename,
                            "reason": "Formato non supportato",
                        })
                        continue

                    if info.file_size > self.max_file_size:
                        report.skipped.append({
                            "file": filename,
                            "reason": "File troppo grande",
                        })
                        continue

                    if (
                        total_processed + info.file_size
                        > self.max_total_size
                    ):
                        report.skipped.append({
                            "file": filename,
                            "reason": "Limite totale superato",
                        })
                        continue

                    target_dir = destination / folder
                    target_dir.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    # Verifica che la cartella effettiva
                    # rimanga all'interno della destinazione.
                    resolved_dir = target_dir.resolve()

                    if not resolved_dir.is_relative_to(destination):
                        report.skipped.append({
                            "file": filename,
                            "reason": "Destinazione non sicura",
                        })
                        continue

                    temp_path = None

                    try:
                        digest = hashlib.sha256()
                        actual_size = 0

                        # Estrazione temporanea:
                        # il file finale non viene creato
                        # finché non è stato verificato.
                        with tempfile.NamedTemporaryFile(
                            mode="wb",
                            dir=target_dir,
                            prefix=".extract_",
                            delete=False,
                        ) as temporary:

                            temp_path = Path(temporary.name)

                            with archive.open(info, "r") as source:

                                while True:
                                    chunk = source.read(CHUNK_SIZE)

                                    if not chunk:
                                        break

                                    new_file_size = (
                                        actual_size + len(chunk)
                                    )

                                    new_total_size = (
                                        total_processed + len(chunk)
                                    )

                                    if new_file_size > self.max_file_size:
                                        raise ValueError(
                                            "Limite reale del file superato"
                                        )

                                    if new_total_size > self.max_total_size:
                                        raise ValueError(
                                            "Limite reale totale superato"
                                        )

                                    digest.update(chunk)
                                    temporary.write(chunk)

                                    actual_size = new_file_size
                                    total_processed = new_total_size

                        if actual_size != info.file_size:
                            raise ValueError(
                                "Dimensione diversa da quella dichiarata"
                            )

                        file_hash = digest.hexdigest()

                        if file_hash in hashes:
                            report.duplicates.append({
                                "file": filename,
                                "sha256": file_hash,
                            })
                            continue

                        safe_name = self._safe_name(filename)

                        target = self._unique_target(
                            target_dir,
                            safe_name,
                        )

                        # Hard link: creazione atomica senza
                        # sovrascrittura di un file esistente.
                        os.link(temp_path, target)

                        hashes.add(file_hash)

                        report.extracted.append(
                            ExtractedFile(
                                original_name=filename,
                                saved_path=str(target),
                                media_type=folder,
                                size=actual_size,
                                sha256=file_hash,
                            )
                        )

                    except Exception as exc:
                        report.errors.append({
                            "file": filename,
                            "reason": str(exc),
                        })

                    finally:
                        if temp_path is not None:
                            try:
                                temp_path.unlink(missing_ok=True)
                            except OSError:
                                report.errors.append({
                                    "file": filename,
                                    "reason": (
                                        "Impossibile eliminare "
                                        "il file temporaneo"
                                    ),
                                })

        except Exception as exc:
            report.errors.append({
                "archive": str(zip_path),
                "reason": str(exc),
            })

        return report
