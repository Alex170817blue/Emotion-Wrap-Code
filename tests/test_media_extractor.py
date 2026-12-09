
import hashlib
import zipfile

import pytest

from media_extractor import (
    MediaExtractor,
    detect_media_type,
)


@pytest.fixture
def extractor():
    return MediaExtractor(
        max_file_size=1024,
        max_total_size=4096,
    )


def create_zip(path, files):
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files:
            archive.writestr(name, content)


# --------------------------------------------------
# RICONOSCIMENTO FORMATI
# --------------------------------------------------

@pytest.mark.parametrize(
    "filename, expected",
    [
        # Android
        ("IMG-20250201-WA0001.jpg", "images"),
        ("STK-20250201-WA0001.webp", "stickers"),
        ("PTT-20250201-WA0001.opus", "audio"),
        ("VID-20250201-WA0001.mp4", "videos"),

        # iPhone
        (
            "00000022-PHOTO-2025-02-01-19-20-27.jpg",
            "images",
        ),
        (
            "00000177-AUDIO-2025-02-06-19-03-20.opus",
            "audio",
        ),
        (
            "00000419-STICKER-2025-02-16-20-41-00.webp",
            "stickers",
        ),
        (
            "00000030-VIDEO-2025-02-01-19-20-27.mp4",
            "videos",
        ),
        (
            "00000031-DOCUMENT-2025-02-01-19-20-27.pdf",
            "documents",
        ),
        (
            "00000032-DOCUMENT-2025-02-01-19-20-27.docx",
            "documents",
        ),
        (
            "00000033-DOCUMENT-2025-02-01-19-20-27.xlsx",
            "documents",
        ),
        (
            "00000034-DOCUMENT-2025-02-01-19-20-27.csv",
            "documents",
        ),

        # Estensioni non supportate
        ("chat.txt", None),
        (
            "00000022-PHOTO-2025-02-01-19-20-27.webp",
            None,
        ),
        (
            "00000031-DOCUMENT-2025-02-01-19-20-27.exe",
            None,
        ),
    ],
)
def test_detect_media_type(filename, expected):
    assert detect_media_type(filename) == expected


# --------------------------------------------------
# ESTRAZIONE
# --------------------------------------------------

def test_extract_supported_media(tmp_path, extractor):
    zip_path = tmp_path / "chat.zip"
    destination = tmp_path / "output"

    files = [
        ("IMG-20250201-WA0001.jpg", b"image"),
        ("STK-20250201-WA0002.webp", b"sticker"),
        ("PTT-20250201-WA0003.opus", b"audio"),
        ("VID-20250201-WA0004.mp4", b"video"),
        (
            "00000031-DOCUMENT-2025-02-01-19-20-27.pdf",
            b"document",
        ),
    ]

    create_zip(zip_path, files)

    report = extractor.extract(zip_path, destination)

    assert report.success_count == 5

    assert (
        destination / "images" /
        "IMG-20250201-WA0001.jpg"
    ).exists()

    assert (
        destination / "stickers" /
        "STK-20250201-WA0002.webp"
    ).exists()

    assert (
        destination / "audio" /
        "PTT-20250201-WA0003.opus"
    ).exists()

    assert (
        destination / "videos" /
        "VID-20250201-WA0004.mp4"
    ).exists()

    assert (
        destination / "documents" /
        "00000031-DOCUMENT-2025-02-01-19-20-27.pdf"
    ).exists()


def test_extract_iphone_export(tmp_path, extractor):
    zip_path = tmp_path / "iphone.zip"
    destination = tmp_path / "output"

    files = [
        (
            "00000022-PHOTO-2025-02-01-19-20-27.jpg",
            b"photo",
        ),
        (
            "00000177-AUDIO-2025-02-06-19-03-20.opus",
            b"audio",
        ),
        (
            "00000419-STICKER-2025-02-16-20-41-00.webp",
            b"sticker",
        ),
        (
            "00000030-VIDEO-2025-02-01-19-20-27.mp4",
            b"video",
        ),
        (
            "00000031-DOCUMENT-2025-02-01-19-20-27.pdf",
            b"pdf",
        ),
    ]

    create_zip(zip_path, files)

    report = extractor.extract(zip_path, destination)

    assert report.success_count == 5
    assert len(report.errors) == 0
    assert len(report.skipped) == 0


def test_unknown_files_are_skipped(tmp_path, extractor):
    zip_path = tmp_path / "chat.zip"

    create_zip(zip_path, [
        ("chat.txt", b"chat"),
        ("document.exe", b"executable"),
        ("unknown.bin", b"unknown"),
    ])

    report = extractor.extract(
        zip_path,
        tmp_path / "output",
    )

    assert report.success_count == 0
    assert len(report.skipped) == 3


# --------------------------------------------------
# SICUREZZA PERCORSI
# --------------------------------------------------

def test_path_traversal_is_rejected(tmp_path, extractor):
    zip_path = tmp_path / "chat.zip"

    create_zip(zip_path, [
        ("../outside.jpg", b"malicious"),
        ("safe.jpg", b"safe"),
    ])

    report = extractor.extract(
        zip_path,
        tmp_path / "output",
    )

    assert report.success_count == 1

    assert any(
        item["reason"] == "Percorso non sicuro"
        for item in report.skipped
    )

    assert not (tmp_path / "outside.jpg").exists()


def test_absolute_path_is_rejected(tmp_path, extractor):
    zip_path = tmp_path / "chat.zip"

    create_zip(zip_path, [
        ("/tmp/outside.jpg", b"malicious"),
    ])

    report = extractor.extract(
        zip_path,
        tmp_path / "output",
    )

    assert report.success_count == 0
    assert len(report.skipped) == 1


# --------------------------------------------------
# LIMITI DIMENSIONE
# --------------------------------------------------

def test_file_too_large_is_skipped(tmp_path, extractor):
    zip_path = tmp_path / "chat.zip"

    create_zip(zip_path, [
        ("large.jpg", b"x" * 2048),
    ])

    report = extractor.extract(
        zip_path,
        tmp_path / "output",
    )

    assert report.success_count == 0

    assert report.skipped[0]["reason"] == (
        "File troppo grande"
    )



def test_total_size_limit(tmp_path, extractor):
    zip_path = tmp_path / "chat.zip"

    create_zip(zip_path, [
        ("first.jpg", b"a" * 800),
        ("second.jpg", b"b" * 800),
        ("third.jpg", b"c" * 800),
        ("fourth.jpg", b"d" * 800),
        ("fifth.jpg", b"e" * 800),
        ("sixth.jpg", b"f" * 800),
    ])

    report = extractor.extract(
        zip_path,
        tmp_path / "output",
    )

    assert report.success_count == 5

    assert any(
        item["reason"] == "Limite totale superato"
        for item in report.skipped
    )

def test_max_files_limit(tmp_path):
    zip_path = tmp_path / "chat.zip"

    create_zip(zip_path, [
        ("one.jpg", b"a"),
        ("two.jpg", b"b"),
        ("three.jpg", b"c"),
    ])

    extractor = MediaExtractor(
        max_files=2,
    )

    report = extractor.extract(
        zip_path,
        tmp_path / "output",
    )

    assert report.success_count == 0
    assert any(
        "Numero massimo" in str(error)
        for error in report.errors
    )


# --------------------------------------------------
# DUPLICATI E NOMI
# --------------------------------------------------

def test_duplicate_content_is_detected(tmp_path, extractor):
    zip_path = tmp_path / "chat.zip"

    content = b"same image content"

    create_zip(zip_path, [
        ("image1.jpg", content),
        ("image2.jpg", content),
    ])

    report = extractor.extract(
        zip_path,
        tmp_path / "output",
    )

    assert report.success_count == 1
    assert report.duplicate_count == 1


def test_same_filename_does_not_overwrite(tmp_path, extractor):
    zip_path = tmp_path / "chat.zip"
    destination = tmp_path / "output"

    create_zip(zip_path, [
        ("folder1/image.jpg", b"first"),
        ("folder2/image.jpg", b"second"),
    ])

    report = extractor.extract(zip_path, destination)

    assert report.success_count == 2

    first = destination / "images" / "image.jpg"
    second = destination / "images" / "image_1.jpg"

    assert first.exists()
    assert second.exists()
    assert first.read_bytes() != second.read_bytes()


def test_sha256_is_correct(tmp_path, extractor):
    zip_path = tmp_path / "chat.zip"
    content = b"test image content"

    create_zip(zip_path, [
        ("image.jpg", content),
    ])

    report = extractor.extract(
        zip_path,
        tmp_path / "output",
    )

    expected_hash = hashlib.sha256(content).hexdigest()

    assert report.success_count == 1
    assert report.extracted[0].sha256 == expected_hash


# --------------------------------------------------
# GESTIONE ERRORI
# --------------------------------------------------

def test_missing_zip_returns_error(tmp_path, extractor):
    report = extractor.extract(
        tmp_path / "missing.zip",
        tmp_path / "output",
    )

    assert report.success_count == 0
    assert len(report.errors) == 1


def test_corrupted_zip_returns_error(tmp_path, extractor):
    zip_path = tmp_path / "corrupted.zip"
    zip_path.write_bytes(b"not a zip file")

    report = extractor.extract(
        zip_path,
        tmp_path / "output",
    )

    assert report.success_count == 0
    assert len(report.errors) == 1


def test_extracted_content_matches_original(tmp_path, extractor):
    zip_path = tmp_path / "chat.zip"
    destination = tmp_path / "output"

    content = b"original media content"

    create_zip(zip_path, [
        ("image.jpg", content),
    ])

    report = extractor.extract(zip_path, destination)

    extracted_path = destination / "images" / "image.jpg"

    assert report.success_count == 1
    assert extracted_path.read_bytes() == content


def test_iphone_document_wrong_extension_is_skipped(
    tmp_path,
    extractor,
):
    zip_path = tmp_path / "chat.zip"

    create_zip(zip_path, [
        (
            "00000031-DOCUMENT-2025-02-01-19-20-27.exe",
            b"executable",
        ),
    ])

    report = extractor.extract(
        zip_path,
        tmp_path / "output",
    )

    assert report.success_count == 0
    assert len(report.skipped) == 1


def test_iphone_photo_wrong_extension_is_skipped(
    tmp_path,
    extractor,
):
    zip_path = tmp_path / "chat.zip"

    create_zip(zip_path, [
        (
            "00000022-PHOTO-2025-02-01-19-20-27.webp",
            b"not a photo",
        ),
    ])

    report = extractor.extract(
        zip_path,
        tmp_path / "output",
    )

    assert report.success_count == 0
    assert len(report.skipped) == 1
