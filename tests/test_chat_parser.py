
from datetime import datetime

from chat_parser import parse_chat


def write_chat(tmp_path, content):
    chat_file = tmp_path / "chat.txt"
    chat_file.write_text(content, encoding="utf-8")
    return str(chat_file)


def test_standard_message(tmp_path):
    path = write_chat(
        tmp_path,
        "[12/05/24, 14:32] Mario: Ciao!\n"
    )

    messages = parse_chat(path)

    assert len(messages) == 1
    assert messages[0].sender == "Mario"
    assert messages[0].text == "Ciao!"
    assert messages[0].is_system is False


def test_multiline_message(tmp_path):
    path = write_chat(
        tmp_path,
        "[12/05/24, 14:32] Mario: Ciao!\n"
        "Come stai?\n"
    )

    messages = parse_chat(path)

    assert messages[0].text == "Ciao!\nCome stai?"


def test_system_message(tmp_path):
    path = write_chat(
        tmp_path,
        "[12/05/24, 14:32] Mario ha aggiunto Luca\n"
    )

    messages = parse_chat(path)

    assert messages[0].is_system is True
    assert messages[0].sender is None


def test_image_attachment(tmp_path):
    path = write_chat(
        tmp_path,
        "[12/05/24, 14:32] Mario: <media omitted>\n"
    )

    messages = parse_chat(path)

    assert messages[0].attachment_type == "image"


def test_audio_attachment(tmp_path):
    path = write_chat(
        tmp_path,
        "[12/05/24, 14:32] Mario: audio omitted\n"
    )

    messages = parse_chat(path)

    assert messages[0].attachment_type == "audio"


def test_timestamp_with_seconds(tmp_path):
    path = write_chat(
        tmp_path,
        "[12/05/24, 14:32:45] Mario: Ciao!\n"
    )

    messages = parse_chat(path)

    assert messages[0].timestamp == datetime(
        2024, 5, 12, 14, 32, 45
    )


def test_sender_with_special_characters(tmp_path):
    path = write_chat(
        tmp_path,
        "[12/05/24, 14:32] Mario Rossi 😊: Ciao!\n"
    )

    messages = parse_chat(path)

    assert messages[0].sender == "Mario Rossi 😊"


def test_dash_format(tmp_path):
    path = write_chat(
        tmp_path,
        "12/05/24, 14:32 - Mario: Ciao!\n"
    )

    messages = parse_chat(path)

    assert len(messages) == 1
    assert messages[0].sender == "Mario"


def test_multiple_messages(tmp_path):
    path = write_chat(
        tmp_path,
        "[12/05/24, 14:32] Mario: Ciao!\n"
        "[12/05/24, 14:33] Alice: Ciao anche a te!\n"
    )

    messages = parse_chat(path)

    assert len(messages) == 2
    assert messages[0].sender == "Mario"
    assert messages[1].sender == "Alice"


def test_utf8_bom(tmp_path):
    path = tmp_path / "chat.txt"
    path.write_text(
        "[12/05/24, 14:32] Mario: Ciao!\n",
        encoding="utf-8-sig"
    )

    messages = parse_chat(str(path))

    assert len(messages) == 1
    assert messages[0].text == "Ciao!"
