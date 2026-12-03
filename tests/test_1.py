
from datetime import datetime

from chat_parser import parse_chat


def test_standard_message(tmp_path):
    chat_file = tmp_path / "chat.txt"

    chat_file.write_text(
        "[12/05/24, 14:32] Mario: Ciao!\n",
        encoding="utf-8"
    )

    messages = parse_chat(str(chat_file))

    assert len(messages) == 1
    assert messages[0].sender == "Mario"
    assert messages[0].text == "Ciao!"
    assert messages[0].timestamp == datetime(
        2024, 5, 12, 14, 32
    )


def test_multiline_message(tmp_path):
    chat_file = tmp_path / "chat.txt"

    chat_file.write_text(
        "[12/05/24, 14:32] Mario: Ciao!\n"
        "Come stai?\n",
        encoding="utf-8"
    )

    messages = parse_chat(str(chat_file))

    assert messages[0].text == "Ciao!\nCome stai?"
