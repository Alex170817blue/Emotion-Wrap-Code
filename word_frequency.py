
import re
from collections import Counter
from typing import Iterable, Optional

from chat_parser import ChatMessage, parse_chat


ITALIAN_STOPWORDS = {
    "a", "ad", "al", "alla", "allo", "ai", "agli", "alle",
    "anche", "avere", "abbiamo", "abbia", "abbiano", "avevo",
    "che", "chi", "ci", "coi", "col", "come", "con", "cosa",
    "cui", "da", "dal", "dalla", "dallo", "dai", "dagli",
    "dalle", "de", "del", "della", "dello", "dei", "degli",
    "delle", "di", "dove", "e", "è", "ed", "era", "erano",
    "essere", "fa", "fai", "fanno", "fare", "fra", "gli",
    "ha", "hai", "hanno", "ho", "i", "il", "in", "io",
    "la", "le", "lei", "li", "lo", "loro", "lui", "ma",
    "me", "mi", "mia", "mie", "miei", "mio", "ne", "nei",
    "nel", "nella", "nelle", "nello", "no", "noi", "non",
    "nostra", "nostre", "nostri", "nostro", "o", "per",
    "perché", "più", "poi", "quale", "quali", "quando",
    "quanto", "quanta", "quanti", "quante", "quasi",
    "quella", "quelle", "quelli", "quello", "questa",
    "queste", "questi", "questo", "qui", "quindi",
    "se", "sei", "senza", "si", "sia", "siamo", "siete",
    "sono", "sta", "stai", "stanno", "sto", "su", "sua",
    "sue", "sugli", "sui", "sul", "sulla", "sulle",
    "sullo", "suo", "suoi", "tra", "tu", "tua", "tue",
    "tuoi", "un", "una", "uno", "voi", "vostra",
    "vostre", "vostri", "vostro", "anche", "ancora",
    "molto", "molta", "molti", "molte", "tanto",
    "tanta", "tanti", "tante", "tutto", "tutta",
    "tutti", "tutte",
}

# Tokenizzazione: parole italiane, apostrofi interni ed emoji.
WORD_PATTERN = re.compile(
    r"[a-zàèéìòù]+(?:['’][a-zàèéìòù]+)*",
    re.IGNORECASE
)

URL_PATTERN = re.compile(
    r"https?://\S+|www\.\S+",
    re.IGNORECASE
)

ATTACHMENT_PATTERN = re.compile(
    r"<media omitted>|<allegato omesso>|"
    r"immagine omessa|video omesso|"
    r"audio omesso|sticker omesso|"
    r"file allegato|attached file",
    re.IGNORECASE
)


EMOJI_PATTERN = re.compile(
    "(?:["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002600-\U000026FF"
    "\U00002700-\U000027BF"
    "]\uFE0F?)+"
)



def clean_text(text: str) -> str:
    """Rimuove URL e indicatori testuali degli allegati."""

    text = URL_PATTERN.sub(" ", text)
    text = ATTACHMENT_PATTERN.sub(" ", text)

    return text.lower().strip()


def tokenize(text: str, include_stopwords: bool = False):
    """Estrae le parole dal testo."""

    text = clean_text(text)

    words = WORD_PATTERN.findall(text)

    if not include_stopwords:
        words = [
            word for word in words
            if word not in ITALIAN_STOPWORDS
        ]

    return words


def extract_emojis(text: str):
    """Estrae le emoji senza modificarne il testo originale."""

    return EMOJI_PATTERN.findall(text)


def get_messages(
    file_path: Optional[str] = None,
    messages: Optional[Iterable[ChatMessage]] = None,
):
    """Carica i messaggi oppure utilizza quelli già disponibili."""

    if messages is not None and file_path is not None:
        raise ValueError(
            "Fornire file_path oppure messages, non entrambi."
        )

    if messages is None:
        if file_path is None:
            raise ValueError(
                "Specificare file_path oppure messages."
            )

        messages = parse_chat(file_path)

    return [
        message for message in messages
        if not message.is_system
    ]


def word_frequency(
    file_path: Optional[str] = None,
    top_n: int = 20,
    person_name: Optional[str] = None,
    messages: Optional[Iterable[ChatMessage]] = None,
):
    """
    Calcola le parole più frequenti.

    Mantiene la compatibilità con word_frequency(file_path, top_n).
    """

    if top_n < 1:
        raise ValueError("top_n deve essere almeno 1.")

    chat_messages = get_messages(file_path, messages)

    if person_name is not None:
        chat_messages = [
            message for message in chat_messages
            if message.sender == person_name
        ]

    words = []

    for message in chat_messages:
        words.extend(tokenize(message.text))

    return Counter(words).most_common(top_n)


def participant_word_frequency(
    file_path: Optional[str] = None,
    top_n: int = 20,
    messages: Optional[Iterable[ChatMessage]] = None,
):
    """Restituisce le parole più frequenti per ogni partecipante."""

    if top_n < 1:
        raise ValueError("top_n deve essere almeno 1.")

    chat_messages = get_messages(file_path, messages)

    participant_words = {}

    for message in chat_messages:
        if message.sender is None:
            continue

        participant_words.setdefault(
            message.sender, Counter()
        )

        participant_words[message.sender].update(
            tokenize(message.text)
        )

    return {
        participant: counter.most_common(top_n)
        for participant, counter in participant_words.items()
    }


def extract_ngrams(words, n=2):
    """Genera sequenze consecutive di n parole."""

    if n < 2:
        raise ValueError("n deve essere almeno 2.")

    return [
        tuple(words[index:index + n])
        for index in range(len(words) - n + 1)
    ]


def ngram_frequency(
    file_path: Optional[str] = None,
    n: int = 2,
    top_n: int = 20,
    person_name: Optional[str] = None,
    messages: Optional[Iterable[ChatMessage]] = None,
):
    """Calcola gli n-grammi più frequenti."""

    if top_n < 1:
        raise ValueError("top_n deve essere almeno 1.")

    chat_messages = get_messages(file_path, messages)

    if person_name is not None:
        chat_messages = [
            message for message in chat_messages
            if message.sender == person_name
        ]

    counter = Counter()

    for message in chat_messages:
        words = tokenize(message.text)
        counter.update(extract_ngrams(words, n))

    return [
        (" ".join(ngram), count)
        for ngram, count in counter.most_common(top_n)
    ]


def characteristic_words(
    file_path: Optional[str] = None,
    top_n: int = 20,
    messages: Optional[Iterable[ChatMessage]] = None,
):
    """
    Trova le parole relativamente più caratteristiche
    di ciascun partecipante.

    Usa il rapporto tra frequenza relativa della parola
    nel partecipante e frequenza relativa nel resto della chat.
    """

    if top_n < 1:
        raise ValueError("top_n deve essere almeno 1.")

    chat_messages = get_messages(file_path, messages)

    participant_counters = {}

    for message in chat_messages:
        if message.sender is None:
            continue

        participant_counters.setdefault(
            message.sender, Counter()
        )

        participant_counters[message.sender].update(
            tokenize(message.text)
        )

    results = {}

    for participant, own_counter in participant_counters.items():

        other_counter = Counter()

        for other_participant, counter in participant_counters.items():
            if other_participant != participant:
                other_counter.update(counter)

        own_total = sum(own_counter.values())
        other_total = sum(other_counter.values())

        if own_total == 0:
            results[participant] = []
            continue

        if other_total == 0:
            other_total = 1

        scores = []

        for word, own_count in own_counter.items():
            own_rate = own_count / own_total
            other_rate = other_counter[word] / other_total

            score = own_rate / (other_rate + 1e-9)

            scores.append({
                "word": word,
                "count": own_count,
                "score": round(score, 3),
            })

        results[participant] = sorted(
            scores,
            key=lambda item: (
                item["score"],
                item["count"]
            ),
            reverse=True
        )[:top_n]

    return results


def emoji_frequency(
    file_path: Optional[str] = None,
    top_n: int = 20,
    person_name: Optional[str] = None,
    messages: Optional[Iterable[ChatMessage]] = None,
):
    """Calcola le emoji più utilizzate."""

    if top_n < 1:
        raise ValueError("top_n deve essere almeno 1.")

    chat_messages = get_messages(file_path, messages)

    if person_name is not None:
        chat_messages = [
            message for message in chat_messages
            if message.sender == person_name
        ]

    counter = Counter()

    for message in chat_messages:
        counter.update(extract_emojis(message.text))

    return counter.most_common(top_n)
