
from chat_parser import parse_chat
from temporal_analysis import temporal_analysis
from word_frequency import (
    word_frequency,
    participant_word_frequency,
    characteristic_words,
    emoji_frequency,
    ngram_frequency,
)


def run_all(file_path, person_name=None):
    print("Starting Emotion Wrapped analysis...")

    # 1. Carichiamo la conversazione una sola volta.
    messages = parse_chat(file_path)

    print(f"\nMessages loaded: {len(messages)}")

    # 2. Analisi temporale.
    temporal_results = temporal_analysis(
        messages=messages
    )

    # 3. Analisi delle parole.
    words_results = word_frequency(
        messages=messages
    )

    participant_words = participant_word_frequency(
        messages=messages
    )

    characteristic_results = characteristic_words(
        messages=messages
    )

    emoji_results = emoji_frequency(
        messages=messages
    )

    bigrams_results = ngram_frequency(
        messages=messages,
        n=2
    )

    # 4. Analisi individuale, se richiesta.
    individual_results = None

    if person_name:
        individual_results = {
            "temporal": temporal_analysis(
                messages=messages,
                person_name=person_name
            ),
            "words": word_frequency(
                messages=messages,
                person_name=person_name
            ),
            "emojis": emoji_frequency(
                messages=messages,
                person_name=person_name
            ),
        }

    # 5. Raccogliamo tutti i risultati.
    results = {
        "temporal": temporal_results,
        "words": words_results,
        "participant_words": participant_words,
        "characteristic_words": characteristic_results,
        "emojis": emoji_results,
        "bigrams": bigrams_results,
        "individual": individual_results,
    }

    print("\nAnalysis completed!")

    print("\nMost frequent words:")
    print(words_results)

    print("\nEmoji frequency:")
    print(emoji_results)

    print("\nMost active day:")
    print(temporal_results["most_active_day"])

    print("\nParticipant comparison:")
    print(temporal_results["participant_comparison"])

    return results


if __name__ == "__main__":
    chat_file = "data/chat.txt"

    person = input(
        "Enter participant name (leave empty for full chat): "
    ).strip()

    run_all(
        chat_file,
        person_name=person or None
    )
