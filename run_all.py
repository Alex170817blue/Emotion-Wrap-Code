
from temporal_analysis import temporal_analysis
from word_frequency import word_frequency
from person_analysis import sentiment_breakdown


def run_all(file_path, person_name):
    print("Starting analysis...")

    temporal_results = temporal_analysis(file_path)
    word_results = word_frequency(file_path)
    sentiment_results = sentiment_breakdown(
        file_path,
        person_name
    )

    print("\nTemporal analysis:")
    print(temporal_results)

    print("\nWord frequency:")
    print(word_results)

    print("\nSentiment analysis:")
    print(sentiment_results)


if __name__ == "__main__":
    chat_file = "data/chat.txt"
    person = input("Enter participant name: ")

    run_all(chat_file, person)
