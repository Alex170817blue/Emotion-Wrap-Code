
import json
from collections import defaultdict
from pathlib import Path

from textblob import TextBlob


DATASET = Path("tests/fixtures/sentiment_it.json")


def predict_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0.1:
        return "positive"

    if polarity < -0.1:
        return "negative"

    return "neutral"


def calculate_metrics(results):
    labels = ["positive", "negative", "neutral"]

    matrix = defaultdict(lambda: defaultdict(int))

    for expected, predicted in results:
        matrix[expected][predicted] += 1

    print("\nCONFUSION MATRIX")
    print("Expected / Predicted:", labels)

    for label in labels:
        print(
            label,
            [matrix[label][pred] for pred in labels]
        )

    print("\nCLASSIFICATION METRICS")

    f1_scores = []

    for label in labels:
        tp = matrix[label][label]

        fp = sum(
            matrix[other][label]
            for other in labels if other != label
        )

        fn = sum(
            matrix[label][other]
            for other in labels if other != label
        )

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        f1_scores.append(f1)

        print(f"\n{label.upper()}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall:    {recall:.2%}")
        print(f"F1-score:  {f1:.2%}")

    accuracy = sum(
        expected == predicted
        for expected, predicted in results
    ) / len(results)

    print(f"\nAccuracy: {accuracy:.2%}")
    print(f"Macro F1: {sum(f1_scores) / len(f1_scores):.2%}")


def main():
    with DATASET.open(encoding="utf-8") as file:
        dataset = json.load(file)

    results = []

    for item in dataset:
        expected = item["label"]
        predicted = predict_sentiment(item["text"])

        results.append((expected, predicted))

        if expected != predicted:
            print("\nMISCLASSIFICATION")
            print("Text:", item["text"])
            print("Expected:", expected)
            print("Predicted:", predicted)

    calculate_metrics(results)


if __name__ == "__main__":
    main()
