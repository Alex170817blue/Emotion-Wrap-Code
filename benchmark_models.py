
import os

# Impedisce richieste al modello remoto.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import csv
import json
from pathlib import Path
from collections import defaultdict

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)


DATASET = Path("tests/fixtures/sentiment_it.json")
OUTPUT_DIR = Path("output/benchmark")

MODEL_PATHS = {
    "feel_it": Path("models/feel-it-sentiment"),
    "cardiffnlp": Path("models/cardiffnlp"),
    "neuraly": Path("models/neuraly"),
}

LABELS = ["positive", "negative", "neutral"]


def normalize_label(label):
    label = label.lower().strip()

    aliases = {
        "positive": "positive",
        "pos": "positive",
        "negative": "negative",
        "neg": "negative",
        "neutral": "neutral",
        "neu": "neutral",
    }

    return aliases.get(label)


def load_classifier(model_path, model_name):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Modello non trovato: {model_path}. "
            "Esegui prima download_models.py."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        local_files_only=True,
    )

    model.eval()

    id2label = model.config.id2label

    # Neuraly documenta esplicitamente l'ordine:
    # negative, neutral, positive.
    if model_name == "neuraly":
        label_map = {
            0: "negative",
            1: "neutral",
            2: "positive",
        }
    else:
        label_map = {}

        for index, raw_label in id2label.items():
            normalized = normalize_label(raw_label)

            if normalized:
                label_map[int(index)] = normalized

    if not label_map:
        raise ValueError(
            f"Etichette non riconosciute per {model_name}: "
            f"{id2label}"
        )

    return tokenizer, model, label_map


def predict(text, tokenizer, model, label_map):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    )

    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0]

    predicted_index = int(torch.argmax(probabilities))

    return {
        "label": label_map[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": probabilities.tolist(),
    }



def calculate_metrics(results, model_name):
    # FEEL-IT è binario: valutiamo il confronto
    # positivo/negativo sui soli esempi non neutrali.
    if model_name == "feel_it":
        evaluated = [
            item for item in results
            if item["expected"] != "neutral"
        ]
        labels = ["positive", "negative"]
    else:
        evaluated = results
        labels = ["positive", "negative", "neutral"]

    matrix = defaultdict(lambda: defaultdict(int))

    for item in evaluated:
        matrix[item["expected"]][item["predicted"]] += 1

    accuracy = sum(
        item["expected"] == item["predicted"]
        for item in evaluated
    ) / len(evaluated)

    f1_scores = []

    print(f"\n{'=' * 50}")
    print(f"MODEL: {model_name}")
    print(f"Examples evaluated: {len(evaluated)}")
    print(f"{'=' * 50}")

    print("\nCONFUSION MATRIX")
    print("Expected / Predicted:", labels)

    for label in labels:
        print(label, [matrix[label][pred] for pred in labels])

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

        print(
            f"{label}: "
            f"precision={precision:.2%}, "
            f"recall={recall:.2%}, "
            f"F1={f1:.2%}"
        )

    macro_f1 = sum(f1_scores) / len(f1_scores)

    print(f"\nAccuracy: {accuracy:.2%}")
    print(f"Macro F1: {macro_f1:.2%}")

    if model_name == "feel_it":
        print(
            "Note: neutral examples excluded. "
            "This model does not provide a neutral class."
        )

    return {
        "model": model_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "evaluated_examples": len(evaluated),
    }



def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with DATASET.open(encoding="utf-8") as file:
        dataset = json.load(file)

    summaries = []

    for model_name, model_path in MODEL_PATHS.items():
        print(f"\nLoading {model_name}...")

        tokenizer, model, label_map = load_classifier(
            model_path,
            model_name,
        )

        results = []

        for item in dataset:
            prediction = predict(
                item["text"],
                tokenizer,
                model,
                label_map,
            )

            result = {
                "text": item["text"],
                "expected": item["label"],
                "predicted": prediction["label"],
                "confidence": prediction["confidence"],
            }

            results.append(result)

            if result["expected"] != result["predicted"]:
                print("\nMISCLASSIFICATION")
                print("Text:", result["text"])
                print("Expected:", result["expected"])
                print("Predicted:", result["predicted"])

        summary = calculate_metrics(results, model_name)
        summaries.append(summary)

        csv_path = OUTPUT_DIR / f"{model_name}_results.csv"

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "text",
                    "expected",
                    "predicted",
                    "confidence",
                ],
            )

            writer.writeheader()
            writer.writerows(results)

        del model
        del tokenizer

    print("\nFINAL COMPARISON")

    for result in summaries:
        print(
            f"{result['model']}: "
            f"Accuracy={result['accuracy']:.2%}, "
            f"Macro F1={result['macro_f1']:.2%}"
        )


if __name__ == "__main__":
    main()
