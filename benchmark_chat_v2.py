
import os
import csv
import time
from pathlib import Path
from collections import defaultdict

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

# ============================================================
# CONFIGURAZIONE OFFLINE
# ============================================================

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output" / "benchmark_chat_v2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

LABELS = ["negative", "neutral", "positive"]

MODEL_PATHS = {
    "cardiffnlp": MODELS_DIR / "cardiffnlp",
    "neuraly": MODELS_DIR / "neuraly",
}

# ============================================================
# DATASET: 54 MESSAGGI SINTETICI
# ============================================================

DATASET = [
    # POSITIVE (18)
    ("Sono davvero felice di averti conosciuto", "positive"),
    ("Mi hai fatto sorridere tutta la giornata", "positive"),
    ("Grazie mille, sei stato gentilissimo", "positive"),
    ("Non vedo l'ora di rivederti", "positive"),
    ("Ti voglio davvero tanto bene", "positive"),
    ("Oggi è stata una giornata bellissima", "positive"),
    ("Sono fiero di quello che hai fatto", "positive"),
    ("Mi fa piacere sentirti", "positive"),
    ("Che bella notizia, sono contentissimo!", "positive"),
    ("Con te riesco sempre a stare bene", "positive"),
    ("Ahahah mi fai morire dal ridere", "positive"),
    ("Sei una persona davvero speciale", "positive"),
    ("È stato bellissimo passare del tempo insieme", "positive"),
    ("Grazie per esserci sempre", "positive"),
    ("Sono proprio fortunato ad averti nella mia vita", "positive"),
    ("Mi hai migliorato la giornata", "positive"),
    ("Che bello, sono felicissima per te!", "positive"),
    ("Ti auguro tutto il meglio", "positive"),

    # NEGATIVE (18)
    ("Oggi mi sento davvero triste", "negative"),
    ("Sono molto arrabbiato per quello che è successo", "negative"),
    ("Non riesco a smettere di preoccuparmi", "negative"),
    ("Mi dispiace, ci sono rimasto male", "negative"),
    ("Questa situazione mi sta facendo stare male", "negative"),
    ("Sono stanco di discutere sempre", "negative"),
    ("Mi sento completamente solo", "negative"),
    ("Non ne posso più di questa giornata", "negative"),
    ("Mi hai deluso tantissimo", "negative"),
    ("Ho paura che le cose vadano male", "negative"),
    ("Non ho proprio voglia di parlare", "negative"),
    ("Che nervoso, non è possibile!", "negative"),
    ("Mi manca tantissimo", "negative"),
    ("È stata una giornata terribile", "negative"),
    ("Non riesco a perdonarti", "negative"),
    ("Mi sento sotto pressione", "negative"),
    ("Sono davvero frustrato", "negative"),
    ("Non so più cosa fare", "negative"),

    # NEUTRAL (18)
    ("A che ora ci vediamo domani?", "neutral"),
    ("Ti mando il documento stasera", "neutral"),
    ("Sono arrivato a casa", "neutral"),
    ("Domani devo andare al lavoro", "neutral"),
    ("Hai visto il messaggio di Marco?", "neutral"),
    ("Il treno parte alle otto", "neutral"),
    ("Ci sentiamo più tardi", "neutral"),
    ("Ho comprato il pane e il latte", "neutral"),
    ("La riunione è stata spostata a venerdì", "neutral"),
    ("Mi puoi mandare l'indirizzo?", "neutral"),
    ("Oggi piove molto", "neutral"),
    ("Ho appena finito di mangiare", "neutral"),
    ("Va bene, facciamo così", "neutral"),
    ("Ti aggiorno appena arrivo", "neutral"),
    ("Domani dovrebbe piovere", "neutral"),
    ("A che ora finisci?", "neutral"),
    ("Ho lasciato le chiavi sul tavolo", "neutral"),
    ("Ci sono novità sul progetto?", "neutral"),
]


# ============================================================
# NORMALIZZAZIONE DELLE LABEL
# ============================================================

def normalize_label(label):
    label = str(label).lower().strip()

    aliases = {
        "negative": "negative",
        "neg": "negative",
        "label_0": "negative",

        "neutral": "neutral",
        "neu": "neutral",
        "label_1": "neutral",

        "positive": "positive",
        "pos": "positive",
        "label_2": "positive",
    }

    return aliases.get(label)


def get_label_mapping(model):
    """
    Legge le etichette dal config del modello.
    Se sono LABEL_0, LABEL_1, LABEL_2,
    utilizza l'ordine documentato per i modelli.
    """

    id2label = model.config.id2label

    mapping = {}

    for index in range(model.config.num_labels):
        raw_label = id2label.get(index, id2label.get(str(index), ""))

        normalized = normalize_label(raw_label)

        if normalized is not None:
            mapping[index] = normalized

    if len(mapping) == model.config.num_labels:
        return mapping

    # Fallback documentato per questi modelli:
    # negative, neutral, positive
    if model.config.num_labels == 3:
        print("ATTENZIONE: label generiche, uso fallback documentato.")
        return {
            0: "negative",
            1: "neutral",
            2: "positive",
        }

    raise ValueError(
        f"Numero di classi non supportato: {model.config.num_labels}"
    )


# ============================================================
# CARICAMENTO MODELLI
# ============================================================

def load_model(model_name, model_path):

    if not model_path.exists():
        raise FileNotFoundError(
            f"Modello non trovato: {model_path}"
        )

    print(f"\nCaricamento modello: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        local_files_only=True,
    )

    model.to(DEVICE)
    model.eval()

    label_mapping = get_label_mapping(model)

    print("Configurazione etichette:", model.config.id2label)
    print("Mapping utilizzato:", label_mapping)

    return tokenizer, model, label_mapping


# ============================================================
# PREDIZIONE
# ============================================================

def predict_sentiment(text, tokenizer, model, label_mapping):

    start = time.perf_counter()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )

    with torch.inference_mode():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)[0]

    predicted_index = int(torch.argmax(probabilities))

    prediction = label_mapping[predicted_index]

    elapsed = time.perf_counter() - start

    probability_dict = {
        label_mapping[index]: float(probabilities[index])
        for index in range(len(probabilities))
    }

    return prediction, probability_dict, elapsed


# ============================================================
# BENCHMARK
# ============================================================

def evaluate_model(model_name, model_path):

    tokenizer, model, label_mapping = load_model(
        model_name,
        model_path,
    )

    y_true = []
    y_pred = []
    results = []
    times = []

    for index, (message, expected) in enumerate(DATASET, start=1):

        prediction, probabilities, elapsed = predict_sentiment(
            message,
            tokenizer,
            model,
            label_mapping,
        )

        y_true.append(expected)
        y_pred.append(prediction)
        times.append(elapsed)

        row = {
            "id": index,
            "message": message,
            "expected": expected,
            "predicted": prediction,
            "correct": expected == prediction,
            "inference_time_ms": round(elapsed * 1000, 3),
        }

        for label in LABELS:
            row[f"prob_{label}"] = round(
                probabilities.get(label, 0.0),
                6,
            )

        results.append(row)

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0,
    )

    summary = {
        "model": model_name,
        "accuracy": accuracy,
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "macro_f1": f1.mean(),
        "mean_inference_ms": sum(times) / len(times) * 1000,
        "total_inference_seconds": sum(times),
        "correct": sum(
            expected == predicted
            for expected, predicted in zip(y_true, y_pred)
        ),
        "total": len(DATASET),
    }

    print("\n" + "=" * 60)
    print(f"RISULTATI: {model_name}")
    print("=" * 60)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {precision.mean():.4f}")
    print(f"Macro Recall: {recall.mean():.4f}")
    print(f"Macro F1: {f1.mean():.4f}")
    print(f"Tempo medio: {summary['mean_inference_ms']:.2f} ms")

    print("\nClassification report:")
    print(report)

    print("Confusion matrix:")
    print(matrix)

    # CSV dettagliato
    csv_path = OUTPUT_DIR / f"{model_name}_results.csv"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )
        writer.writeheader()
        writer.writerows(results)

    return summary, results, matrix


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("EMOTION WRAPPED - SENTIMENT BENCHMARK V2")
    print("=" * 60)

    print(f"Dispositivo: {DEVICE}")
    print(f"Messaggi: {len(DATASET)}")
    print(f"Output: {OUTPUT_DIR}")

    summaries = []

    for model_name, model_path in MODEL_PATHS.items():

        summary, results, matrix = evaluate_model(
            model_name,
            model_path,
        )

        summaries.append(summary)

    # CSV comparativo
    comparison_path = OUTPUT_DIR / "model_comparison.csv"

    with open(
        comparison_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summaries[0].keys(),
        )

        writer.writeheader()
        writer.writerows(summaries)

    print("\n" + "=" * 60)
    print("CONFRONTO FINALE")
    print("=" * 60)

    for summary in summaries:
        print(
            f"{summary['model']}: "
            f"Accuracy={summary['accuracy']:.4f} | "
            f"Macro F1={summary['macro_f1']:.4f} | "
            f"Tempo medio={summary['mean_inference_ms']:.2f} ms"
        )

    print("\nBenchmark completato.")
    print(f"Risultati salvati in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
