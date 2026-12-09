
import os
# Impedisce a Hugging Face di cercare aggiornamenti online.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import re
from collections import Counter
from typing import Iterable, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from chat_parser import ChatMessage





DEFAULT_MODEL_PATH = "models/cardiffnlp"

LABELS = ("negative", "neutral", "positive")

ATTACHMENT_PATTERN = re.compile(
    r"<media omitted>|<allegato omesso>|"
    r"immagine omessa|video omesso|audio omesso|"
    r"sticker omesso|file allegato|attached file",
    re.IGNORECASE,
)

URL_PATTERN = re.compile(
    r"https?://\S+|www\.\S+",
    re.IGNORECASE,
)


def prepare_message_text(text: str) -> str:
    """Prepara il testo senza eliminare emoji o punteggiatura."""

    text = ATTACHMENT_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" ", text)

    return re.sub(r"\s+", " ", text).strip()


def is_analyzable_text(text: str) -> bool:
    """Verifica se un messaggio contiene testo analizzabile."""

    if not isinstance(text, str):
        return False

    return bool(prepare_message_text(text))


def classify_probabilities(
    probabilities,
    abstain_threshold=0.60,
    margin_threshold=0.15,
):
    """Classifica probabilità negative, neutral e positive."""

    if not 0 <= abstain_threshold <= 1:
        raise ValueError("abstain_threshold deve essere tra 0 e 1.")

    if not 0 <= margin_threshold <= 1:
        raise ValueError("margin_threshold deve essere tra 0 e 1.")

    if set(probabilities) != set(LABELS):
        raise ValueError("Servono le probabilità negative, neutral e positive.")

    scores = {
        label: float(probabilities[label])
        for label in LABELS
    }

    if any(not 0 <= value <= 1 for value in scores.values()):
        raise ValueError("Le probabilità devono essere comprese tra 0 e 1.")

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    best_label, confidence = ranked[0]
    second_confidence = ranked[1][1]
    margin = confidence - second_confidence

    abstained = (
        confidence < abstain_threshold
        or margin < margin_threshold
    )

    return {
        "label": "uncertain" if abstained else best_label,
        "model_label": best_label,
        "confidence": round(confidence, 4),
        "margin": round(margin, 4),
        "abstained": abstained,
        "probabilities": {
            label: round(scores[label], 4)
            for label in LABELS
        },
    }


def aggregate_predictions(predictions):
    """Aggrega le classificazioni in statistiche complessive."""

    labels = ("negative", "neutral", "positive", "uncertain")

    counts = Counter(
        prediction["label"]
        for prediction in predictions
    )

    total = len(predictions)

    return {
        "total_analyzed": total,
        "counts": {
            label: counts.get(label, 0)
            for label in labels
        },
    }



def resolve_label_mapping(config):
    """
    Traduce gli indici del modello nelle tre classi canoniche.

    Per CardiffNLP la configurazione attesa è:
    0 = negative, 1 = neutral, 2 = positive.
    """

    if config.num_labels != 3:
        raise ValueError(
            f"Attese 3 classi, trovate {config.num_labels}."
        )

    id2label = config.id2label

    normalized = {}

    for index in range(config.num_labels):
        raw_label = id2label.get(
            index,
            id2label.get(str(index), "")
        )
        label = str(raw_label).lower()

        for canonical in LABELS:
            if canonical in label:
                normalized[index] = canonical
                break

    if set(normalized.values()) == set(LABELS):
        return normalized

    # Fallback specifico per CardiffNLP.
    return {
        0: "negative",
        1: "neutral",
        2: "positive",
    }
    


class SentimentAnalyzer:
    """
    Motore di sentiment locale basato su CardiffNLP.

    Il modello viene caricato una sola volta per istanza.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        abstain_threshold: float = 0.60,
        margin_threshold: float = 0.15,
        batch_size: int = 16,
        max_length: int = 128,
    ):

        if not 0 <= abstain_threshold <= 1:
            raise ValueError(
                "abstain_threshold deve essere tra 0 e 1."
            )

        if not 0 <= margin_threshold <= 1:
            raise ValueError(
                "margin_threshold deve essere tra 0 e 1."
            )

        if batch_size < 1:
            raise ValueError("batch_size deve essere almeno 1.")

        if max_length < 1:
            raise ValueError("max_length deve essere almeno 1.")

        if not os.path.isdir(model_path):
            raise FileNotFoundError(
                f"Cartella del modello non trovata: {model_path}"
            )

        self.model_path = model_path
        self.abstain_threshold = abstain_threshold
        self.margin_threshold = margin_threshold
        self.batch_size = batch_size
        self.max_length = max_length

        self.device = torch.device("cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            local_files_only=True,
        )

        self.model.to(self.device)
        self.model.eval()

        self.label_mapping = resolve_label_mapping(
            self.model.config
        )

    def _predict_batch(self, texts):
        """Esegue l'inferenza su un gruppo di messaggi."""

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }

        with torch.no_grad():
            outputs = self.model(**encoded)
            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )

        return probabilities.cpu().tolist()

    def _classify_probabilities(self, probabilities):
        """Applica la soglia di astensione alle probabilità."""

        scores = {
            self.label_mapping[index]: float(probability)
            for index, probability in enumerate(probabilities)
        }

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        best_label, confidence = ranked[0]
        second_confidence = ranked[1][1]

        margin = confidence - second_confidence

        abstained = (
            confidence < self.abstain_threshold
            or margin < self.margin_threshold
        )

        predicted_label = (
            "uncertain" if abstained else best_label
        )

        return {
            "label": predicted_label,
            "model_label": best_label,
            "confidence": round(confidence, 4),
            "margin": round(margin, 4),
            "abstained": abstained,
            "probabilities": {
                label: round(scores[label], 4)
                for label in LABELS
            },
        }

    def _build_summary(
        self,
        participant_name,
        total_messages,
        results,
        skipped,
    ):
        labels = ("negative", "neutral", "positive", "uncertain")

        counts = Counter(
            result["label"] for result in results
        )

        analyzed_messages = len(results)

        if analyzed_messages:
            percentages = {
                label: round(
                    counts.get(label, 0)
                    / analyzed_messages * 100,
                    2,
                )
                for label in labels
            }

            average_probabilities = {
                label: round(
                    sum(
                        result["probabilities"][label]
                        for result in results
                    ) / analyzed_messages,
                    4,
                )
                for label in ("negative", "neutral", "positive")
            }
        else:
            percentages = {
                label: 0.0 for label in labels
            }

            average_probabilities = {
                label: 0.0
                for label in ("negative", "neutral", "positive")
            }

        return {
            "participant": participant_name,
            "total_messages": total_messages,
            "analyzed_messages": analyzed_messages,
            "skipped_messages": len(skipped),
            "counts": {
                label: counts.get(label, 0)
                for label in labels
            },
            "percentages": percentages,
            "average_probabilities": average_probabilities,
            "messages": results,
            "skipped": skipped,
        }

    
    def analyze_all(self, messages):
        """
        Analizza tutta la conversazione una sola volta.

        L'inferenza viene eseguita a batch; i risultati vengono
        poi riutilizzati per costruire le statistiche individuali.
        """

        messages = list(messages)

        participants = sorted({
            message.sender
            for message in messages
            if not message.is_system
            and message.sender is not None
        })

        texts_to_predict = []
        message_metadata = []
        skipped = []

        # 1. Preparazione dei messaggi.
        for message in messages:
            if message.is_system:
                continue

            cleaned_text = prepare_message_text(message.text)

            if not cleaned_text:
                skipped.append({
                    "sender": message.sender,
                    "timestamp": message.timestamp.isoformat(),
                    "reason": "empty_after_cleaning",
                })
                continue

            texts_to_predict.append(cleaned_text)

            message_metadata.append({
                "sender": message.sender,
                "timestamp": message.timestamp.isoformat(),
                "text": cleaned_text,
            })

        # 2. Inferenza suddivisa in batch.
        results = []

        for start in range(0, len(texts_to_predict), self.batch_size):
            end = start + self.batch_size

            batch_texts = texts_to_predict[start:end]
            batch_metadata = message_metadata[start:end]

            batch_probabilities = self._predict_batch(batch_texts)

            for metadata, probability in zip(
                batch_metadata,
                batch_probabilities,
            ):
                classification = self._classify_probabilities(
                    probability
                )

                results.append({
                    **metadata,
                    **classification,
                })

        # 3. Riepilogo globale.
        global_summary = self._build_summary(
            participant_name=None,
            total_messages=len(messages),
            results=results,
            skipped=skipped,
        )

        # 4. Riepiloghi individuali senza nuove inferenze.
        participant_summaries = {}

        for participant in participants:

            participant_results = [
                result
                for result in results
                if result["sender"] == participant
            ]

            participant_skipped = [
                item
                for item in skipped
                if item["sender"] == participant
            ]

            participant_total = sum(
                1
                for message in messages
                if not message.is_system
                and message.sender == participant
            )

            participant_summaries[participant] = (
                self._build_summary(
                    participant_name=participant,
                    total_messages=participant_total,
                    results=participant_results,
                    skipped=participant_skipped,
                )
            )

        return {
            "global": global_summary,
            "participants": participant_summaries,
        }


    def analyze(self, messages, person_name=None):
        all_results = self.analyze_all(messages)

        if person_name is None:
            return all_results["global"]

        return all_results["participants"].get(
            person_name,
            self._build_summary(
                participant_name=person_name,
                total_messages=0,
                results=[],
                skipped=[],
            ),
        )

    def analyze_participants(self, messages):
        return self.analyze_all(messages)["participants"]



def sentiment_analysis(
    file_path=None,
    messages=None,
    model_path=DEFAULT_MODEL_PATH,
):
    if messages is not None and file_path is not None:
        raise ValueError(
            "Fornire file_path oppure messages, non entrambi."
        )

    if messages is None:
        if file_path is None:
            raise ValueError(
                "Specificare file_path oppure messages."
            )

        from chat_parser import parse_chat
        messages = parse_chat(file_path)

    analyzer = SentimentAnalyzer(
        model_path=model_path
    )

    results = analyzer.analyze_all(messages)

    return {
        "model": "CardiffNLP",
        "model_path": model_path,
        "global": results["global"],
        "participants": results["participants"],
    }

