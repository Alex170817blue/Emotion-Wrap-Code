
import os
import time
import json
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

# ============================================================
# CONFIGURAZIONE
# ============================================================

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

DEVICE = torch.device("cpu")
BATCH_SIZE = 8
MAX_LENGTH = 160

MODELS = {
    "CardiffNLP": "models/cardiffnlp",
    "Neuraly": "models/neuraly",
}

LABELS = ["negative", "neutral", "positive"]

OUTPUT_DIR = "output/benchmark_chat_v3"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# DATASET: 40 POSITIVI, 40 NEGATIVI, 40 NEUTRI
# Formato: messaggio, categoria, contesto
# Il contesto è facoltativo.
# ============================================================

positive = [
    ("Mi fa davvero piacere sentirti", "affetto", ""),
    ("Sono proprio felice per te!", "gioia", ""),
    ("Grazie, sei stato gentilissimo", "gratitudine", ""),
    ("Non vedo l'ora di rivederti", "relazioni", ""),
    ("Che bella notizia, complimenti!", "gioia", ""),
    ("Mi hai migliorato la giornata", "affetto", ""),
    ("Sei una persona speciale", "relazioni", ""),
    ("Sono fiero di quello che hai fatto", "supporto", ""),
    ("È andata molto meglio del previsto", "soddisfazione", ""),
    ("Finalmente una cosa bella!", "gioia", ""),
    ("Ahahah sei un fenomeno 😂", "ironia_positiva", ""),
    ("Certo che sei proprio un genio 😂", "ironia_positiva", "Hai risolto il problema in un attimo"),
    ("Che tempismo perfetto, grazie!", "ironia_positiva", "Sei arrivato proprio quando serviva"),
    ("Bellissimo, mi hai salvato la serata", "ironia_positiva", ""),
    ("Non potevo chiedere di meglio", "soddisfazione", ""),
    ("È stato davvero bello passare del tempo insieme", "relazioni", ""),
    ("Ti voglio un mondo di bene ❤️", "affetto", ""),
    ("Mi sento fortunato ad averti nella mia vita", "affetto", ""),
    ("Hai fatto un lavoro fantastico", "apprezzamento", ""),
    ("Sono contentissimo che sia riuscito", "soddisfazione", ""),
    ("Dai che ce la facciamo, io ci credo!", "supporto", ""),
    ("Vedrai che andrà tutto bene", "supporto", ""),
    ("Sono qui se hai bisogno, davvero", "supporto", ""),
    ("Hai tutte le capacità per riuscirci", "supporto", ""),
    ("Che bello, allora ci vediamo domani!", "piani", ""),
    ("Perfetto, per me va benissimo", "accordo", ""),
    ("Ottima idea, organizziamoci!", "piani", ""),
    ("Mi piace molto come l'hai pensata", "apprezzamento", ""),
    ("Grazie per aver pensato a me", "gratitudine", ""),
    ("Mi hai fatto ridere tantissimo", "gioia", ""),
    ("Questa sì che è una bella sorpresa ❤️", "gioia", ""),
    ("Sono davvero soddisfatto del risultato", "soddisfazione", ""),
    ("Che giornata stupenda!", "gioia", ""),
    ("Mi sento molto meglio adesso", "benessere", ""),
    ("È stato un piacere aiutarti", "disponibilità", ""),
    ("Hai ragione, è un'idea fantastica", "accordo", ""),
    ("Non smetti mai di sorprendermi in positivo", "apprezzamento", ""),
    ("Grazie di cuore per tutto", "gratitudine", ""),
    ("Mi rende felice sapere che stai bene", "affetto", ""),
    ("Top, sono davvero contento!", "gioia", ""),
]

negative = [
    ("Oggi è stata una giornata pessima", "frustrazione", ""),
    ("Sono davvero arrabbiato per questa cosa", "rabbia", ""),
    ("Mi dispiace, ci sono rimasto male", "delusione", ""),
    ("Non ne posso più di questa situazione", "frustrazione", ""),
    ("Che nervoso, non funziona mai niente", "rabbia", ""),
    ("Mi sento completamente ignorato", "relazioni", ""),
    ("È stata una delusione enorme", "delusione", ""),
    ("Non riesco a smettere di preoccuparmi", "ansia", ""),
    ("Ho paura che vada tutto storto", "ansia", ""),
    ("Mi sento proprio giù oggi", "tristezza", ""),
    ("Che bello, un altro problema da risolvere...", "sarcasmo", ""),
    ("Fantastico, proprio quello che ci mancava 🙄", "sarcasmo", ""),
    ("Certo, perché non poteva andare peggio...", "sarcasmo", ""),
    ("Bellissima giornata, se ti piace soffrire", "sarcasmo", ""),
    ("Non mi sembra per niente giusto", "delusione", ""),
    ("Mi dà fastidio quando fai così", "relazioni", ""),
    ("Sono stanco di dover ripetere sempre le stesse cose", "frustrazione", ""),
    ("Non mi ascolti mai", "relazioni", ""),
    ("Mi hai ferito con quello che hai detto", "relazioni", ""),
    ("Vorrei solo che questa situazione finisse", "tristezza", ""),
    ("Non è andata come speravo", "delusione", ""),
    ("Mi sento un fallimento", "tristezza", ""),
    ("È tutto troppo complicato, non ce la faccio", "stress", ""),
    ("Sono deluso dal risultato", "delusione", ""),
    ("Che rabbia perdere così tanto tempo", "rabbia", ""),
    ("Non riesco proprio a perdonarti", "relazioni", ""),
    ("Mi sembra che vada tutto contro di me", "tristezza", ""),
    ("Questa cosa mi mette molta ansia", "ansia", ""),
    ("Sono preoccupato per quello che succederà", "ansia", ""),
    ("Mi ha dato davvero fastidio il tuo comportamento", "rabbia", ""),
    ("Non è cambiato assolutamente nulla", "delusione", ""),
    ("Mi sento solo anche quando sono in compagnia", "tristezza", ""),
    ("È frustrante impegnarsi e non ottenere niente", "frustrazione", ""),
    ("Ho passato una notte terribile", "tristezza", ""),
    ("Non sopporto più questi continui ritardi", "rabbia", ""),
    ("Mi dispiace, ma questa volta sono deluso", "delusione", ""),
    ("Mi viene voglia di mollare tutto", "stress", ""),
    ("Sono veramente esausto", "stress", ""),
    ("Che situazione assurda, sono senza parole", "frustrazione", ""),
    ("Non sono per niente contento di come è andata", "delusione", ""),
]

neutral = [
    ("A che ora ci vediamo domani?", "organizzazione", ""),
    ("Il treno parte alle 18:40", "informazione", ""),
    ("Ti mando il documento appena arrivo", "organizzazione", ""),
    ("Oggi lavoro da casa", "quotidianita", ""),
    ("Hai già visto il messaggio di Luca?", "domanda", ""),
    ("La riunione è stata spostata a venerdì", "informazione", ""),
    ("Ho comprato il pane tornando a casa", "quotidianita", ""),
    ("Il pacco dovrebbe arrivare domani", "informazione", ""),
    ("Ci sono tre allegati nella mail", "informazione", ""),
    ("Passo in farmacia dopo il lavoro", "organizzazione", ""),
    ("Domani dovrebbe piovere", "informazione", ""),
    ("Il film dura circa due ore", "informazione", ""),
    ("La strada è chiusa per lavori", "informazione", ""),
    ("Ho lasciato le chiavi sul tavolo", "quotidianita", ""),
    ("A che ora inizia la partita?", "domanda", ""),
    ("Il negozio chiude alle sette", "informazione", ""),
    ("Ti giro il link appena lo trovo", "organizzazione", ""),
    ("Oggi ho una visita alle quattro", "organizzazione", ""),
    ("Il file si chiama riepilogo_finale", "informazione", ""),
    ("La cena è prevista per le otto", "organizzazione", ""),
    ("Ho preso l'autobus delle nove", "quotidianita", ""),
    ("Il tuo numero è ancora lo stesso?", "domanda", ""),
    ("La password è stata aggiornata", "informazione", ""),
    ("Ci sentiamo dopo la riunione", "organizzazione", ""),
    ("Ho controllato il calendario", "quotidianita", ""),
    ("Il negozio si trova vicino alla stazione", "informazione", ""),
    ("La temperatura oggi è di venti gradi", "informazione", ""),
    ("Mi confermi l'indirizzo?", "domanda", ""),
    ("Ho caricato le foto nella cartella", "quotidianita", ""),
    ("La prenotazione è a nome Rossi", "informazione", ""),
    ("Devo passare a prendere un pacco", "organizzazione", ""),
    ("Il messaggio è arrivato alle 14:32", "informazione", ""),
    ("La prossima settimana sarò fuori città", "informazione", ""),
    ("Hai il numero del ristorante?", "domanda", ""),
    ("Il computer è rimasto acceso", "quotidianita", ""),
    ("La riunione dura mezz'ora", "informazione", ""),
    ("Ti scrivo quando sono arrivato", "organizzazione", ""),
    ("Il documento contiene cinque pagine", "informazione", ""),
    ("Il supermercato è aperto anche domenica", "informazione", ""),
    ("Per domani è previsto un incontro alle dieci", "organizzazione", ""),
]

# ============================================================
# CASI AMBIGUI: ESCLUSI DALLE METRICHE PRINCIPALI
# ============================================================

ambiguous = [
    ("Ok", "risposta_breve", "Ti va bene il programma?"),
    ("Va bene", "risposta_breve", "Possiamo parlarne domani?"),
    ("Certo...", "risposta_breve", "Puoi occupartene tu?"),
    ("Come vuoi", "risposta_breve", "Preferisci andare al cinema o restare a casa?"),
    ("Fantastico 🙄", "sarcasmo", "Hanno cancellato di nuovo il treno"),
    ("Che bello", "sarcasmo", "Ho appena perso il portafoglio"),
    ("Grazie tante", "sarcasmo", "Hai dimenticato ancora una volta"),
    ("Non male", "ambiguita", "Com'è andata la giornata?"),
    ("Interessante", "ambiguita", "Ti ho raccontato la mia nuova idea"),
    ("Ah, perfetto", "ambiguita", "La consegna è stata rimandata"),
    ("👍", "emoji", "Ci vediamo alle otto?"),
    ("😘", "emoji", "Buonanotte"),
]

# ============================================================
# PREPARAZIONE DATASET
# ============================================================

records = []

for label, examples in [
    ("positive", positive),
    ("negative", negative),
    ("neutral", neutral),
]:
    for message, category, context in examples:
        records.append({
            "message": message,
            "context": context,
            "expected": label,
            "category": category,
            "ambiguous": False,
        })

ambiguous_records = [
    {
        "message": message,
        "context": context,
        "expected": "",
        "category": category,
        "ambiguous": True,
    }
    for message, category, context in ambiguous
]

dataset = pd.DataFrame(records)
ambiguous_df = pd.DataFrame(ambiguous_records)

assert len(positive) == 40
assert len(negative) == 40
assert len(neutral) == 40
assert len(dataset) == 120

print("\nDistribuzione dataset:")
print(dataset["expected"].value_counts())
print(f"Casi ambigui separati: {len(ambiguous_df)}")

# ============================================================
# CARICAMENTO MODELLO
# ============================================================

def normalize_label(label):
    label = str(label).lower().strip()

    aliases = {
        "label_0": "negative",
        "label_1": "neutral",
        "label_2": "positive",
        "neg": "negative",
        "neu": "neutral",
        "pos": "positive",
    }

    return aliases.get(label, label)


def load_model(model_name, model_path):
    print(f"\nCaricamento {model_name} da {model_path}...")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True,
    )

    model.to(DEVICE)
    model.eval()

    raw_mapping = model.config.id2label
    mapping = {
        int(index): normalize_label(label)
        for index, label in raw_mapping.items()
    }

    # Fallback per configurazioni che usano LABEL_0, LABEL_1...
    if set(mapping.values()) != set(LABELS):
        if len(mapping) == 3:
            mapping = {
                0: "negative",
                1: "neutral",
                2: "positive",
            }
        else:
            raise ValueError(
                f"Mapping delle classi non riconosciuto: {raw_mapping}"
            )

    print("Mapping classi:", mapping)

    return tokenizer, model, mapping


# ============================================================
# FORMATO INPUT
# ============================================================

def format_input(message, context, use_context):
    if use_context and context:
        return (
            f"Contesto della conversazione: {context}\n"
            f"Messaggio da classificare: {message}"
        )

    return message


# ============================================================
# INFERENZA A BATCH
# ============================================================

def predict_batch(texts, tokenizer, model, mapping):
    predictions = []
    probabilities = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]

        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        encoded = {
            key: value.to(DEVICE)
            for key, value in encoded.items()
        }

        with torch.no_grad():
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1)

        for row in probs:
            class_probs = {
                mapping[index]: float(row[index].item())
                for index in mapping
            }

            predicted = max(
                class_probs,
                key=class_probs.get,
            )

            predictions.append(predicted)
            probabilities.append(class_probs)

    return predictions, probabilities


# ============================================================
# VALUTAZIONE
# ============================================================

all_predictions = []
summary = []

for model_name, model_path in MODELS.items():

    tokenizer, model, mapping = load_model(
        model_name,
        model_path,
    )

    for use_context in [False, True]:

        mode = (
            "context_plus_message"
            if use_context
            else "message_only"
        )

        print("\n" + "=" * 65)
        print(f"{model_name} | {mode}")
        print("=" * 65)

        texts = [
            format_input(
                row["message"],
                row["context"],
                use_context,
            )
            for _, row in dataset.iterrows()
        ]

        start_time = time.perf_counter()

        predictions, probabilities = predict_batch(
            texts,
            tokenizer,
            model,
            mapping,
        )

        elapsed = time.perf_counter() - start_time

        y_true = dataset["expected"].tolist()
        y_pred = predictions

        accuracy = accuracy_score(y_true, y_pred)

        precision, recall, macro_f1, _ = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        )

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=LABELS,
        )

        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"Macro F1:  {macro_f1:.4f}")
        print(f"Tempo medio: {elapsed / len(dataset) * 1000:.2f} ms")

        print("\nClassification report:")
        print(
            classification_report(
                y_true,
                y_pred,
                labels=LABELS,
                zero_division=0,
            )
        )

        print("Confusion matrix:")
        print("Righe = classe reale, colonne = classe prevista")
        print(matrix)

        summary.append({
            "model": model_name,
            "mode": mode,
            "accuracy": accuracy,
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": macro_f1,
            "average_time_ms": elapsed / len(dataset) * 1000,
        })

        for index, row in dataset.iterrows():
            result = row.to_dict()
            result.update({
                "model": model_name,
                "mode": mode,
                "predicted": predictions[index],
                "correct": predictions[index] == row["expected"],
                "probabilities": json.dumps(
                    probabilities[index],
                    ensure_ascii=False,
                ),
            })
            all_predictions.append(result)

    # ========================================================
    # CASI AMBIGUI: SOLO ANALISI, NON METRICHE
    # ========================================================

    for use_context in [False, True]:

        mode = (
            "context_plus_message"
            if use_context
            else "message_only"
        )

        texts = [
            format_input(
                row["message"],
                row["context"],
                use_context,
            )
            for _, row in ambiguous_df.iterrows()
        ]

        predictions, probabilities = predict_batch(
            texts,
            tokenizer,
            model,
            mapping,
        )

        for index, row in ambiguous_df.iterrows():
            result = row.to_dict()
            result.update({
                "model": model_name,
                "mode": mode,
                "predicted": predictions[index],
                "probabilities": json.dumps(
                    probabilities[index],
                    ensure_ascii=False,
                ),
            })
            all_predictions.append(result)

    del model
    del tokenizer

# ============================================================
# SALVATAGGIO RISULTATI
# ============================================================

summary_df = pd.DataFrame(summary)
predictions_df = pd.DataFrame(all_predictions)

summary_path = os.path.join(
    OUTPUT_DIR,
    "benchmark_v3_summary.csv",
)

predictions_path = os.path.join(
    OUTPUT_DIR,
    "benchmark_v3_predictions.csv",
)

ambiguous_path = os.path.join(
    OUTPUT_DIR,
    "benchmark_v3_ambiguous.csv",
)

summary_df.to_csv(summary_path, index=False)
predictions_df.to_csv(predictions_path, index=False)

predictions_df[
    predictions_df["ambiguous"] == True
].to_csv(ambiguous_path, index=False)

print("\n" + "=" * 65)
print("RIEPILOGO FINALE")
print("=" * 65)

print(
    summary_df.sort_values(
        ["mode", "macro_f1"],
        ascending=[True, False],
    ).to_string(index=False)
)

print("\nFile generati:")
print(summary_path)
print(predictions_path)
print(ambiguous_path)

print("\nBenchmark v3 completato.")
