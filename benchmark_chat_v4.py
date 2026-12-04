
import os
import json
import time
import csv
from pathlib import Path

import torch
import pandas as pd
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

MODELS = {
    "CardiffNLP": "models/cardiffnlp",
    "Neuraly": "models/neuraly",
}

OUTPUT_DIR = Path("output/benchmark_chat_v4")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["negative", "neutral", "positive"]
AMBIGUOUS_THRESHOLD = 0.60
MAX_LENGTH = 256
BATCH_SIZE = 8

# ============================================================
# DATASET
# Formato: categoria, etichetta, cronologia, messaggio finale
# ============================================================

DATA = []

def add(category, expected, history, final):
    DATA.append({
        "category": category,
        "expected": expected,
        "history": history,
        "message": final,
    })


# ------------------------------------------------------------
# 1. SARCASMO E IRONIA - 20 conversazioni
# ------------------------------------------------------------

sarcasm = [
    ("negative", ["Ho perso il treno.", "E ora arriverò in ritardo."], "Che giornata meravigliosa."),
    ("negative", ["Hai dimenticato il mio compleanno.", "È la seconda volta."], "Grazie tante."),
    ("negative", ["Il computer si è bloccato di nuovo.", "Ho perso tutto il lavoro."], "Fantastico proprio."),
    ("negative", ["Hai annullato il programma all'ultimo.", "Ci tenevo davvero."], "Che sorpresa incredibile."),
    ("negative", ["Mi hai lasciato tutto il lavoro.", "Non è la prima volta."], "Sei proprio gentilissimo."),
    ("negative", ["La macchina non parte.", "Sono già in ritardo."], "Perfetto, ci mancava solo questa."),
    ("negative", ["Hai rotto di nuovo il bicchiere.", "Era quello nuovo."], "Ottimo lavoro."),
    ("negative", ["Piove e non abbiamo l'ombrello.", "Siamo completamente fradici."], "Adoro questa giornata."),
    ("negative", ["Hai cambiato idea all'ultimo.", "Avevo organizzato tutto."], "Bellissima organizzazione."),
    ("negative", ["Mi hai interrotto per la quinta volta.", "Non riesco a finire una frase."], "Che conversazione piacevole."),

    ("positive", ["Ho superato l'esame.", "Non ci speravo più."], "Che disastro, sono troppo felice."),
    ("positive", ["Mi hanno appena assunto.", "Finalmente è arrivata la risposta."], "Che tragedia meravigliosa."),
    ("positive", ["Abbiamo vinto la partita.", "Non ci credevo."], "Proprio una pessima giornata."),
    ("positive", ["Mi hai fatto una sorpresa bellissima.", "Non me l'aspettavo."], "Che cosa terribile."),
    ("positive", ["Finalmente ci vediamo domani.", "Mi sei mancato."], "Non vedo proprio l'ora, che noia."),

    ("neutral", ["Hai visto il nuovo programma?", "Non ancora."], "Ah, che spettacolo."),
    ("neutral", ["Domani cambiano l'orario.", "Va bene."], "Una notizia davvero epocale."),
    ("neutral", ["Il negozio oggi chiude prima.", "Capito."], "Che evento straordinario."),
    ("neutral", ["Hanno cambiato il nome del gruppo.", "L'ho notato."], "Una decisione storica."),
    ("neutral", ["Il treno parte alle nove.", "Perfetto."], "Che emozione incredibile."),
]

for expected, history, final in sarcasm:
    add("sarcasmo", expected, history, final)


# ------------------------------------------------------------
# 2. AFFETTO E SUPPORTO - 20 conversazioni
# ------------------------------------------------------------

affection = [
    (["Oggi è stata una giornata pesante.", "Mi dispiace, vuoi parlarne?"], "Grazie, mi fa bene sapere che ci sei."),
    (["Ho paura di non riuscire nell'esame.", "Hai studiato tanto."], "Credo in te, ce la farai."),
    (["Mi sento un po' solo ultimamente.", "Possiamo vederci quando vuoi."], "Ti voglio davvero bene."),
    (["Ho ricevuto una bella notizia.", "Raccontami tutto!"], "Sono felicissimo per te!"),
    (["Non sto passando un bel periodo.", "Non devi affrontarlo da solo."], "Grazie per esserci sempre."),
    (["Domani ho un colloquio importante.", "Andrà bene."], "Il tuo supporto significa tanto per me."),
    (["Mi sei mancato.", "Anche tu tantissimo."], "Non vedo l'ora di abbracciarti."),
    (["Ho finito finalmente quel progetto.", "Sapevo che ce l'avresti fatta."], "Sono davvero orgoglioso di me."),
    (["Oggi non mi sento molto bene.", "Vuoi che venga da te?"], "Sei una persona speciale."),
    (["Mi hanno fatto un complimento al lavoro.", "Te lo meriti."], "Mi hai migliorato la giornata."),
    (["Non so come ringraziarti.", "Non devi ringraziarmi."], "Ti sono davvero grato."),
    (["Ho avuto una giornata bellissima.", "Sono contento per te."], "Vorrei condividere questi momenti sempre con te."),
    (["Mi manca la nostra amicizia.", "Anche a me."], "Sei importante per me."),
    (["Sono riuscito a superare un momento difficile.", "Sei stato forte."], "Grazie per non avermi lasciato solo."),
    (["Ho preparato una cosa per te.", "Davvero? Che bello!"], "Spero ti piaccia, l'ho fatto con affetto."),
    (["Mi sento insicuro per domani.", "Sono qui se hai bisogno."], "Sapere che posso contare su di te mi rassicura."),
    (["Oggi ho fatto un piccolo progresso.", "È già un ottimo risultato."], "Sono contento di come sto migliorando."),
    (["Non pensavo che ti ricordassi.", "Certo che mi ricordo."], "Questo gesto mi ha fatto tanto piacere."),
    (["Grazie per avermi ascoltato.", "Quando vuoi."], "Mi sento molto fortunato ad averti."),
    (["Abbiamo passato una bella serata.", "Anche per me."], "È stato davvero bello stare insieme."),
]

for history, final in affection:
    add("affetto_supporto", "positive", history, final)


# ------------------------------------------------------------
# 3. CONFLITTI E TENSIONI - 20 conversazioni
# ------------------------------------------------------------

conflicts = [
    (["Ti avevo chiesto di avvisarmi.", "Mi sono dimenticato."], "Non posso sempre doverti rincorrere."),
    (["Non hai rispettato l'accordo.", "Avevo un imprevisto."], "Non è una giustificazione."),
    (["Mi hai parlato male davanti agli altri.", "Non volevo offenderti."], "Mi hai mancato di rispetto."),
    (["È la terza volta che succede.", "Cercherò di fare meglio."], "Non ti credo più."),
    (["Non mi ascolti mai.", "Sto cercando di capire."], "Non ne posso più."),
    (["Hai preso una decisione senza chiedermi.", "Pensavo fosse meglio così."], "Mi hai escluso completamente."),
    (["Mi hai lasciato aspettare un'ora.", "Scusa per il ritardo."], "Non hai rispetto del mio tempo."),
    (["Non hai mantenuto la promessa.", "Hai ragione."], "Sono davvero deluso."),
    (["Continui a interrompermi.", "Non me ne accorgo."], "È frustrante parlare con te."),
    (["Hai raccontato una cosa privata.", "Non pensavo fosse un problema."], "Non mi fido più di te."),
    (["Hai cambiato il programma senza avvisarmi.", "Mi sembrava una cosa da poco."], "Per me non lo era affatto."),
    (["Non hai fatto la tua parte.", "Non ho avuto tempo."], "Mi hai lasciato tutto il peso addosso."),
    (["Hai alzato la voce.", "Ero nervoso."], "Non accetto che tu mi tratti così."),
    (["Mi hai accusato senza sapere i fatti.", "Forse ho esagerato."], "Questa cosa mi ha fatto arrabbiare."),
    (["Non hai risposto per giorni.", "Avevo molto da fare."], "Mi sono sentito ignorato."),
    (["Hai fatto una battuta su di me.", "Era solo uno scherzo."], "Non l'ho trovata divertente."),
    (["Non hai considerato la mia opinione.", "Non era mia intenzione."], "Mi sento completamente ignorato."),
    (["Hai continuato nonostante ti avessi detto di fermarti.", "Non pensavo fosse serio."], "Sono stanco di ripeterlo."),
    (["Mi hai mentito.", "Avevo paura della tua reazione."], "Hai distrutto la mia fiducia."),
    (["Non possiamo continuare così.", "Cosa vuoi dire?"], "Questa situazione mi fa stare male."),
]

for history, final in conflicts:
    add("conflitto", "negative", history, final)


# ------------------------------------------------------------
# 4. RISPOSTE BREVI E AMBIGUE - 20 conversazioni
# ------------------------------------------------------------

short_replies = [
    (["Ti va bene il programma?", "Possiamo anche cambiarlo."], "Ok"),
    (["Preferisci uscire o restare a casa?", "Per me vanno bene entrambe."], "Come vuoi."),
    (["Puoi occupartene tu?", "Non è urgente."], "Certo..."),
    (["Ti va di parlarne adesso?", "Altrimenti possiamo aspettare."], "Va bene."),
    (["Hai visto il messaggio?", "Non importa se non hai tempo."], "Sì."),
    (["Vieni alla cena?", "Fammi sapere quando puoi."], "Forse."),
    (["Ti è piaciuta la sorpresa?", "Spero di sì."], "Abbastanza."),
    (["Sei d'accordo con la proposta?", "Possiamo discuterne."], "Non saprei."),
    (["Vuoi che ti accompagni?", "Posso venire senza problemi."], "Se vuoi."),
    (["Hai finito il lavoro?", "Non c'è fretta."], "Quasi."),
    (["Ti va bene domani?", "Altrimenti troviamo un altro giorno."], "Vediamo."),
    (["Hai capito cosa intendevo?", "Posso spiegarmi meglio."], "Credo."),
    (["Vuoi aggiungere qualcosa?", "Dimmi pure."], "Niente."),
    (["Ti è piaciuta la serata?", "A me è sembrata tranquilla."], "Normale."),
    (["Preferisci il primo o il secondo?", "Scegli pure."], "Indifferente."),
    (["Sei arrabbiato con me?", "Puoi dirmelo tranquillamente."], "No."),
    (["Possiamo sentirci più tardi?", "Quando ti è comodo."], "Ok..."),
    (["Ti serve una mano?", "Sono disponibile."], "Tranquillo."),
    (["Vuoi continuare la discussione?", "Possiamo anche fermarci."], "Fai tu."),
    (["Ti va bene questa soluzione?", "Possiamo modificarla."], "Direi."),
]

for history, final in short_replies:
    add("risposta_breve_ambigua", "ambiguous", history, final)


# ------------------------------------------------------------
# 5. EMOZIONI CONTRASTANTI - 20 conversazioni
# ------------------------------------------------------------

mixed = [
    ("positive", ["Ho lasciato il vecchio lavoro.", "Eri molto legato ai colleghi."], "Mi dispiace lasciarli, ma sono felice di iniziare qualcosa di nuovo."),
    ("positive", ["Il trasferimento è confermato.", "Cambierà un po' tutto."], "Ho paura, ma sono anche molto emozionato."),
    ("positive", ["La relazione è finita.", "Dev'essere difficile."], "Mi manca, però sento di aver fatto la scelta giusta."),
    ("positive", ["Hai ricevuto una proposta lontano da casa.", "Dovrai trasferirti."], "Mi mancheranno tutti, ma è una grande opportunità."),
    ("positive", ["Hai concluso un progetto impegnativo.", "È stato faticoso."], "Sono esausto, ma molto soddisfatto."),
    ("positive", ["Domani sarà l'ultimo giorno.", "Ti mancherà questo posto."], "Mi dispiace andare via, ma sono pronto per il cambiamento."),
    ("positive", ["Non è andata come speravi.", "Già."], "Sono deluso, ma almeno ho imparato qualcosa."),
    ("negative", ["Hai ottenuto quello che volevi.", "Non sembri felice."], "Sì, ma ho perso una persona importante lungo il percorso."),
    ("negative", ["La festa è stata bella.", "Però?"], "Mi sono divertito, ma mi è mancato tantissimo qualcuno."),
    ("negative", ["Hai superato l'esame.", "È una bella notizia."], "Sono contento, ma sono ancora preoccupato per il futuro."),
    ("negative", ["Finalmente è arrivata la promozione.", "Non sei soddisfatto?"], "Sono felice, ma il prezzo che ho pagato è stato troppo alto."),
    ("negative", ["Hai rivisto il tuo vecchio amico.", "Com'è andata?"], "È stato bello, ma mi ha ricordato quanto ci siamo allontanati."),
    ("negative", ["Il viaggio è stato fantastico.", "Eppure sembri triste."], "Vorrei essere ancora lì, tornare alla routine mi pesa."),
    ("negative", ["Hai raggiunto il tuo obiettivo.", "Dovresti festeggiare."], "Non riesco a godermelo, penso solo a quello che è andato storto."),
    ("neutral", ["Hai cambiato città.", "Come ti trovi?"], "È diverso, devo ancora abituarmi."),
    ("neutral", ["Hai iniziato un nuovo corso.", "Ti piace?"], "Per ora è interessante, vedremo come continua."),
    ("neutral", ["Hai ricevuto una risposta.", "Era quella che aspettavi?"], "Non proprio, ma devo valutare le alternative."),
    ("neutral", ["Il progetto è terminato.", "Come ti senti?"], "È stato impegnativo, adesso posso riposare."),
    ("neutral", ["Hai incontrato una persona nuova.", "Che impressione ti ha fatto?"], "Non saprei ancora, abbiamo parlato poco."),
    ("neutral", ["Il programma è cambiato.", "Ti crea problemi?"], "Non particolarmente, mi organizzerò diversamente."),
]

for expected, history, final in mixed:
    add("emozioni_contrastanti", expected, history, final)


# ------------------------------------------------------------
# 6. CONVERSAZIONI QUOTIDIANE NEUTRALI - 20 conversazioni
# ------------------------------------------------------------

daily = [
    (["A che ora parte il treno?", "Alle otto e venti."], "Perfetto, allora arrivo alle otto."),
    (["Hai comprato il pane?", "Sì, è sul tavolo."], "Grazie, dopo lo prendo."),
    (["Domani piove?", "Le previsioni dicono di sì."], "Allora porto l'ombrello."),
    (["A che ora inizia la riunione?", "Alle dieci."], "Va bene, lo segno."),
    (["Hai ricevuto il documento?", "Sì, è arrivato."], "Lo controllo più tardi."),
    (["Dove ci incontriamo?", "Davanti alla stazione."], "Va bene, ci vediamo lì."),
    (["Il negozio è aperto?", "Chiude alle diciannove."], "Allora faccio in tempo."),
    (["Hai visto il nuovo orario?", "Sì, è cambiato."], "Grazie per l'informazione."),
    (["Quando consegnano il pacco?", "Domani mattina."], "Ok, sarò a casa."),
    (["Hai prenotato il tavolo?", "Sì, per le venti."], "Perfetto."),
    (["A che pagina siamo?", "Alla pagina trenta."], "Apro il libro."),
    (["Hai salvato il file?", "Sì, nella cartella condivisa."], "Lo cerco subito."),
    (["Quale autobus dobbiamo prendere?", "Il numero dodici."], "Controllo la fermata."),
    (["Il supermercato è vicino?", "Sono circa cinque minuti a piedi."], "Allora andiamo a piedi."),
    (["Hai mandato la mail?", "Sì, poco fa."], "Va bene, grazie."),
    (["Quando arriva Marco?", "Ha detto verso le nove."], "Lo aspettiamo."),
    (["Qual è il codice della prenotazione?", "Te lo mando tra poco."], "Va bene."),
    (["Hai aggiornato il calendario?", "Sì, ho inserito gli appuntamenti."], "Perfetto, grazie."),
    (["Dove hai messo le chiavi?", "Sul mobile all'ingresso."], "Le prendo prima di uscire."),
    (["Quanto dura il film?", "Circa due ore."], "Allora finiremo verso le undici."),
]

for history, final in daily:
    add("quotidiano_neutrale", "neutral", history, final)


# ============================================================
# VERIFICA DATASET
# ============================================================

assert len(DATA) == 120, f"Dataset incompleto: {len(DATA)} esempi"

category_counts = pd.Series(
    [item["category"] for item in DATA]
).value_counts()

print("\nDistribuzione categorie:")
print(category_counts.to_string())

expected_counts = pd.Series(
    [item["expected"] for item in DATA]
).value_counts()

print("\nDistribuzione etichette:")
print(expected_counts.to_string())

# ============================================================
# COSTRUZIONE DELLE QUATTRO MODALITÀ
# ============================================================

def build_inputs(item):
    history = item["history"]
    message = item["message"]

    def transcript(previous):
        lines = previous + [message]
        return "\n".join(
            f"Messaggio {i + 1}: {text}"
            for i, text in enumerate(lines)
        )

    return {
        "message_only": message,
        "last1_context": transcript(history[-1:]),
        "last2_context": transcript(history[-2:]),
        "full_context": transcript(history),
    }


MODES = [
    "message_only",
    "last1_context",
    "last2_context",
    "full_context",
]

# ============================================================
# NORMALIZZAZIONE LABEL
# ============================================================

def normalize_label(label):
    label = str(label).lower().strip()

    aliases = {
        "label_0": None,
        "label_1": None,
        "label_2": None,
        "neg": "negative",
        "negative": "negative",
        "neu": "neutral",
        "neutral": "neutral",
        "pos": "positive",
        "positive": "positive",
    }

    return aliases.get(label, label)


def get_label_mapping(model):
    mapping = {}

    for index, label in model.config.id2label.items():
        normalized = normalize_label(label)
        if normalized in CLASSES:
            mapping[int(index)] = normalized

    if set(mapping.values()) != set(CLASSES):
        raise ValueError(
            "Le label del modello non corrispondono alle tre classi attese. "
            f"id2label={model.config.id2label}"
        )

    return mapping


# ============================================================
# INFERENZA BATCH
# ============================================================

def predict_batch(model, tokenizer, texts, label_mapping):
    results = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]

        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        encoded = {key: value.to("cpu") for key, value in encoded.items()}

        with torch.no_grad():
            logits = model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1).cpu()

        for row in probabilities:
            probs = {
                label_mapping[index]: float(row[index])
                for index in label_mapping
            }

            predicted = max(probs, key=probs.get)

            results.append({
                "predicted": predicted,
                "probabilities": probs,
                "confidence": max(probs.values()),
            })

    return results


# ============================================================
# METRICHE
# ============================================================

def calculate_metrics(df, model_name, mode):
    clear = df[df["expected"] != "ambiguous"].copy()
    ambiguous = df[df["expected"] == "ambiguous"].copy()

    y_true = clear["expected"].tolist()
    y_pred = clear["predicted"].tolist()

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASSES,
        zero_division=0,
    )

    # Astensione basata su una soglia di confidenza fissa.
    clear["abstain"] = clear["confidence"] < AMBIGUOUS_THRESHOLD
    ambiguous["abstain"] = (
        ambiguous["confidence"] < AMBIGUOUS_THRESHOLD
    )

    clear_abstention = float(clear["abstain"].mean())
    ambiguous_abstention = float(ambiguous["abstain"].mean())

    accepted = clear[~clear["abstain"]]

    selective_accuracy = (
        accuracy_score(accepted["expected"], accepted["predicted"])
        if len(accepted) > 0 else None
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=CLASSES,
        zero_division=0,
        output_dict=True,
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASSES,
    )

    return {
        "model": model_name,
        "mode": mode,
        "clear_examples": len(clear),
        "ambiguous_examples": len(ambiguous),
        "accuracy": accuracy,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "negative_f1": float(report["negative"]["f1-score"]),
        "neutral_f1": float(report["neutral"]["f1-score"]),
        "positive_f1": float(report["positive"]["f1-score"]),
        "clear_abstention_rate": clear_abstention,
        "ambiguous_abstention_rate": ambiguous_abstention,
        "selective_accuracy": selective_accuracy,
        "confusion_matrix": json.dumps(matrix.tolist()),
    }


# ============================================================
# ESECUZIONE
# ============================================================

all_predictions = []
all_summaries = []

for model_name, model_path in MODELS.items():

    print("\n" + "=" * 65)
    print(f"CARICAMENTO {model_name}: {model_path}")
    print("=" * 65)

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Modello non trovato: {model_path}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True,
    )

    model.to("cpu")
    model.eval()

    label_mapping = get_label_mapping(model)

    print("Label modello:", label_mapping)

    for mode in MODES:

        print(f"\nModalità: {mode}")

        texts = [
            build_inputs(item)[mode]
            for item in DATA
        ]

        start_time = time.perf_counter()

        predictions = predict_batch(
            model,
            tokenizer,
            texts,
            label_mapping,
        )

        elapsed = time.perf_counter() - start_time
        avg_time_ms = elapsed / len(DATA) * 1000

        mode_rows = []

        for index, item in enumerate(DATA):
            prediction = predictions[index]

            row = {
                "id": index + 1,
                "category": item["category"],
                "history": json.dumps(item["history"], ensure_ascii=False),
                "message": item["message"],
                "expected": item["expected"],
                "model": model_name,
                "mode": mode,
                "predicted": prediction["predicted"],
                "confidence": prediction["confidence"],
                "abstain": (
                    prediction["confidence"] < AMBIGUOUS_THRESHOLD
                ),
                "correct": (
                    prediction["predicted"] == item["expected"]
                    if item["expected"] != "ambiguous"
                    else None
                ),
                "probabilities": json.dumps(
                    prediction["probabilities"],
                    ensure_ascii=False,
                ),
            }

            mode_rows.append(row)
            all_predictions.append(row)

        mode_df = pd.DataFrame(mode_rows)

        summary = calculate_metrics(
            mode_df,
            model_name,
            mode,
        )

        summary["avg_time_ms"] = avg_time_ms

        all_summaries.append(summary)

        print(
            f"Accuracy: {summary['accuracy']:.4f} | "
            f"Macro F1: {summary['macro_f1']:.4f} | "
            f"Tempo medio: {avg_time_ms:.2f} ms"
        )

        print(
            f"Astensione casi ambigui: "
            f"{summary['ambiguous_abstention_rate']:.1%}"
        )

    del model
    del tokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# SALVATAGGIO RISULTATI
# ============================================================

predictions_df = pd.DataFrame(all_predictions)
summary_df = pd.DataFrame(all_summaries)

predictions_path = OUTPUT_DIR / "benchmark_v4_predictions.csv"
summary_path = OUTPUT_DIR / "benchmark_v4_summary.csv"
ambiguous_path = OUTPUT_DIR / "benchmark_v4_ambiguous.csv"

predictions_df.to_csv(
    predictions_path,
    index=False,
    encoding="utf-8-sig",
)

summary_df.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig",
)

ambiguous_df = predictions_df[
    predictions_df["expected"] == "ambiguous"
].copy()

ambiguous_df.to_csv(
    ambiguous_path,
    index=False,
    encoding="utf-8-sig",
)

# ============================================================
# RIEPILOGO
# ============================================================

print("\n" + "=" * 65)
print("BENCHMARK V4 COMPLETATO")
print("=" * 65)

print("\nRISULTATI:")
print(
    summary_df[
        [
            "model",
            "mode",
            "accuracy",
            "macro_f1",
            "avg_time_ms",
            "ambiguous_abstention_rate",
            "clear_abstention_rate",
            "selective_accuracy",
        ]
    ].to_string(index=False)
)

print("\nFile generati:")
print(predictions_path)
print(summary_path)
print(ambiguous_path)

print("\nDataset:", len(DATA), "conversazioni")
print("Modalità:", len(MODES))
print("Modelli:", len(MODELS))
print(
    "Inferenze totali:",
    len(DATA) * len(MODES) * len(MODELS),
)
