
from sentiment_analysis import (
    is_analyzable_text,
    classify_probabilities,
    aggregate_predictions,
)


def test_empty_message_is_not_analyzable():
    assert not is_analyzable_text("")
    assert not is_analyzable_text("   ")


def test_attachment_placeholder_is_not_analyzable():
    assert not is_analyzable_text("<media omitted>")


def test_normal_text_is_analyzable():
    assert is_analyzable_text("Oggi sono felice!")


def test_confident_prediction():
    result = classify_probabilities({
        "negative": 0.05,
        "neutral": 0.10,
        "positive": 0.85,
    })

    assert result["label"] == "positive"
    assert result["abstained"] is False


def test_ambiguous_prediction_abstains():
    result = classify_probabilities({
        "negative": 0.35,
        "neutral": 0.40,
        "positive": 0.25,
    })

    assert result["label"] == "uncertain"
    assert result["abstained"] is True


def test_aggregate_predictions():
    predictions = [
        {
            "label": "positive",
            "probabilities": {
                "positive": 0.90,
                "neutral": 0.05,
                "negative": 0.05,
            },
        },
        {
            "label": "negative",
            "probabilities": {
                "positive": 0.05,
                "neutral": 0.10,
                "negative": 0.85,
            },
        },
    ]

    result = aggregate_predictions(predictions)

    assert result["total_analyzed"] == 2
    assert result["counts"]["positive"] == 1
    assert result["counts"]["negative"] == 1
    assert result["counts"]["neutral"] == 0
