"""Métriques de classification et de vérification des citations."""

from collections.abc import Sequence

from src.generation.output_schema import Prediction, Verdict
from src.pipeline.citation_verifier import CitationVerificationReport


LABELS: tuple[Verdict, ...] = ("true", "false", "mixture", "unproven")


def compute_metrics(
    y_true: Sequence[str],
    predictions: Sequence[Prediction],
    verifications: Sequence[CitationVerificationReport | None] | None = None,
) -> dict[str, float | None]:
    """Calcule Accuracy, Macro-F1, taux de support des citations et abstention.

    Les abstentions comptent comme des erreurs en classification. Le taux de
    support porte uniquement sur les citations effectivement vérifiées.
    """
    if len(y_true) != len(predictions):
        raise ValueError("y_true and predictions must have the same length")
    if not y_true:
        raise ValueError("Cannot evaluate an empty dataset")
    if any(label not in LABELS for label in y_true):
        raise ValueError(f"Invalid labels in y_true; expected one of {LABELS}")

    if verifications is None:
        verifications = [None] * len(predictions)
    if len(verifications) != len(predictions):
        raise ValueError("verifications and predictions must have the same length")

    predicted_labels = [None if prediction.abstain else prediction.verdict for prediction in predictions]
    accuracy = sum(
        predicted == actual for actual, predicted in zip(y_true, predicted_labels)
    ) / len(y_true)

    class_f1 = []
    for label in LABELS:
        true_positive = sum(
            actual == label and predicted == label
            for actual, predicted in zip(y_true, predicted_labels)
        )
        false_positive = sum(
            actual != label and predicted == label
            for actual, predicted in zip(y_true, predicted_labels)
        )
        false_negative = sum(
            actual == label and predicted != label
            for actual, predicted in zip(y_true, predicted_labels)
        )
        denominator = 2 * true_positive + false_positive + false_negative
        class_f1.append(2 * true_positive / denominator if denominator else 0.0)

    checked_citations = [
        citation
        for verification in verifications
        if verification is not None and verification.refs_valid and verification.result is not None
        for citation in verification.result.citations
    ]
    citation_support_rate = (
        sum(citation.supported for citation in checked_citations) / len(checked_citations)
        if checked_citations
        else None
    )

    return {
        "accuracy": accuracy,
        "macro_f1": sum(class_f1) / len(LABELS),
        "citation_support_rate": citation_support_rate,
        "abstention_rate": sum(prediction.abstain for prediction in predictions) / len(predictions),
    }
