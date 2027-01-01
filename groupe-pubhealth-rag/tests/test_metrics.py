import pytest

from src.evaluation.metrics import compute_metrics
from src.generation.output_schema import Prediction, VerificationResult
from src.pipeline.citation_verifier import CitationVerificationReport


def prediction(verdict, *, abstain=False):
    return Prediction(
        verdict=verdict,
        confidence=0.8,
        refs=[],
        explanation="Short explanation.",
        abstain=abstain,
    )


def report(supported):
    return CitationVerificationReport(
        refs_valid=True,
        invalid_refs=[],
        result=VerificationResult(
            citations=[{
                "chunk_id": f"chunk_{supported}",
                "supported": supported,
                "reason": "Checked against the source passage.",
            }],
            verdict_consistent=supported,
            reason="Checked.",
        ),
    )


def test_metrics_treat_abstention_as_incorrect_and_average_four_classes():
    metrics = compute_metrics(
        ["true", "false", "mixture", "unproven"],
        [
            prediction("true"),
            prediction("false"),
            prediction("true"),
            prediction("mixture", abstain=True),
        ],
        [report(True), report(False), None, None],
    )

    assert metrics["accuracy"] == 0.5
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 1) / 4)
    assert metrics["citation_support_rate"] == 0.5
    assert metrics["abstention_rate"] == 0.25


def test_metrics_report_no_checked_citations_as_none():
    metrics = compute_metrics(["true"], [prediction("true")])

    assert metrics["citation_support_rate"] is None


def test_metrics_reject_mismatched_lengths_and_invalid_labels():
    with pytest.raises(ValueError, match="same length"):
        compute_metrics(["true"], [prediction("true"), prediction("false")])
    with pytest.raises(ValueError, match="Invalid labels"):
        compute_metrics(["other"], [prediction("true")])
