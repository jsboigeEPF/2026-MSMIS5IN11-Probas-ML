import json

import pytest

from src.generation.output_schema import Prediction
from src.pipeline import citation_verifier
from src.retrieval.types import RetrievedChunk


def prediction(refs):
    return Prediction(
        verdict="false",
        confidence=0.8,
        refs=refs,
        explanation="The passage contradicts the claim.",
        abstain=False,
    )


def chunk(chunk_id="chunk_a"):
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc_00001_00",
        text="The study found no association.",
        filename="doc_00001_00.txt",
        url=None,
        title=None,
        score=0.8,
        rank=1,
    )


def verifier_response(*, supported=True, chunk_id="chunk_a"):
    return json.dumps({
        "citations": [{
            "chunk_id": chunk_id,
            "supported": supported,
            "reason": "The passage directly addresses the explanation.",
        }],
        "verdict_consistent": supported,
        "reason": "The verdict follows from the passage.",
    })


def test_invalid_reference_is_reported_without_verifier_call(monkeypatch):
    def unexpected_call(messages):
        pytest.fail("Verifier should not receive an unavailable chunk ID")

    monkeypatch.setattr(citation_verifier, "chat_completion", unexpected_call)

    report = citation_verifier.verify_prediction(
        "A health claim.", prediction(["invented_chunk"]), [chunk()]
    )

    assert not report.refs_valid
    assert report.invalid_refs == ["invented_chunk"]
    assert report.result is None


def test_supported_citation_is_checked_against_its_passage(monkeypatch):
    observed = {}

    def fake_completion(messages):
        observed["messages"] = messages
        return verifier_response()

    monkeypatch.setattr(citation_verifier, "chat_completion", fake_completion)

    report = citation_verifier.verify_prediction(
        "A health claim.", prediction(["chunk_a"]), [chunk()]
    )

    assert report.refs_valid
    assert report.invalid_refs == []
    assert report.result.citations[0].supported
    assert "The study found no association." in observed["messages"][1]["content"]


def test_unsupported_citation_is_preserved_as_unsupported(monkeypatch):
    monkeypatch.setattr(
        citation_verifier, "chat_completion", lambda messages: verifier_response(supported=False)
    )

    report = citation_verifier.verify_prediction(
        "A health claim.", prediction(["chunk_a"]), [chunk()]
    )

    assert report.refs_valid
    assert not report.result.citations[0].supported
    assert not report.result.verdict_consistent


def test_verifier_must_return_a_result_for_each_citation(monkeypatch):
    monkeypatch.setattr(
        citation_verifier,
        "chat_completion",
        lambda messages: verifier_response(chunk_id="invented_chunk"),
    )

    with pytest.raises(ValueError, match="citation"):
        citation_verifier.verify_prediction(
            "A health claim.", prediction(["chunk_a"]), [chunk()]
        )
