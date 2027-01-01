import json

import pytest
from pydantic import ValidationError

from src.generation import output_schema, prompts
from src.retrieval.types import RetrievedChunk
from src.pipeline import llm_baseline


def prediction_data(**updates):
    data = {
        "verdict": "mixture",
        "confidence": 0.82,
        "refs": ["chunk_a"],
        "explanation": "The passage supports part of the claim.",
        "abstain": False,
    }
    data.update(updates)
    return data


def retrieved_chunk():
    return RetrievedChunk(
        chunk_id="chunk_a",
        document_id="doc_00001_00",
        text="A study found no association.",
        filename="doc_00001_00.txt",
        url="https://example.test/source",
        title="Study",
        score=0.8,
        rank=1,
    )


def test_prediction_accepts_contract_fields():
    result = output_schema.parse_prediction(json.dumps(prediction_data()))

    assert result.verdict == "mixture"
    assert result.refs == ["chunk_a"]


@pytest.mark.parametrize("verdict", ["true", "false", "mixture", "unproven"])
def test_prediction_accepts_all_pubhealth_labels(verdict):
    assert output_schema.Prediction(**prediction_data(verdict=verdict)).verdict == verdict


def test_prediction_rejects_unknown_label_and_invalid_confidence():
    with pytest.raises(ValidationError):
        output_schema.Prediction(**prediction_data(verdict="unknown"))
    with pytest.raises(ValidationError):
        output_schema.Prediction(**prediction_data(confidence=1.1))


def test_prediction_rejects_unknown_fields_and_malformed_json():
    with pytest.raises(ValidationError):
        output_schema.Prediction(**prediction_data(extra="not allowed"))
    with pytest.raises(ValidationError):
        output_schema.parse_prediction("not json")


def test_baseline_prompt_contains_only_the_claim():
    messages = prompts.baseline_prompt("Vitamin C cures every cold.")

    assert len(messages) == 2
    assert "Vitamin C cures every cold." in messages[1]["content"]
    assert "chunk_a" not in str(messages)


def test_llm_baseline_returns_prediction_without_references(monkeypatch):
    sent = {}
    content = json.dumps(prediction_data(refs=[]))

    def fake_completion(messages):
        sent["messages"] = messages
        return content

    monkeypatch.setattr(llm_baseline, "chat_completion", fake_completion)

    result = llm_baseline.predict("A health claim.")

    assert result.verdict == "mixture"
    assert result.refs == []
    assert sent["messages"][1]["content"] == "Claim: A health claim."


def test_llm_baseline_rejects_references(monkeypatch):
    monkeypatch.setattr(
        llm_baseline,
        "chat_completion",
        lambda messages: json.dumps(prediction_data(refs=["invented_chunk"])),
    )

    with pytest.raises(ValueError, match="refs"):
        llm_baseline.predict("A health claim.")


def test_rag_prompt_includes_supplied_chunk_and_metadata():
    messages = prompts.rag_prompt("A health claim.", [retrieved_chunk()])
    content = messages[1]["content"]

    assert "chunk_a" in content
    assert "doc_00001_00.txt" in content
    assert "https://example.test/source" in content
    assert "A study found no association." in content


def test_verification_schema_and_prompt_keep_checks_separate():
    result = output_schema.VerificationResult(
        citations=[{"chunk_id": "chunk_a", "supported": True, "reason": "Directly supported."}],
        verdict_consistent=True,
        reason="The explanation matches the cited passage.",
    )
    messages = prompts.citation_verification_prompt(
        "A health claim.", output_schema.Prediction(**prediction_data()), [retrieved_chunk()]
    )

    assert result.citations[0].supported
    assert "chunk_a" in messages[1]["content"]
    assert "verdict_consistent" in str(messages)
