import json
import sys
from types import SimpleNamespace

from src.generation.llm_client import LLMClientError
from src.pipeline import rag_pipeline
from src.pipeline import citation_verifier
from src.retrieval.types import RetrievedChunk


def test_rag_supplies_retrieved_passages_and_returns_them(monkeypatch):
    chunk = RetrievedChunk(
        chunk_id="chunk_a",
        document_id="doc_00001_00",
        text="The study found no association.",
        filename="doc_00001_00.txt",
        url=None,
        title=None,
        score=0.8,
        rank=1,
    )
    observed = {}

    def fake_search(claim, **kwargs):
        observed["search"] = (claim, kwargs)
        return [chunk]

    def fake_completion(messages):
        observed["messages"] = messages
        return json.dumps({
            "verdict": "false",
            "confidence": 0.7,
            "refs": ["chunk_a"],
            "explanation": "The passage reports no association.",
            "abstain": False,
        })

    monkeypatch.setitem(sys.modules, "src.retrieval.hybrid_search", SimpleNamespace(search=fake_search))
    monkeypatch.setattr(rag_pipeline, "chat_completion", fake_completion)

    result = rag_pipeline.predict(
        "A health claim.", rerank=True, top_k=3, exclude_claim_ids={"12345"}
    )

    assert observed["search"] == (
        "A health claim.",
        {"rerank": True, "top_k": 3, "exclude_claim_ids": {"12345"}},
    )
    assert "chunk_a" in observed["messages"][1]["content"]
    assert "The study found no association." in observed["messages"][1]["content"]
    assert result.prediction.refs == ["chunk_a"]
    assert result.retrieved_chunks == [chunk]


def test_rag_abstains_without_retrieved_evidence(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "src.retrieval.hybrid_search",
        SimpleNamespace(search=lambda *args, **kwargs: []),
    )
    monkeypatch.setattr(
        rag_pipeline,
        "chat_completion",
        lambda messages: (_ for _ in ()).throw(AssertionError("LLM must not run without evidence")),
    )

    result = rag_pipeline.predict("A health claim.")

    assert result.prediction.abstain
    assert result.final_prediction.abstain
    assert result.retrieved_chunks == []
    assert result.verification is None


def test_rag_abstains_after_generation_error(monkeypatch):
    chunk = RetrievedChunk(
        chunk_id="chunk_a", document_id="doc_1", text="Evidence", filename="doc.txt",
        score=0.8, rank=1,
    )
    monkeypatch.setitem(
        sys.modules,
        "src.retrieval.hybrid_search",
        SimpleNamespace(search=lambda *args, **kwargs: [chunk]),
    )
    monkeypatch.setattr(
        rag_pipeline,
        "chat_completion",
        lambda messages: (_ for _ in ()).throw(rag_pipeline.LLMClientError("API unavailable")),
    )

    result = rag_pipeline.predict("A health claim.")

    assert result.prediction.abstain
    assert "generation" in result.error.lower()


def test_rag_keeps_original_prediction_separate_from_abstention(monkeypatch):
    chunk = RetrievedChunk(
        chunk_id="chunk_a", document_id="doc_1", text="Evidence", filename="doc.txt",
        score=0.8, rank=1,
    )
    monkeypatch.setitem(
        sys.modules,
        "src.retrieval.hybrid_search",
        SimpleNamespace(search=lambda *args, **kwargs: [chunk]),
    )
    monkeypatch.setattr(
        rag_pipeline,
        "chat_completion",
        lambda messages: json.dumps({
            "verdict": "false", "confidence": 0.8, "refs": ["chunk_a"],
            "explanation": "Evidence contradicts the claim.", "abstain": False,
        }),
    )
    monkeypatch.setattr(
        citation_verifier,
        "chat_completion",
        lambda messages: json.dumps({
            "citations": [{
                "chunk_id": "chunk_a", "supported": False, "reason": "Does not support it."
            }],
            "verdict_consistent": False,
            "reason": "Evidence does not support the verdict.",
        }),
    )

    result = rag_pipeline.predict("A health claim.")

    assert not result.prediction.abstain
    assert result.final_prediction.abstain
    assert result.final_prediction.refs == []
    assert not result.verification.fully_supported


def test_rag_abstains_on_invalid_reference(monkeypatch):
    chunk = RetrievedChunk(
        chunk_id="chunk_a", document_id="doc_1", text="Evidence", filename="doc.txt",
        score=0.8, rank=1,
    )
    monkeypatch.setitem(
        sys.modules,
        "src.retrieval.hybrid_search",
        SimpleNamespace(search=lambda *args, **kwargs: [chunk]),
    )
    monkeypatch.setattr(
        rag_pipeline,
        "chat_completion",
        lambda messages: json.dumps({
            "verdict": "false", "confidence": 0.8, "refs": ["invented"],
            "explanation": "Evidence contradicts the claim.", "abstain": False,
        }),
    )

    result = rag_pipeline.predict("A health claim.")

    assert not result.verification.refs_valid
    assert result.final_prediction.abstain
    assert result.final_prediction.refs == []


def test_rag_abstains_when_prediction_has_no_citations(monkeypatch):
    chunk = RetrievedChunk(
        chunk_id="chunk_a", document_id="doc_1", text="Evidence", filename="doc.txt",
        score=0.8, rank=1,
    )
    monkeypatch.setitem(
        sys.modules,
        "src.retrieval.hybrid_search",
        SimpleNamespace(search=lambda *args, **kwargs: [chunk]),
    )
    monkeypatch.setattr(
        rag_pipeline,
        "chat_completion",
        lambda messages: json.dumps({
            "verdict": "false", "confidence": 0.8, "refs": [],
            "explanation": "Evidence contradicts the claim.", "abstain": False,
        }),
    )
    monkeypatch.setattr(
        citation_verifier,
        "chat_completion",
        lambda messages: json.dumps({
            "citations": [], "verdict_consistent": True, "reason": "Consistent."
        }),
    )

    result = rag_pipeline.predict("A health claim.")

    assert result.verification.refs_valid
    assert not result.verification.fully_supported
    assert result.final_prediction.abstain


def test_rag_abstains_when_verification_call_fails(monkeypatch):
    chunk = RetrievedChunk(
        chunk_id="chunk_a", document_id="doc_1", text="Evidence", filename="doc.txt",
        score=0.8, rank=1,
    )
    monkeypatch.setitem(
        sys.modules,
        "src.retrieval.hybrid_search",
        SimpleNamespace(search=lambda *args, **kwargs: [chunk]),
    )
    monkeypatch.setattr(
        rag_pipeline,
        "chat_completion",
        lambda messages: json.dumps({
            "verdict": "false", "confidence": 0.8, "refs": ["chunk_a"],
            "explanation": "Evidence contradicts the claim.", "abstain": False,
        }),
    )
    monkeypatch.setattr(
        citation_verifier,
        "chat_completion",
        lambda messages: (_ for _ in ()).throw(
            LLMClientError("API unavailable")
        ),
    )

    result = rag_pipeline.predict("A health claim.")

    assert "verification failed" in result.error.lower()
    assert result.final_prediction.abstain
