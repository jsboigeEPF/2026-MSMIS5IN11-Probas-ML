"""C.1 smoke test: real retrieval with mocked LLM responses and local indexes."""

import json
import re

import pytest

from src import config
from src.ingestion.document_loader import load_claims
from src.pipeline import citation_verifier, llm_baseline, rag_pipeline


pytestmark = pytest.mark.skipif(
    not config.BM25_FILE.exists() or not config.CHROMA_DIR.exists(),
    reason="Local retrieval indexes are required for C.1 integration",
)


def _prediction(refs):
    return json.dumps({
        "verdict": "unproven",
        "confidence": 0.5,
        "refs": refs,
        "explanation": "The supplied information does not establish the claim.",
        "abstain": False,
    })


def test_baseline_and_rag_run_on_five_test_claims_without_stubs(monkeypatch):
    calls = {"baseline": 0, "rag": 0, "verification": 0}

    def fake_baseline(messages):
        calls["baseline"] += 1
        return _prediction([])

    def fake_rag(messages):
        calls["rag"] += 1
        match = re.search(r"chunk_id: (\S+)", messages[1]["content"])
        return _prediction([match.group(1)] if match else [])

    def fake_verification(messages):
        calls["verification"] += 1
        chunk_ids = list(dict.fromkeys(re.findall(r"chunk_id: (\S+)", messages[1]["content"])))
        return json.dumps({
            "citations": [
                {"chunk_id": chunk_id, "supported": True, "reason": "Mock-supported in C.1."}
                for chunk_id in chunk_ids
            ],
            "verdict_consistent": True,
            "reason": "Mock-consistent in C.1.",
        })

    monkeypatch.setattr(llm_baseline, "chat_completion", fake_baseline)
    monkeypatch.setattr(rag_pipeline, "chat_completion", fake_rag)
    monkeypatch.setattr(citation_verifier, "chat_completion", fake_verification)

    claims = load_claims("test").head(5)
    baseline_predictions = [llm_baseline.predict(claim) for claim in claims["claim"]]
    rag_results = [rag_pipeline.predict(claim, rerank=False) for claim in claims["claim"]]

    assert len(baseline_predictions) == 5
    assert calls["baseline"] == 5
    assert all(result.prediction.verdict == "unproven" for result in rag_results)
    assert all(
        chunk.filename != "STUB"
        for result in rag_results
        for chunk in result.retrieved_chunks
    )
    assert calls["rag"] + sum(not result.retrieved_chunks for result in rag_results) == 5
    assert calls["verification"] == calls["rag"]
