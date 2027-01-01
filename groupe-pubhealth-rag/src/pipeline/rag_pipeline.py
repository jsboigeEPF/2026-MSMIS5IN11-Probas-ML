"""Pipeline RAG hybride : recherche, génération et conservation des preuves."""

from dataclasses import dataclass

from pydantic import ValidationError

from src.generation.llm_client import LLMClientError, chat_completion
from src.generation.output_schema import Prediction, parse_prediction
from src.generation.prompts import rag_prompt
from src.pipeline.citation_verifier import (
    CitationVerificationReport,
    verify_prediction,
)
from src.retrieval.types import RetrievedChunk


@dataclass
class RAGResult:
    prediction: Prediction
    retrieved_chunks: list[RetrievedChunk]
    verification: CitationVerificationReport | None = None
    error: str | None = None

    @property
    def final_prediction(self) -> Prediction:
        """Returns an abstention when generation or citation support is insufficient."""
        if self.verification is None or not self.verification.fully_supported:
            return self.prediction.model_copy(update={"abstain": True, "refs": []})
        return self.prediction


def _abstention(explanation: str) -> Prediction:
    return Prediction(
        verdict="unproven",
        confidence=0.0,
        refs=[],
        explanation=explanation,
        abstain=True,
    )


def predict(
    claim: str,
    rerank: bool | None = None,
    top_k: int | None = None,
    exclude_claim_ids: set[str] | None = None,
) -> RAGResult:
    """Recherche des passages puis demande une prédiction étayée par eux."""
    # Import local pour garder les dépendances d'indexation hors de la baseline.
    from src.retrieval.hybrid_search import search

    try:
        chunks = search(
            claim,
            rerank=rerank,
            top_k=top_k,
            exclude_claim_ids=exclude_claim_ids,
        )
    except RuntimeError as exc:
        return RAGResult(
            prediction=_abstention("Retrieval failed; no evidence-based verdict is available."),
            retrieved_chunks=[],
            error=f"Retrieval failed: {exc}",
        )

    if not chunks:
        return RAGResult(
            prediction=_abstention("No evidence passages were retrieved."),
            retrieved_chunks=[],
        )

    try:
        prediction = parse_prediction(chat_completion(rag_prompt(claim, chunks)))
    except (LLMClientError, ValidationError) as exc:
        return RAGResult(
            prediction=_abstention("LLM generation failed; no supported verdict is available."),
            retrieved_chunks=chunks,
            error=f"Generation failed: {exc}",
        )

    try:
        verification = verify_prediction(claim, prediction, chunks)
    except (LLMClientError, ValidationError, ValueError) as exc:
        return RAGResult(
            prediction=prediction,
            retrieved_chunks=chunks,
            error=f"Citation verification failed: {exc}",
        )

    return RAGResult(
        prediction=prediction,
        retrieved_chunks=chunks,
        verification=verification,
    )
