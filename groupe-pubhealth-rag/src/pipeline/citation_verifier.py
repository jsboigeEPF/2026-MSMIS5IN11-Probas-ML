"""Validation Python des références et vérification LLM de leur support."""

from pydantic import BaseModel

from src.generation.llm_client import chat_completion
from src.generation.output_schema import Prediction, VerificationResult
from src.generation.prompts import citation_verification_prompt
from src.retrieval.types import RetrievedChunk


class CitationVerificationReport(BaseModel):
    refs_valid: bool
    invalid_refs: list[str]
    result: VerificationResult | None = None

    @property
    def fully_supported(self) -> bool:
        return (
            self.refs_valid
            and self.result is not None
            and self.result.verdict_consistent
            and bool(self.result.citations)
            and all(citation.supported for citation in self.result.citations)
        )


def verify_prediction(
    claim: str,
    prediction: Prediction,
    supplied_chunks: list[RetrievedChunk],
) -> CitationVerificationReport:
    """Rejette les IDs indisponibles puis vérifie les passages cités."""
    chunks_by_id = {chunk.chunk_id: chunk for chunk in supplied_chunks}
    invalid_refs = [ref for ref in prediction.refs if ref not in chunks_by_id]
    if invalid_refs:
        return CitationVerificationReport(
            refs_valid=False,
            invalid_refs=invalid_refs,
        )

    cited_chunks = [chunks_by_id[ref] for ref in prediction.refs]
    messages = citation_verification_prompt(claim, prediction, cited_chunks)
    result = VerificationResult.model_validate_json(chat_completion(messages))

    verified_ids = [citation.chunk_id for citation in result.citations]
    if len(verified_ids) != len(set(verified_ids)) or set(verified_ids) != set(prediction.refs):
        raise ValueError("Le vérificateur doit retourner une vérification par citation.")

    return CitationVerificationReport(
        refs_valid=True,
        invalid_refs=[],
        result=result,
    )
