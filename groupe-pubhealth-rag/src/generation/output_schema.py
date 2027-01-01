"""Schémas de sortie partagés par les pipelines et le vérificateur."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


Verdict = Literal["true", "false", "mixture", "unproven"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Prediction(_StrictModel):
    verdict: Verdict
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    refs: list[str]
    explanation: str = Field(min_length=1)
    abstain: bool


class CitationVerification(_StrictModel):
    chunk_id: str
    supported: bool
    reason: str = Field(min_length=1)


class VerificationResult(_StrictModel):
    citations: list[CitationVerification]
    verdict_consistent: bool
    reason: str = Field(min_length=1)


def parse_prediction(content: str) -> Prediction:
    """Valide le JSON brut retourné par le LLM selon le contrat commun."""
    return Prediction.model_validate_json(content)
