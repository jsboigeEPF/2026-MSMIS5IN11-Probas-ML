"""English prompts for baseline classification, RAG, and citation verification."""

import json

from src.generation.output_schema import Prediction
from src.retrieval.types import RetrievedChunk


_PREDICTION_FORMAT = """Return only a valid JSON object with exactly these fields:
{
  "verdict": "true" | "false" | "mixture" | "unproven",
  "confidence": number between 0 and 1,
  "refs": list of chunk_id values,
  "explanation": "brief justification",
  "abstain": boolean
}
Confidence is the model's estimate, not a calibrated probability."""


def baseline_prompt(claim: str) -> list[dict[str, str]]:
    """Build a claim-only prompt with no documents or gold labels."""
    return [
        {
            "role": "system",
            "content": (
                "Classify health claims using the four PUBHEALTH labels. "
                "Evaluate only the claim provided; do not imply that you consulted sources. "
                "No evidence passages are provided, so refs must be an empty list. "
                "Abstain if you cannot provide a sufficiently reliable conclusion.\n\n"
                + _PREDICTION_FORMAT
            ),
        },
        {"role": "user", "content": f"Claim: {claim}"},
    ]


def _format_chunks(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No evidence passages were retrieved."

    sections = []
    for chunk in chunks:
        source = [
            f"chunk_id: {chunk.chunk_id}",
            f"document_id: {chunk.document_id}",
            f"filename: {chunk.filename}",
        ]
        if chunk.title:
            source.append(f"title: {chunk.title}")
        if chunk.url:
            source.append(f"url: {chunk.url}")
        sections.append("\n".join(source) + f"\ntext: {chunk.text}")
    return "\n\n---\n\n".join(sections)


def rag_prompt(claim: str, chunks: list[RetrievedChunk]) -> list[dict[str, str]]:
    """Build a RAG prompt using only the passages actually supplied."""
    system = (
        "Classify health claims using the four PUBHEALTH labels. "
        "Use only the claim and supplied passages to determine the verdict and explanation. "
        "The refs list must contain only the chunk_id values of passages you cite. "
        "Do not invent sources or metadata. If the passages are insufficient, set abstain to true.\n\n"
        + _PREDICTION_FORMAT
    )
    user = (
        f"Claim: {claim}\n\n"
        "Available passages (metadata identifies the source; the text is the evidence):\n"
        f"{_format_chunks(chunks)}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def citation_verification_prompt(
    claim: str, prediction: Prediction, cited_chunks: list[RetrievedChunk]
) -> list[dict[str, str]]:
    """Request a separate check of citation support and verdict consistency."""
    expected = {
        "citations": [
            {"chunk_id": "exact passage ID", "supported": True, "reason": "brief reason"}
        ],
        "verdict_consistent": True,
        "reason": "brief reason about overall consistency",
    }
    system = (
        "Check whether each cited passage directly supports the explanation or verdict. "
        "Also check whether the verdict is consistent with the claim and the passages. "
        "Do not judge whether the claim is medically true beyond what these passages support. "
        "Return only a valid JSON object matching this structure:\n"
        + json.dumps(expected, ensure_ascii=False)
    )
    user = (
        f"Claim: {claim}\n\n"
        f"Prediction: {prediction.model_dump_json()}\n\n"
        f"Cited passages:\n{_format_chunks(cited_chunks)}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
