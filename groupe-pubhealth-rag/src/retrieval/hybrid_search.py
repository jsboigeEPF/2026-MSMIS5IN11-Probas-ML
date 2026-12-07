from src.retrieval.types import RetrievedChunk


def search(claim: str, rerank: bool | None = None,
           top_k: int | None = None) -> list[RetrievedChunk]:
    """STUB: returns fake chunks. Replace with real hybrid search (P1.7)."""
    k = top_k or 3
    return [
        RetrievedChunk(
            chunk_id=f"chunk_{i:03d}",
            document_id="STUB",
            text=f"Stub passage {i} for the claim.",
            filename="STUB",
            score=1.0 - i * 0.1,
            rank=i + 1,
        )
        for i in range(k)
    ]