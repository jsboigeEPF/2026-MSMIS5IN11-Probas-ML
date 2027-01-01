from pydantic import BaseModel


class RetrievedChunk(BaseModel):
    chunk_id: str          # unique, stable for a given indexing config
    document_id: str
    text: str
    filename: str
    url: str | None = None
    title: str | None = None
    score: float           # final score (RRF or reranker); higher = better
    rank: int              # 1 = best