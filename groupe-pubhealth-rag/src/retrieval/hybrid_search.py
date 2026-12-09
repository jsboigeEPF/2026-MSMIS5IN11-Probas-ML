"""P1.7 - Recherche hybride : vectoriel + BM25 + fusion RRF."""
import pandas as pd

from src import config
from src.retrieval.bm25_search import load_bm25_index, search_bm25
from src.retrieval.embedder import embed_query
from src.retrieval.types import RetrievedChunk
from src.retrieval.vector_store import search_vector
from src.retrieval.reranker import rerank_scores

RRF_K = 60
#DEFAULT_TOP_K = 5

_chunks = None
_bm25 = None


def _get_chunks() -> pd.DataFrame:
    global _chunks
    if _chunks is None:
        df = pd.read_json(config.CHUNKS_FILE, lines=True, dtype={"claim_id": str})
        _chunks = df.set_index("chunk_id")
    return _chunks


def _get_bm25() -> dict:
    global _bm25
    if _bm25 is None:
        _bm25 = load_bm25_index()
    return _bm25


def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fusion Reciprocal Rank : score = somme de 1 / (k + rang)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def search(claim: str, rerank: bool | None = None, top_k: int | None = None,
           exclude_claim_ids=None) -> list[RetrievedChunk]:
    """Contrat Architecture.md section 12.1.

    None = valeur de config.py (FINAL_TOP_K, RERANK_ENABLED).
    Retourne [] si rien n'est trouvé. Lève RuntimeError si l'index manque.
    """
    top_k = top_k or config.FINAL_TOP_K
    rerank = config.RERANK_ENABLED if rerank is None else rerank
    if not claim or not claim.strip():
        return []

    if not config.BM25_FILE.exists() or not config.CHROMA_DIR.exists():
        raise RuntimeError(
            "Index introuvable. Lancez : "
            'python -c "from src.ingestion.indexer import build_index; build_index()"'
        )

    vec = search_vector(embed_query(claim), k=config.N_VECTOR_CANDIDATES,
                        exclude_claim_ids=exclude_claim_ids)
    lex = search_bm25(claim, k=config.N_BM25_CANDIDATES,
                      exclude_claim_ids=exclude_claim_ids, index=_get_bm25())
    fused = rrf_fuse([[c for c, _ in vec], [c for c, _ in lex]])
    if not fused:
        return []

    chunks = _get_chunks()
    if rerank:
        candidates = fused[:config.RERANK_CANDIDATES]
        texts = [chunks.loc[cid, "text"] for cid, _ in candidates]
        new_scores = rerank_scores(claim, texts)
        fused = sorted(
            [(cid, s) for (cid, _), s in zip(candidates, new_scores)],
            key=lambda x: x[1], reverse=True,
        )
    fused = fused[:top_k]

    results = []
    for rank, (chunk_id, score) in enumerate(fused, start=1):
        row = chunks.loc[chunk_id]
        results.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=row["document_id"],
                text=row["text"],
                filename=row["filename"],
                score=score,
                rank=rank,
            )
        )
    return results