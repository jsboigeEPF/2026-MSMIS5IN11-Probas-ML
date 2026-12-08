"""P1.5 - Index vectoriel persistant (ChromaDB)."""
import chromadb
import numpy as np
import pandas as pd

from src import config


def _client(path):
    return chromadb.PersistentClient(path=str(path))


def build_vector_index(chunks: pd.DataFrame, embeddings: np.ndarray,
                       force: bool = False, path=config.CHROMA_DIR,
                       batch_size: int = 2000):
    """Construit l'index. S'il existe déjà avec le bon nombre de chunks, le réutilise."""
    client = _client(path)
    if not force:
        try:
            col = client.get_collection(config.COLLECTION_NAME)
            if col.count() == len(chunks):
                return col
        except Exception:
            pass
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass
    col = client.create_collection(config.COLLECTION_NAME)
    for i in range(0, len(chunks), batch_size):
        part = chunks.iloc[i:i + batch_size]
        col.add(
            ids=part["chunk_id"].tolist(),
            embeddings=embeddings[i:i + batch_size].tolist(),
            documents=part["text"].tolist(),
            metadatas=[
                {"document_id": r.document_id, "claim_id": r.claim_id, "filename": r.filename}
                for r in part.itertuples(index=False)
            ],
        )
    return col


def search_vector(query_embedding: np.ndarray, k: int = config.N_VECTOR_CANDIDATES,
                  exclude_claim_ids=None, path=config.CHROMA_DIR) -> list[tuple[str, float]]:
    """Retourne [(chunk_id, score cosinus)], meilleur en premier.

    exclude_claim_ids permet de simuler l'index `no_test`.
    """
    col = _client(path).get_collection(config.COLLECTION_NAME)
    where = {"claim_id": {"$nin": sorted(exclude_claim_ids)}} if exclude_claim_ids else None
    res = col.query(
        query_embeddings=[np.asarray(query_embedding).tolist()],
        n_results=k,
        where=where,
        include=["distances"],
    )
    # Vecteurs normalisés + distance L2 au carré : cos = 1 - d/2
    return [(cid, 1.0 - d / 2.0) for cid, d in zip(res["ids"][0], res["distances"][0])]