"""P1.4 - Embeddings avec sentence-transformers."""
import numpy as np

from src import config

_model = None


def get_model():
    """Charge le modèle une seule fois (téléchargement au premier appel)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def embed_documents(texts: list[str], batch_size: int = 32, show_progress: bool = True) -> np.ndarray:
    """Encode des passages (sans préfixe). Vecteurs normalisés."""
    return get_model().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
    )


def embed_query(claim: str) -> np.ndarray:
    """Encode une affirmation avec le préfixe de requête recommandé par BGE."""
    return get_model().encode(
        config.QUERY_PREFIX + claim,
        normalize_embeddings=True,
    )