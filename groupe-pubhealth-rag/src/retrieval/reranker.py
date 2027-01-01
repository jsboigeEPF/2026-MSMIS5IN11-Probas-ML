"""P1.8 - Reranking optionnel avec un cross-encoder."""
from src import config

_model = None


def get_reranker():
    """Charge le reranker une seule fois (~1 Go au premier téléchargement)."""
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder

        _model = CrossEncoder(config.RERANKER_MODEL)
    return _model


def rerank_scores(claim: str, passages: list[str]) -> list[float]:
    """Score de pertinence de chaque passage pour l'affirmation."""
    if not passages:
        return []
    scores = get_reranker().predict([(claim, p) for p in passages])
    return [float(s) for s in scores]