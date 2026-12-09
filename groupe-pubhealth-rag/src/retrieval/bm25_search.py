"""P1.6 - Index lexical BM25 persistant."""
import pickle
import re

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from src import config


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build_bm25_index(chunks: pd.DataFrame, path=config.BM25_FILE) -> dict:
    index = {
        "bm25": BM25Okapi([tokenize(t) for t in chunks["text"]]),
        "chunk_ids": chunks["chunk_id"].tolist(),
        "claim_ids": chunks["claim_id"].tolist(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(index, f)
    return index


def load_bm25_index(path=config.BM25_FILE) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def search_bm25(query: str, k: int = config.N_BM25_CANDIDATES,
                exclude_claim_ids=None, index: dict | None = None) -> list[tuple[str, float]]:
    """Retourne [(chunk_id, score BM25)], meilleur en premier, scores > 0 uniquement."""
    index = index or load_bm25_index()
    tokens = tokenize(query)
    if not tokens:
        return []
    scores = np.array(index["bm25"].get_scores(tokens), dtype=float)
    if exclude_claim_ids:
        excluded = set(exclude_claim_ids)
        mask = np.array([c in excluded for c in index["claim_ids"]])
        scores[mask] = -np.inf
    top = np.argsort(-scores)[:k]
    return [(index["chunk_ids"][i], float(scores[i])) for i in top if scores[i] > 0]